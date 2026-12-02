"""Synthetic manipulation injection using a square-root market-impact model."""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Literal

import numpy as np

from expiry_sentinel.clean.bars import session_minutes
from expiry_sentinel.features.blocks import minute_mask
from expiry_sentinel.features.strategy_a import compute_strategy_a_raw
from expiry_sentinel.features.strategy_b import compute_strategy_b_raw
from expiry_sentinel.features.types import DayFeatureInputs

Strategy = Literal["A", "B"]


@dataclass(frozen=True)
class InjectionSpec:
    strategy: Strategy
    q_fraction: float
    direction: int = 1
    impact_coefficient: float = 0.8
    decay_half_life_minutes: float = 60.0


def sqrt_impact(q_fraction: float, sigma_window: float, y: float = 0.8) -> float:
    """Square-root impact in log-price units: `Y sigma sqrt(Q/ADV)`."""

    if q_fraction < 0 or sigma_window < 0:
        raise ValueError("q_fraction and sigma_window must be non-negative")
    return float(y * sigma_window * math.sqrt(q_fraction))


def _apply_impact(
    close: np.ndarray,
    times: Sequence[datetime],
    start: time,
    end: time,
    signed_impact: float,
    half_life_minutes: float,
) -> np.ndarray:
    """Apply a linearly built impact path with exponential partial decay after trading stops."""

    out = np.asarray(close, dtype=float).copy()
    mask = minute_mask(times, start, end)
    indices = np.flatnonzero(mask)
    if indices.size == 0:
        return out
    factor = np.zeros(out.shape[0], dtype=float)
    n = len(indices)
    for pos, minute_index in enumerate(indices, start=1):
        factor[int(minute_index)] = signed_impact * pos / n
    last = int(indices[-1])
    decay_per_minute = 0.5 ** (1.0 / max(half_life_minutes, 1e-9))
    decay = 1.0
    for idx in range(last + 1, int(out.shape[0])):
        decay *= decay_per_minute
        factor[idx] = signed_impact * decay
    multiplier = np.exp(factor).reshape(-1, 1)
    return out * multiplier


def _daily_volatility(close: np.ndarray) -> float:
    """Daily volatility used by the square-root impact convention."""

    logp = np.log(np.where(close > 0, close, np.nan))
    rets = np.diff(logp, axis=0)
    minute_sigma = float(np.nanstd(rets))
    return max(minute_sigma * math.sqrt(375), 1e-8)


def inject_day(inputs: DayFeatureInputs, spec: InjectionSpec) -> DayFeatureInputs:
    """Return a copy of a day's inputs with an injected strategy-A or strategy-B footprint."""

    injected = copy.deepcopy(inputs)
    if spec.direction not in {-1, 1}:
        raise ValueError("direction must be +1 or -1")
    if spec.strategy == "A":
        patches = [(time(9, 15), time(11, 45), spec.direction), (time(11, 47), time(15, 29), -spec.direction)]
    else:
        patches = [(time(14, 30), time(15, 29), spec.direction)]
    close = injected.constituent_close.copy()
    index_close = injected.index_close.copy()
    for start, end, direction in patches:
        sigma_daily = _daily_volatility(index_close)
        impact = sqrt_impact(spec.q_fraction, sigma_daily, spec.impact_coefficient) * direction
        close = _apply_impact(
            close,
            injected.times,
            start,
            end,
            impact,
            spec.decay_half_life_minutes,
        )
        index_2d = _apply_impact(
            index_close.reshape(-1, 1),
            injected.times,
            start,
            end,
            impact,
            spec.decay_half_life_minutes,
        )
        index_close = index_2d[:, 0]
    injected.constituent_close = close
    injected.index_close = index_close
    return injected


def make_synthetic_day(
    day: date,
    *,
    seed: int,
    n_constituents: int = 4,
    n_market: int = 8,
) -> DayFeatureInputs:
    """Create a plausible synthetic day with known statistical properties for tests/injection."""

    rng = np.random.default_rng(seed)
    times = session_minutes(day)
    n = len(times)
    market_weights = np.full(n_market, 1.0 / n_market)
    constituent_weights = np.full(n_constituents, 1.0 / n_constituents)
    market_ret = rng.normal(0.0, 0.00045, size=(n, n_market))
    market_close = 1000.0 * np.exp(np.cumsum(market_ret, axis=0))
    broad = market_ret @ market_weights
    beta = 1.1
    idio = rng.normal(0.0, 0.00035, size=(n, n_constituents))
    constituent_ret = beta * broad.reshape(-1, 1) + idio
    constituent_close = 500.0 * np.exp(np.cumsum(constituent_ret, axis=0))
    index_ret = constituent_ret @ constituent_weights + rng.normal(0.0, 0.00005, size=n)
    index_close = 20000.0 * np.exp(np.cumsum(index_ret))
    volume = rng.lognormal(mean=10.0, sigma=0.25, size=(n, n_constituents))
    return DayFeatureInputs(
        day=day,
        index="SYNTH",
        times=times,
        index_open=float(index_close[0]),
        index_close=index_close,
        constituent_close=constituent_close,
        constituent_volume=volume,
        constituent_symbols=[f"C{i}" for i in range(n_constituents)],
        constituent_weights=constituent_weights,
        market_close=market_close,
        market_weights=market_weights,
        beta=beta,
        prev_index_close=float(index_close[0] / math.exp(index_ret[0])),
        settlement_value=float(index_close[-1]),
        option_notional_turnover=1e9,
        cash_turnover=2e9,
        index_futures_turnover=5e8,
        stock_futures_turnover=5e8,
    )


def injection_feature_value(inputs: DayFeatureInputs, strategy: Strategy) -> float | None:
    """Primary raw injection signal: A1 for strategy A, B1_60 for strategy B."""

    if strategy == "A":
        value = compute_strategy_a_raw(inputs)["A1"]
    else:
        value = compute_strategy_b_raw(inputs)["B1_60"]
    return float(value) if isinstance(value, (int, float)) else None


def power_curve(
    *,
    strategy: Strategy,
    q_values: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30),
    n: int = 200,
    seed: int = 20260703,
) -> list[dict[str, float | str | int]]:
    """Label-independent power curve against an empirical 95% clean-day raw-feature threshold.

    This is a transparent feature-level power analysis. It does not use the SEBI label set and does not
    claim that public data can identify a trader.
    """

    baseline_values: list[float] = []
    base_day = date(2024, 1, 2)
    for i in range(max(60, n // 2)):
        day = base_day + timedelta(days=i)
        inputs = make_synthetic_day(day, seed=seed + i)
        value = injection_feature_value(inputs, strategy)
        if value is not None and math.isfinite(value):
            baseline_values.append(value)
    if len(baseline_values) < 10:
        raise RuntimeError("could not construct enough synthetic baseline days")
    threshold = float(np.quantile(np.asarray(baseline_values), 0.95))
    rows: list[dict[str, float | str | int]] = []
    for q in q_values:
        hits = 0
        valid = 0
        for i in range(n):
            day = base_day + timedelta(days=500 + i)
            inputs = make_synthetic_day(day, seed=seed + 10_000 + i)
            injected = inject_day(inputs, InjectionSpec(strategy=strategy, q_fraction=q, direction=1))
            value = injection_feature_value(injected, strategy)
            if value is not None and math.isfinite(value):
                valid += 1
                hits += int(value > threshold)
        rows.append(
            {
                "strategy": strategy,
                "q_fraction": float(q),
                "n": n,
                "valid": valid,
                "clean_threshold_q95": threshold,
                "power": hits / valid if valid else math.nan,
            }
        )
    return rows
