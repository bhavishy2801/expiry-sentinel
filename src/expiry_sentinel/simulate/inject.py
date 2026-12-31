"""Synthetic footprints added to real expiry days with a square-root market-impact model.

Two designs are run:

- `registered`: the pre-registered low-score days, buying first, with the split at 11:45.
- `randomized` (exploratory): every expiry day, random direction, and a random split time. The detector
  therefore cannot benefit from the injection being placed where it looks first.

Each injected day is pushed through the full feature, baseline and detector chain. Every detector is
then compared at the same false-positive rate, measured on all un-injected expiry days.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal, cast

import numpy as np
import polars as pl

from expiry_sentinel.clean.bars import N_SESSION_MINUTES, session_minutes
from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.anomaly import AnomalyModel
from expiry_sentinel.detect.common import matrix_from_z
from expiry_sentinel.detect.scorecard import THRESHOLD_Z
from expiry_sentinel.evaluate.inference import fixed_fpr_threshold, wilson_interval
from expiry_sentinel.features.blocks import robust_z, weighted_turnover
from expiry_sentinel.features.pipeline import (
    ALL_TIER1_FEATURES,
    DayContext,
    date_chunks,
    iter_day_contexts,
    raw_feature_row,
)
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES, finalize_a3
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES
from expiry_sentinel.features.types import DayFeatureInputs
from expiry_sentinel.storage import atomic_write_json

Strategy = Literal["A", "B"]
Q_REGISTERED = (0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
Q_EXTENDED = (0.50, 1.00)
ALPHA = 0.05
N_LOW_SCORE_DAYS = 30
N_RANDOM_DRAWS = 4
SEED = 20260703
BASELINE_WINDOW = 20
MINUTES_TO_NEXT_0930 = 16  # trading minutes from the 15:29 close through the next session's 09:30 bar
STATISTICS = {
    "A": ("scorecard", "anomaly", "single_feature_A1", "baseline_abs_return", "baseline_range"),
    "B": ("scorecard", "anomaly", "single_feature_B1_60", "baseline_abs_return", "baseline_range"),
}


@dataclass(frozen=True)
class InjectionSpec:
    strategy: Strategy
    q_fraction: float
    direction: int = 1
    split_minute: int = 150  # last minute of the first patch; 150 is 11:45
    impact_coefficient: float = 0.8
    decay_half_life_minutes: float = 60.0


def sqrt_impact(q_over_adv: float, sigma_daily: float, y: float = 0.8) -> float:
    """Square-root impact in log-price units: `Y sigma sqrt(Q/ADV)`."""

    if q_over_adv < 0 or sigma_daily < 0:
        raise ValueError("q_over_adv and sigma_daily must be non-negative")
    return float(y * sigma_daily * math.sqrt(q_over_adv))


def impact_path(first: int, last: int, impact: float, half_life: float, n: int) -> np.ndarray:
    """Log-price impact by minute: linear build-up while trading, then exponential decay."""

    path = np.zeros(n)
    path[first : last + 1] = impact * np.arange(1, last - first + 2) / (last - first + 1)
    after = np.arange(1, n - last)
    path[last + 1 :] = impact * 0.5 ** (after / half_life)
    return path


def daily_volatility(close: np.ndarray) -> float:
    """Daily volatility implied by the day's own one-minute index returns."""

    return max(float(np.nanstd(np.diff(np.log(close)))) * math.sqrt(N_SESSION_MINUTES), 1e-8)


def inject_day(inputs: DayFeatureInputs, spec: InjectionSpec) -> tuple[DayFeatureInputs, np.ndarray]:
    """Copy a day with an added footprint; also return the total log-price impact by minute.

    `q_fraction` is a share of turnover in each traded window. The impact law needs Q as a share of the
    whole day's volume, so it is multiplied by the window's share of turnover. Version 1.0 skipped that
    conversion and overstated the impact.
    """

    if spec.direction not in {-1, 1}:
        raise ValueError("direction must be +1 or -1")
    n = len(inputs.times)
    if spec.strategy == "A":
        patches = [(0, spec.split_minute, spec.direction), (spec.split_minute + 1, n - 1, -spec.direction)]
    else:
        patches = [(n - 60, n - 1, spec.direction)]
    out = copy.copy(inputs)
    turnover = weighted_turnover(inputs.constituent_close, inputs.constituent_volume, inputs.constituent_weights)
    day_turnover = float(turnover.sum())
    sigma = daily_volatility(inputs.index_close)
    volume = inputs.constituent_volume.copy()
    log_impact = np.zeros(n)
    added_share = 0.0
    for first, last, direction in patches:
        share = float(turnover[first : last + 1].sum()) / day_turnover if day_turnover > 0 else 0.0
        impact = direction * sqrt_impact(spec.q_fraction * share, sigma, spec.impact_coefficient)
        log_impact += impact_path(first, last, impact, spec.decay_half_life_minutes, n)
        volume[first : last + 1, :] *= 1.0 + spec.q_fraction
        added_share += spec.q_fraction * share
    multiplier = np.exp(log_impact)
    out.constituent_volume = volume
    out.constituent_close = inputs.constituent_close * multiplier[:, None]
    out.index_close = inputs.index_close * multiplier
    out.settlement_value = float(out.index_close[-1])
    out.cash_turnover = inputs.cash_turnover * (1.0 + added_share)
    if inputs.next_index_level_0930:
        remaining = log_impact[-1] * 0.5 ** (MINUTES_TO_NEXT_0930 / spec.decay_half_life_minutes)
        out.next_index_level_0930 = inputs.next_index_level_0930 * math.exp(remaining)
    return out, log_impact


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


def injected_feature_row(ctx: DayContext, spec: InjectionSpec) -> dict[str, object]:
    """Unnormalized features after injection, including the bars' highs and lows."""

    inputs, log_impact = inject_day(ctx.inputs, spec)
    multiplier = np.exp(log_impact)[:, None]
    matrix = replace(
        ctx.target_matrix, high=ctx.target_matrix.high * multiplier, low=ctx.target_matrix.low * multiplier
    )
    return raw_feature_row(replace(ctx, inputs=inputs, target_matrix=matrix))


def normalize_against_history(
    row: dict[str, object], history: Sequence[dict[str, Any]]
) -> dict[str, object]:
    """A3 and robust z-scores for one row against its real, un-injected trailing days."""

    trailing = list(history)[-BASELINE_WINDOW:]
    row = dict(row)
    row["A3"] = finalize_a3(
        cast(list[float], row["pre_turnover_by_symbol"]),
        [h["pre_turnover_by_symbol"] for h in trailing],
        cast(list[float], row["constituent_weights"]),
        current_symbols=cast(list[str], row["constituent_symbols"]),
        baseline_symbols=[h["constituent_symbols"] for h in trailing],
    )
    for feature in ALL_TIER1_FEATURES:
        value = row.get(feature)
        baseline = [h[feature] for h in trailing if h.get(feature) is not None]
        row[f"{feature}_z"] = robust_z(float(value), baseline) if isinstance(value, (int, float)) else None
    return row


def design_specs(strategy: Strategy, day: date, *, low_score: bool) -> list[tuple[str, InjectionSpec]]:
    """All injections for one day. Random draws depend only on the seed and date."""

    specs: list[tuple[str, InjectionSpec]] = []
    if low_score:
        specs += [("registered", InjectionSpec(strategy, q)) for q in Q_REGISTERED]
    rng = np.random.default_rng([SEED, day.toordinal(), ord(strategy)])
    for _ in range(N_RANDOM_DRAWS):
        direction = int(rng.choice([-1, 1]))
        split = int(rng.integers(45, 285))  # 10:00 through 13:59
        specs += [
            ("randomized", InjectionSpec(strategy, q, direction, split)) for q in Q_REGISTERED + Q_EXTENDED
        ]
    return specs


def _injected_rows(
    index: str, start: date, end: date, settings: Settings, low_score: dict[str, set[date]]
) -> list[dict[str, object]]:
    table = pl.read_parquet(settings.feature_dir / f"index={index}" / "features.parquet")
    history = table.filter(pl.col("day_type") == "expiry").sort("date").to_dicts()
    position = {row["date"]: i for i, row in enumerate(history)}
    wanted = {d for d in position if start <= d <= end}
    keep = [f"{f}_z" for f in ALL_TIER1_FEATURES] + ["A1", "B1_60", "index_day_return", "index_intraday_range"]
    rows: list[dict[str, object]] = []
    for ctx in iter_day_contexts(index, start, end, settings=settings, include_nonexpiry=False, only_days=wanted):
        day = ctx.inputs.day
        trailing = history[: position[day]]
        clean = normalize_against_history(raw_feature_row(ctx), trailing)
        for name in keep:
            stored, rebuilt = history[position[day]][name], clean[name]
            if (stored is None) != (rebuilt is None) or (
                stored is not None and not math.isclose(stored, cast(float, rebuilt), rel_tol=1e-6, abs_tol=1e-9)
            ):
                raise RuntimeError(f"{name} on {day} differs from the stored feature table; rebuild features")
        for strategy in ("A", "B"):
            for design, spec in design_specs(strategy, day, low_score=day in low_score[strategy]):
                row = normalize_against_history(injected_feature_row(ctx, spec), trailing)
                rows.append(
                    {
                        "date": day,
                        "strategy": strategy,
                        "design": design,
                        "q_fraction": spec.q_fraction,
                        **{name: row[name] for name in keep},
                    }
                )
    return rows


def _statistics(df: pl.DataFrame, population: pl.DataFrame, strategy: Strategy) -> dict[str, np.ndarray]:
    features = TIER1_A_FEATURES if strategy == "A" else TIER1_B_FEATURES
    columns = [f"{f}_z" for f in features]
    z = matrix_from_z(df, columns)
    feature = "A1" if strategy == "A" else "B1_60"
    return {
        "scorecard": (np.nan_to_num(z, nan=-np.inf) > THRESHOLD_Z).sum(axis=1).astype(float),
        "anomaly": AnomalyModel(matrix_from_z(population, columns)).score(z),
        f"single_feature_{feature}": df.get_column(feature).to_numpy(),
        "baseline_abs_return": df.get_column("index_day_return").abs().to_numpy(),
        "baseline_range": df.get_column("index_intraday_range").to_numpy(),
    }


def cluster_bootstrap_interval(
    hits: np.ndarray, clusters: np.ndarray, *, n_bootstrap: int = 2_000
) -> tuple[float, float]:
    """95% interval for a mean when several draws share one underlying day."""

    _, inverse = np.unique(clusters, return_inverse=True)
    per_day = np.bincount(inverse, weights=hits) / np.bincount(inverse)
    rng = np.random.default_rng(SEED)
    means = per_day[rng.integers(0, len(per_day), size=(n_bootstrap, len(per_day)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize_power(injected: pl.DataFrame, population: pl.DataFrame) -> list[dict[str, object]]:
    """Detection rate by design, effect size and statistic at a common false-positive rate."""

    n_population = population.height
    rows: list[dict[str, object]] = []
    for strategy in ("A", "B"):
        clean = _statistics(population, population, strategy)
        part = injected.filter(pl.col("strategy") == strategy)
        scores = _statistics(part, population, strategy)
        day_ids = np.array([d.toordinal() for d in part.get_column("date").to_list()])
        for name in STATISTICS[strategy]:
            threshold = fixed_fpr_threshold(clean[name], ALPHA)
            false_positives = int((clean[name] >= threshold).sum())
            hits = scores[name] >= threshold
            keys = part.select("design", "q_fraction").with_row_index("i")
            for (design, q), group in keys.group_by("design", "q_fraction"):
                chosen = group.get_column("i").to_numpy()
                values = hits[chosen]
                n_days = len(np.unique(day_ids[chosen]))
                interval = (
                    wilson_interval(int(values.sum()), len(values))
                    if len(values) == n_days
                    else cluster_bootstrap_interval(values.astype(float), day_ids[chosen])
                )
                rows.append(
                    {
                        "strategy": strategy,
                        "design": design,
                        "statistic": name,
                        "q_fraction": q,
                        "n_days": n_days,
                        "n_injections": len(values),
                        "power": float(values.mean()),
                        "power_ci95": list(interval),
                        "false_positive_rate": false_positives / n_population,
                        "false_positive_rate_ci95": list(wilson_interval(false_positives, n_population)),
                    }
                )
    return sorted(rows, key=lambda r: tuple(str(r[k]) for k in ("strategy", "design", "statistic", "q_fraction")))


def low_score_days(scored: pl.DataFrame, strategy: Strategy, n: int = N_LOW_SCORE_DAYS) -> set[date]:
    """The `n` lowest scorecard days. Ties are broken by a seeded shuffle, not by calendar order."""

    order = np.random.default_rng(SEED).permutation(scored.height)
    return set(
        scored.with_columns(pl.Series("_tie", order))
        .sort(f"scorecard_{strategy}_score", "_tie")
        .head(n)
        .get_column("date")
        .to_list()
    )


def run_injection(
    index: str = "BANKNIFTY", *, settings: Settings | None = None, workers: int = 1
) -> dict[str, object]:
    """Inject into real expiry days and write `results/injection_<index>.json`. Labels are never read."""

    settings = settings or get_settings()
    index = index.upper()
    scored = pl.read_parquet(settings.results_dir / f"scores_{index.lower()}.parquet").sort("date")
    table = pl.read_parquet(settings.feature_dir / f"index={index}" / "features.parquet")
    population = table.join(scored.select("date"), on="date", how="semi").sort("date")
    low: dict[str, set[date]] = {"A": low_score_days(scored, "A"), "B": low_score_days(scored, "B")}
    first, last = population["date"][0], population["date"][-1]
    jobs = [(index, a, b, settings, low) for a, b in date_chunks(first, last, workers)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = [f.result() for f in [pool.submit(_injected_rows, *job) for job in jobs]]
    else:
        parts = [_injected_rows(*job) for job in jobs]
    rows = [row for part in parts for row in part]
    injected = pl.DataFrame(rows, infer_schema_length=len(rows))
    payload: dict[str, object] = {
        "index": index,
        "alpha": ALPHA,
        "n_population_days": population.height,
        "impact_model": "Y * sigma_daily * sqrt(q * window share of day turnover), Y = 0.8, 60-minute half-life",
        "q_meaning": "added turnover as a fraction of turnover in the traded window",
        "designs": {
            "registered": "30 lowest-scorecard days, buy first, split at 11:45",
            "randomized": f"exploratory: all days, {N_RANDOM_DRAWS} draws each, random direction and split time",
        },
        "rows": summarize_power(injected, population),
    }
    atomic_write_json(settings.results_dir / f"injection_{index.lower()}.json", payload)
    return payload
