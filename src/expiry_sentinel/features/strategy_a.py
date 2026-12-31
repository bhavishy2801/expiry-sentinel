"""Strategy A features: pattern consistent with alleged intraday index manipulation."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import time

import numpy as np

from expiry_sentinel.features.blocks import (
    bulk_signed_flow,
    find_changepoint,
    residual_returns,
    residual_volatility,
    sign,
    turnover_matrix,
    weighted_turnover,
)
from expiry_sentinel.features.types import DayFeatureInputs

TIER1_A_FEATURES = ["A1", "A2", "A3", "A4", "A5", "A8"]


def compute_strategy_a_raw(
    inputs: DayFeatureInputs,
    *,
    changepoint_search_start: time = time(10, 30),
    changepoint_search_end: time = time(13, 30),
) -> dict[str, object]:
    """Compute unnormalized Strategy A quantities for one day."""

    index_ret, market_ret, residual = residual_returns(
        inputs.index_close,
        inputs.market_close,
        inputs.market_weights,
        inputs.beta,
    )
    sigma = residual_volatility(residual)
    cp = find_changepoint(
        residual,
        inputs.times,
        search_start=changepoint_search_start,
        search_end=changepoint_search_end,
    )
    turnover_w = weighted_turnover(
        inputs.constituent_close,
        inputs.constituent_volume,
        inputs.constituent_weights,
    )
    flow, _signed_matrix = bulk_signed_flow(
        inputs.constituent_close,
        inputs.constituent_volume,
        inputs.constituent_weights,
    )
    pre = slice(0, cp.index + 1)
    post = slice(cp.index + 1, len(inputs.times))
    gross_pre = float(np.sum(turnover_w[pre]))
    gross_post = float(np.sum(turnover_w[post]))
    gross_day = gross_pre + gross_post
    flow_pre = float(np.sum(flow[pre]))
    flow_post = float(np.sum(flow[post]))

    a1 = None
    if sigma > 0:
        a1 = -cp.pre_residual * cp.post_residual / (sigma * sigma)
    a2 = gross_pre / gross_day if gross_day > 0 else None
    a4 = None
    if gross_pre > 0 and gross_post > 0:
        a4 = -(flow_pre * flow_post) / (gross_pre * gross_post)

    overnight_gap = 0.0
    if inputs.prev_index_close and inputs.prev_index_close > 0 and inputs.index_open > 0:
        overnight_gap = math.log(inputs.index_open / inputs.prev_index_close)
    first15_market = float(np.sum(market_ret[:15]))
    a5 = None
    signal = sign(overnight_gap + first15_market)
    if sigma > 0:
        a5 = -signal * cp.pre_residual / sigma

    denominator = inputs.cash_turnover + inputs.index_futures_turnover + inputs.stock_futures_turnover
    a8 = inputs.option_notional_turnover / denominator if denominator > 0 else None

    per_symbol_turnover = turnover_matrix(inputs.constituent_close, inputs.constituent_volume)
    pre_turnover_by_symbol = per_symbol_turnover[pre, :].sum(axis=0)

    return {
        "date": inputs.day,
        "index": inputs.index,
        "day_type": inputs.day_type,
        "A1": a1,
        "A2": a2,
        # A3 is finalized in a second pass because it needs per-symbol baseline turnover.
        "A3": None,
        "A4": a4,
        "A5": a5,
        "A8": a8,
        "changepoint_time": cp.time.time().isoformat(),
        "changepoint_pre_residual": cp.pre_residual,
        "changepoint_post_residual": cp.post_residual,
        "changepoint_opposite_sign": cp.opposite_sign,
        "residual_volatility": sigma,
        "beta": inputs.beta,
        "total_constituent_turnover": gross_day,
        "pre_turnover_by_symbol": [float(x) for x in pre_turnover_by_symbol],
        "constituent_weights": [float(x) for x in inputs.constituent_weights],
        "constituent_symbols": list(inputs.constituent_symbols),
        "missing_share": inputs.missing_share,
        "weight_fallback": inputs.weight_fallback,
        "beta_fallback": inputs.beta_fallback,
        "index_day_return": float(np.sum(index_ret)),
        "market_day_return": float(np.sum(market_ret)),
    }


def finalize_a3(
    current_pre_turnover: Iterable[float],
    baseline_pre_turnovers: list[Iterable[float]],
    weights: Iterable[float],
    *,
    min_periods: int = 8,
    current_symbols: Iterable[str] | None = None,
    baseline_symbols: list[Iterable[str]] | None = None,
) -> float | None:
    """Top-three share of positive excess pre-turnover, using baseline medians.

    When point-in-time membership changes the number of constituents, raw turnover vectors are aligned by
    symbol before taking medians. Symbols absent on a trailing day are ignored in that symbol's baseline.
    """

    current = np.asarray(list(current_pre_turnover), dtype=float)
    w = np.asarray(list(weights), dtype=float)
    if current.size == 0 or current.shape[0] != w.shape[0] or len(baseline_pre_turnovers) < min_periods:
        return None
    baseline_rows = [np.asarray(list(row), dtype=float) for row in baseline_pre_turnovers]
    if current_symbols is not None and baseline_symbols is not None:
        cur_symbols = list(current_symbols)
        base_symbols = [list(x) for x in baseline_symbols]
        union = sorted(set(cur_symbols) | {symbol for row in base_symbols for symbol in row})
        positions = {symbol: i for i, symbol in enumerate(union)}

        def aligned(values: np.ndarray, symbols: list[str]) -> np.ndarray:
            out = np.full(len(union), np.nan, dtype=float)
            for value, symbol in zip(values, symbols, strict=False):
                out[positions[symbol]] = value
            return out

        if len(cur_symbols) != current.size or len(w) != current.size:
            return None
        if any(len(symbols) != row.size for symbols, row in zip(base_symbols, baseline_rows, strict=False)):
            return None
        current = aligned(current, cur_symbols)
        w = aligned(w, cur_symbols)
        baseline = np.asarray([aligned(row, symbols) for row, symbols in zip(baseline_rows, base_symbols, strict=False)])
    else:
        if any(row.size != current.size for row in baseline_rows):
            return None
        baseline = np.asarray(baseline_rows, dtype=float)
    if baseline.ndim != 2 or baseline.shape[1] != current.size:
        return None
    with np.errstate(invalid="ignore"):
        observed = np.isfinite(baseline).any(axis=0)
        medians = np.full(baseline.shape[1], np.nan)
        medians[observed] = np.nanmedian(baseline[:, observed], axis=0)
    valid = np.isfinite(current) & np.isfinite(w) & np.isfinite(medians)
    if not valid.any():
        return None
    excess = np.zeros_like(current, dtype=float)
    excess[valid] = np.maximum(current[valid] - medians[valid], 0.0)
    total = float(excess.sum())
    if total <= 0.0:
        return 0.0
    finite_w = np.where(np.isfinite(w), w, -np.inf)
    top3 = np.argsort(-finite_w)[: min(3, int(valid.sum()))]
    top3 = np.asarray([i for i in top3 if valid[i]], dtype=int)
    return float(excess[top3].sum() / total) if top3.size else None
