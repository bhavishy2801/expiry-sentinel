"""Strategy A features: pattern consistent with alleged intraday index manipulation."""

from __future__ import annotations

import math
from collections.abc import Iterable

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
TIER2_A_FEATURES = ["A6", "A7"]


def compute_strategy_a_raw(inputs: DayFeatureInputs) -> dict[str, object]:
    """Compute unnormalized Strategy A quantities for one day."""

    index_ret, market_ret, residual = residual_returns(
        inputs.index_close,
        inputs.market_close,
        inputs.market_weights,
        inputs.beta,
    )
    sigma = residual_volatility(residual)
    cp = find_changepoint(residual, inputs.times)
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
        "A6": None,
        "A7": None,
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
) -> float | None:
    """Top-three share of positive excess pre-turnover, using baseline medians."""

    current = np.asarray(list(current_pre_turnover), dtype=float)
    w = np.asarray(list(weights), dtype=float)
    if current.size == 0 or current.shape[0] != w.shape[0] or len(baseline_pre_turnovers) < min_periods:
        return None
    baseline = np.asarray([list(row) for row in baseline_pre_turnovers], dtype=float)
    if baseline.ndim != 2 or baseline.shape[1] != current.size:
        return None
    medians = np.median(baseline, axis=0)
    excess = np.maximum(current - medians, 0.0)
    total = float(excess.sum())
    if total <= 0.0:
        return 0.0
    top3 = np.argsort(-w)[: min(3, w.size)]
    return float(excess[top3].sum() / total)
