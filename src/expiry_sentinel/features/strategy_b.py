"""Strategy B features: pattern consistent with alleged extended marking the close."""

from __future__ import annotations

import math
from datetime import time

import numpy as np

from expiry_sentinel.features.blocks import (
    minute_mask,
    residual_returns,
    residual_volatility,
    sign,
    weighted_turnover,
)
from expiry_sentinel.features.types import DayFeatureInputs

TIER1_B_FEATURES = ["B1_60", "B1_30", "B2", "B3", "B4", "B5", "B7"]
TIER2_B_FEATURES = ["B6"]


def _sum_window(values: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sum(values[mask]))


def strike_crossing_share(
    level_1430: float,
    settlement: float,
    oi_by_strike: dict[float, float],
) -> float | None:
    """Share of near-ATM previous-day option OI at strikes crossed into settlement."""

    if level_1430 <= 0 or settlement <= 0 or not oi_by_strike:
        return None
    near_total = sum(
        oi for strike, oi in oi_by_strike.items() if abs(strike - level_1430) <= 0.05 * level_1430
    )
    if near_total <= 0:
        return None
    if settlement > level_1430:
        crossed = sum(oi for strike, oi in oi_by_strike.items() if level_1430 < strike <= settlement)
    elif settlement < level_1430:
        crossed = sum(oi for strike, oi in oi_by_strike.items() if settlement <= strike < level_1430)
    else:
        crossed = 0.0
    return float(crossed / near_total)


def compute_strategy_b_raw(inputs: DayFeatureInputs) -> dict[str, object]:
    """Compute unnormalized Strategy B quantities for one day."""

    _index_ret, _market_ret, residual = residual_returns(
        inputs.index_close,
        inputs.market_close,
        inputs.market_weights,
        inputs.beta,
    )
    sigma = residual_volatility(residual)
    last60 = minute_mask(inputs.times, time(14, 30), time(15, 29))
    last30 = minute_mask(inputs.times, time(15, 0), time(15, 29))
    daytime = minute_mask(inputs.times, time(9, 30), time(14, 29))
    turnover_w = weighted_turnover(
        inputs.constituent_close,
        inputs.constituent_volume,
        inputs.constituent_weights,
    )
    full_turnover = float(np.sum(turnover_w))
    last60_turnover = float(np.sum(turnover_w[last60]))
    daytime_turnover = float(np.sum(turnover_w[daytime]))

    sum60 = _sum_window(residual, last60)
    sum30 = _sum_window(residual, last30)
    abs60 = float(np.sum(np.abs(residual[last60])))
    b1_60 = abs(sum60) / sigma if sigma > 0 else None
    b1_30 = abs(sum30) / sigma if sigma > 0 else None
    b2 = last60_turnover / full_turnover if full_turnover > 0 else None
    b3 = abs(sum60) / abs60 if abs60 > 0 else 0.0

    b4 = None
    if (
        sigma > 0
        and inputs.next_index_level_0930
        and inputs.next_index_level_0930 > 0
        and inputs.index_close[-1] > 0
        and inputs.next_market_return_0930 is not None
    ):
        next_index_return = math.log(inputs.next_index_level_0930 / inputs.index_close[-1])
        next_residual = next_index_return - inputs.beta * inputs.next_market_return_0930
        b4 = -sign(sum60) * next_residual / sigma

    close_candidates = np.flatnonzero(minute_mask(inputs.times, time(14, 30), time(14, 30)))
    level_1430 = float(inputs.index_close[close_candidates[0]]) if close_candidates.size else None
    settlement = inputs.settlement_value or float(inputs.index_close[-1])
    b5 = (
        strike_crossing_share(level_1430, settlement, inputs.prev_option_oi_by_strike)
        if level_1430 is not None
        else None
    )

    share_last60 = last60_turnover / full_turnover if full_turnover > 0 else None
    share_daytime = daytime_turnover / full_turnover if full_turnover > 0 else None
    b7 = share_last60 / share_daytime if share_last60 is not None and share_daytime is not None and share_daytime > 0 else None

    return {
        "date": inputs.day,
        "index": inputs.index,
        "day_type": inputs.day_type,
        "B1_60": b1_60,
        "B1_30": b1_30,
        "B2": b2,
        "B3": b3,
        "B4": b4,
        "B5": b5,
        "B6": None,
        "B7": b7,
        "close_move_residual_60": sum60,
        "level_1430": level_1430,
        "settlement_value": settlement,
        "last60_turnover_share": share_last60,
        "residual_volatility": sigma,
        "beta": inputs.beta,
        "missing_share": inputs.missing_share,
        "weight_fallback": inputs.weight_fallback,
        "beta_fallback": inputs.beta_fallback,
    }
