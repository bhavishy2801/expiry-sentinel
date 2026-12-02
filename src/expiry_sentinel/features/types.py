"""Typed inputs shared by feature calculators."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

import numpy as np


@dataclass
class DayFeatureInputs:
    """Aligned arrays needed to compute one day's public-data features.

    All arrays are regular-session minute arrays aligned to `times`. `next_market_return_0930` is the
    broad-market log return from this day's close to the next trading day's 09:30 minute. It is used
    only by declared next-day feature B4.
    """

    day: date
    index: str
    times: list[datetime]
    index_open: float
    index_close: np.ndarray
    constituent_close: np.ndarray
    constituent_volume: np.ndarray
    constituent_symbols: list[str]
    constituent_weights: np.ndarray
    market_close: np.ndarray
    market_weights: np.ndarray
    beta: float
    prev_index_close: float | None = None
    next_index_level_0930: float | None = None
    next_market_return_0930: float | None = None
    settlement_value: float | None = None
    prev_option_oi_by_strike: dict[float, float] = field(default_factory=dict)
    option_notional_turnover: float = 0.0
    cash_turnover: float = 0.0
    index_futures_turnover: float = 0.0
    stock_futures_turnover: float = 0.0
    day_type: str = "expiry"
    missing_share: float = 0.0
    weight_fallback: bool = False
    beta_fallback: bool = False
