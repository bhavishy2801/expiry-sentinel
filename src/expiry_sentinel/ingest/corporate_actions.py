"""Corporate-action adjustment helpers.

Upstox historical prices can be adjusted for later splits/bonuses. Features are intentionally return-
and ratio-based. This module provides explicit adjustment utilities for turnover QA rather than hiding
corporate-action assumptions inside feature code.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class CorporateAction:
    symbol: str
    ex_date: date
    factor: float
    action_type: str
    source: str


def load_corporate_actions(path: Path) -> list[CorporateAction]:
    """Load an optional manually curated corporate-action CSV.

    Expected columns: `symbol,ex_date,factor,action_type,source`. The factor is the multiplier applied
    to pre-adjusted historical prices to obtain contemporaneous prices (for example approximately 2.0
    for HDFCBANK prices before its 1:1 bonus when a data vendor has halved historical prices).
    """

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return [
        CorporateAction(
            symbol=row["symbol"].upper(),
            ex_date=date.fromisoformat(row["ex_date"]),
            factor=float(row["factor"]),
            action_type=row.get("action_type", ""),
            source=row.get("source", ""),
        )
        for row in rows
    ]


def factor_for(actions: list[CorporateAction], symbol: str, on: date) -> float:
    """Cumulative contemporaneous-price factor for a symbol/date."""

    factor = 1.0
    for action in actions:
        if action.symbol == symbol.upper() and on < action.ex_date:
            factor *= action.factor
    return factor


def infer_price_adjustment(vendor_close: float, official_close: float, *, tolerance: float = 0.01) -> float:
    """Infer vendor adjustment as official/vendor close.

    Returns 1.0 when either input is non-positive or the ratio is within tolerance of one. This is a QA
    diagnostic, not a corporate-action certificate.
    """

    if vendor_close <= 0 or official_close <= 0:
        return 1.0
    ratio = official_close / vendor_close
    return 1.0 if abs(ratio - 1.0) <= tolerance else ratio


def contemporaneous_turnover(
    adjusted_close: float,
    reported_volume: float,
    price_factor: float,
    *,
    volume_adjusted_inversely: bool = True,
) -> float:
    """Estimate contemporaneous rupee turnover under an explicit volume-adjustment assumption.

    If a vendor halves historical prices for a 1:1 bonus and correspondingly doubles historical volume,
    adjusted close times reported volume is already economically consistent. If volume is not adjusted,
    multiplying price by `price_factor` is appropriate. The caller must choose and document the
    assumption; feature code does not silently choose one.
    """

    if volume_adjusted_inversely:
        return adjusted_close * reported_volume
    return adjusted_close * price_factor * reported_volume
