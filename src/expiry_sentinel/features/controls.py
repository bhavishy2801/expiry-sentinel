"""Control variables recorded for confound analysis; never used as detector inputs."""

from __future__ import annotations

import contextlib
from datetime import date

import numpy as np
import polars as pl


def event_calendar() -> dict[date, list[str]]:
    """Small auditable scheduled-event calendar.

    This seed intentionally contains only major scheduled macro events in the primary period. Major
    constituent-results flags require manual review before use in inference and are therefore not
    guessed here.
    """

    rows: dict[date, list[str]] = {
        date(2023, 2, 1): ["union_budget"],
        date(2024, 2, 1): ["union_budget_interim"],
        date(2025, 2, 1): ["union_budget"],
    }
    for year in (2023, 2024, 2025):
        for month, day in ((2, 8), (4, 6), (6, 8), (8, 10), (10, 6), (12, 8)):
            with contextlib.suppress(ValueError):
                rows.setdefault(date(year, month, day), []).append("rbi_policy_approx")
    return rows


def add_control_columns(
    df: pl.DataFrame,
    *,
    rebalance_dates: set[date] | None = None,
    expiry_types: dict[date, str] | None = None,
    index: str = "",
) -> pl.DataFrame:
    """Attach controls available without Tier-2 data."""

    rebalance_dates = rebalance_dates or set()
    expiry_types = expiry_types or {}
    events = event_calendar()
    rows = []
    for row in df.select("date").iter_rows(named=True):
        day = row["date"]
        rows.append(
            {
                "date": day,
                "control_rebalance_day": day in rebalance_dates,
                "control_expiry_type": expiry_types.get(day, "nonexpiry"),
                "control_event_flags": ",".join(events.get(day, [])),
                "control_days_since_expiry_rule_change": days_since_expiry_rule_change(day, index),
            }
        )
    controls = pl.DataFrame(rows, infer_schema_length=len(rows))
    return df.join(controls, on="date", how="left")


EXPIRY_RULE_EVENTS: dict[str, list[date]] = {
    "BANKNIFTY": [date(2023, 9, 1), date(2024, 11, 20)],
    "NIFTY": [date(2023, 9, 1), date(2025, 4, 4)],
}


def days_since_expiry_rule_change(day: date, index: str) -> int | None:
    """Days since the most recent documented expiry-rule/regime event for an index."""

    events = [d for d in EXPIRY_RULE_EVENTS.get(index.upper(), []) if d <= day]
    return (day - max(events)).days if events else None


def numeric_control_matrix(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    """Numeric matrix for confound regressions with missing values mean-imputed by stats code."""

    arrays = []
    for col in columns:
        if col in df.columns:
            arrays.append(df.get_column(col).to_numpy().astype(float))
        else:
            arrays.append(np.full(df.height, np.nan))
    return np.column_stack(arrays) if arrays else np.empty((df.height, 0))
