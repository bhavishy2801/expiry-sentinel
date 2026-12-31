"""Control variables recorded for confound analysis; never used as detector inputs."""

from __future__ import annotations

from datetime import date

import polars as pl

# Final (announcement) day of each scheduled RBI Monetary Policy Committee meeting, 2023-01 to 2025-03.
# FY2023-24 and FY2024-25: RBI press releases 55410 and 57580. 2023-02-08 closes the FY2022-23 schedule.
RBI_POLICY_DATES = (
    date(2023, 2, 8), date(2023, 4, 6), date(2023, 6, 8), date(2023, 8, 10), date(2023, 10, 6),
    date(2023, 12, 8), date(2024, 2, 8), date(2024, 4, 5), date(2024, 6, 7), date(2024, 8, 8),
    date(2024, 10, 9), date(2024, 12, 6), date(2025, 2, 7),
)  # fmt: skip
UNION_BUDGET_DATES = (date(2023, 2, 1), date(2024, 2, 1), date(2024, 7, 23), date(2025, 2, 1))


def event_calendar() -> dict[date, list[str]]:
    """Scheduled macro events in the primary period.

    GDP releases and constituent-results dates named in the pre-registration are not included: no
    audited list was compiled, and none is guessed.
    """

    rows: dict[date, list[str]] = {}
    for name, days in (("rbi_policy", RBI_POLICY_DATES), ("union_budget", UNION_BUDGET_DATES)):
        for day in days:
            rows.setdefault(day, []).append(name)
    return rows


def add_control_columns(
    df: pl.DataFrame,
    *,
    rebalance_dates: set[date] | None = None,
    index: str = "",
) -> pl.DataFrame:
    """Attach calendar controls."""

    rebalance_dates = rebalance_dates or set()
    events = event_calendar()
    rows = []
    for row in df.select("date").iter_rows(named=True):
        day = row["date"]
        rows.append(
            {
                "date": day,
                "control_rebalance_day": day in rebalance_dates,
                "control_event_flags": ",".join(events.get(day, [])),
                "control_days_since_expiry_rule_change": days_since_expiry_rule_change(day, index),
            }
        )
    controls = pl.DataFrame(rows, infer_schema_length=len(rows))
    return df.join(controls, on="date", how="left")


EXPIRY_RULE_EVENTS: dict[str, list[date]] = {
    # NSE circular FAOP57540: weekly expiry moved from Thursday to Wednesday for contracts traded from
    # 2023-09-04. Weekly BANKNIFTY contracts ended in November 2024.
    "BANKNIFTY": [date(2023, 9, 4), date(2024, 11, 20)],
    "NIFTY": [],
}


def days_since_expiry_rule_change(day: date, index: str) -> int | None:
    """Days since the most recent documented expiry-rule/regime event for an index."""

    events = [d for d in EXPIRY_RULE_EVENTS.get(index.upper(), []) if d <= day]
    return (day - max(events)).days if events else None
