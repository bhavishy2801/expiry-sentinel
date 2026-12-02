"""Trading-day and expiry calendar utilities.

Expiry status is derived from contract expiry fields in bhavcopy, never from weekday rules.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from expiry_sentinel.config import Settings, get_settings, index_config
from expiry_sentinel.ingest.bhavcopy import expiry_type_by_chain, extract_index_expiry_days
from expiry_sentinel.ingest.local import load_bhavcopy


def trading_days_from_bars(bars: pl.DataFrame) -> list[date]:
    if bars.height == 0 or "timestamp" not in bars.columns:
        return []
    values = bars.select(pl.col("timestamp").dt.date().alias("date")).unique().sort("date")
    return values.get_column("date").to_list()


def build_expiry_calendar(
    index: str,
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
) -> pl.DataFrame:
    """Build expiry calendar rows `[date,index,expiry_type]` from stored F&O bhavcopy."""

    settings = settings or get_settings()
    cfg = index_config(index)
    fo = load_bhavcopy(settings.raw_dir / "bhavcopy", "fo", start, end)
    if fo.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "index": pl.String, "expiry_type": pl.String})
    expiry_rows = extract_index_expiry_days(fo, cfg.bhavcopy_symbol)
    records = []
    for row in expiry_rows.iter_rows(named=True):
        day = row["trade_date"]
        records.append(
            {
                "date": day,
                "index": cfg.index,
                "expiry_type": expiry_type_by_chain(
                    fo.filter(pl.col("trade_date") == day), cfg.bhavcopy_symbol, day
                ),
            }
        )
    return pl.DataFrame(records) if records else pl.DataFrame(
        schema={"date": pl.Date, "index": pl.String, "expiry_type": pl.String}
    )


def day_type_frame(trading_days: list[date], expiry_days: set[date]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": trading_days,
            "day_type": ["expiry" if day in expiry_days else "nonexpiry" for day in trading_days],
        }
    )
