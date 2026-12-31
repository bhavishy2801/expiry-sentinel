"""Readers for locally materialized hive-partitioned parquet trees.

A missing directory means "not ingested" and yields an empty frame. Any other failure (corrupt file,
schema drift) raises: silently returning no data would look like a market with no trades.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl


def scan_tree(root: Path) -> pl.LazyFrame | None:
    if not root.exists() or next(root.rglob("*.parquet"), None) is None:
        return None
    return pl.scan_parquet(str(root / "**" / "*.parquet"), hive_partitioning=False)


def load_minute_bars(
    root: Path,
    *,
    dataset: str,
    symbols: set[str] | None = None,
    start: date | None = None,
    end: date | None = None,
) -> pl.DataFrame:
    """Load minute bars with Asia/Kolkata timestamps, optionally limited by symbol and local date."""

    lf = scan_tree(root / dataset)
    if lf is None:
        return pl.DataFrame()
    lf = lf.with_columns(pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata"))
    if symbols:
        lf = lf.filter(pl.col("symbol").cast(pl.String).is_in(sorted(symbols)))
    if start is not None:
        lf = lf.filter(pl.col("timestamp").dt.date().ge(start))
    if end is not None:
        lf = lf.filter(pl.col("timestamp").dt.date().le(end))
    return lf.collect()


def load_bhavcopy(
    root: Path,
    segment: str,
    start: date,
    end: date,
    *,
    symbols: set[str] | None = None,
) -> pl.DataFrame:
    lf = scan_tree(root / segment)
    if lf is None:
        return pl.DataFrame()
    lf = lf.filter(pl.col("trade_date").ge(start), pl.col("trade_date").le(end))
    if symbols:
        lf = lf.filter(pl.col("symbol").str.to_uppercase().is_in(sorted(s.upper() for s in symbols)))
    return lf.collect()
