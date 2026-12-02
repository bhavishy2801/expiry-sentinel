"""Readers for locally materialized hive-partitioned parquet trees."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl


def scan_tree(root: Path) -> pl.LazyFrame | None:
    if not root.exists():
        return None
    pattern = str(root / "**" / "*.parquet")
    try:
        return pl.scan_parquet(pattern, hive_partitioning=False)
    except Exception:
        return None


def load_tree(root: Path) -> pl.DataFrame:
    scan = scan_tree(root)
    if scan is None:
        return pl.DataFrame()
    try:
        return scan.collect()
    except Exception:
        return pl.DataFrame()


def load_minute_bars(
    root: Path,
    *,
    dataset: str,
    symbols: set[str] | None = None,
    start: date | None = None,
    end: date | None = None,
) -> pl.DataFrame:
    """Load minute bars with partition columns included when present."""

    base = root / dataset
    scan = scan_tree(base)
    if scan is None:
        return pl.DataFrame()
    lf = scan
    if symbols:
        lf = lf.filter(pl.col("symbol").cast(pl.String).is_in(sorted(symbols)))
    if start is not None:
        lf = lf.filter(pl.col("timestamp").dt.date().ge(start))
    if end is not None:
        lf = lf.filter(pl.col("timestamp").dt.date().le(end))
    try:
        out = lf.collect()
        dtype = out.schema.get("timestamp")
        if out.height and isinstance(dtype, pl.Datetime) and dtype.time_zone != "Asia/Kolkata":
            out = out.with_columns(pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata"))
        return out
    except Exception:
        return pl.DataFrame()


def load_bhavcopy(
    root: Path,
    segment: str,
    start: date,
    end: date,
    *,
    symbols: set[str] | None = None,
) -> pl.DataFrame:
    scan = scan_tree(root / segment)
    if scan is None:
        return pl.DataFrame()
    lf = scan.filter(pl.col("trade_date").ge(start), pl.col("trade_date").le(end))
    if symbols and "symbol" in lf.collect_schema().names():
        lf = lf.filter(pl.col("symbol").str.to_uppercase().is_in(sorted(s.upper() for s in symbols)))
    try:
        return lf.collect()
    except Exception:
        return pl.DataFrame()
