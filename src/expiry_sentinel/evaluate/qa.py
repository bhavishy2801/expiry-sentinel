"""Data-quality reporting for cached minute bars and feature tables."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.ingest.local import load_minute_bars
from expiry_sentinel.storage import atomic_write_json


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def minute_bar_qa(
    settings: Settings,
    *,
    dataset: str,
    start: date | None = None,
    end: date | None = None,
) -> list[dict[str, object]]:
    """Aggregate row/missing/zero-volume/duplicate diagnostics by symbol."""

    df = load_minute_bars(settings.raw_dir / "upstox" / "minute", dataset=dataset, start=start, end=end)
    if df.height == 0:
        return []
    df = df.with_columns(pl.col("timestamp").dt.date().alias("trade_date"))
    rows = []
    for key, part in df.partition_by("symbol", as_dict=True, maintain_order=False).items():
        symbol = str(key[0] if isinstance(key, tuple) else key)
        days = part.get_column("trade_date").n_unique()
        duplicates = int(part.height - part.unique(subset=["symbol", "timestamp"]).height)
        zero_volume = int(part.filter(pl.col("volume").eq(0)).height) if "volume" in part.columns else 0
        expected = int(days * 375)
        missing = max(expected - int(part.height), 0)
        rows.append(
            {
                "dataset": dataset,
                "symbol": symbol,
                "rows": int(part.height),
                "trading_days": int(days),
                "expected_rows_if_complete": expected,
                "missing_rows_vs_375_per_day": missing,
                "missing_share": missing / expected if expected else None,
                "zero_volume_rows": zero_volume,
                "duplicate_symbol_timestamp_rows": duplicates,
                "first_date": str(part.get_column("trade_date").min()),
                "last_date": str(part.get_column("trade_date").max()),
            }
        )
    return sorted(rows, key=lambda x: str(x["symbol"]))


def feature_table_qa(settings: Settings, index: str) -> dict[str, object]:
    """Summarize fallback flags and feature completeness in a materialized feature table."""

    path = settings.feature_dir / f"index={index.upper()}" / "features.parquet"
    if not path.exists():
        return {"available": False, "reason": f"missing {path}"}
    df = pl.read_parquet(path)
    z_columns = [c for c in df.columns if c.endswith("_z")]
    completeness = {
        c: (df.height - int(df.get_column(c).null_count())) / df.height if df.height else None
        for c in z_columns
    }
    return {
        "available": True,
        "rows": df.height,
        "expiry_rows": int(df.filter(pl.col("day_type").eq("expiry")).height) if "day_type" in df.columns else None,
        "weight_fallback_share": _float_or_none(df.get_column("weight_fallback").mean()) if "weight_fallback" in df.columns else None,
        "beta_fallback_share": _float_or_none(df.get_column("beta_fallback").mean()) if "beta_fallback" in df.columns else None,
        "mean_missing_share": _float_or_none(df.get_column("missing_share").mean()) if "missing_share" in df.columns else None,
        "z_completeness": completeness,
    }


def write_qa_report(settings: Settings | None = None, *, index: str = "BANKNIFTY") -> Path:
    """Write `results/data_qa.json` and return its path."""

    settings = settings or get_settings()
    payload = {
        "cash_minute_bars": minute_bar_qa(settings, dataset="cash"),
        "index_minute_bars": minute_bar_qa(settings, dataset="index"),
        "feature_table": feature_table_qa(settings, index),
        "notes": [
            "A complete regular session has 375 one-minute bar-open slots.",
            "Weight estimates are validated indirectly through fallback flags and R2 diagnostics; factsheet "
            "validation requires a dated external factsheet snapshot and is not hand-entered.",
        ],
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    path = settings.results_dir / "data_qa.json"
    atomic_write_json(path, payload)
    return path
