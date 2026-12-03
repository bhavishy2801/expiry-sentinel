"""Export compact chart artifacts for a read-only dashboard deployment.

The full raw minute-data tree is large and should not be committed or deployed. This script
materializes only the two aggregated series needed by the Streamlit day-forensics view:
beta-adjusted index/market paths and row-normalized 15-minute constituent turnover shares.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW_MINUTE = ROOT / "data" / "raw" / "upstox" / "minute"
FEATURES = ROOT / "data" / "features"
RESULTS = ROOT / "results"
DEFAULT_OUTPUT = ROOT / "data" / "deploy"

INDEXES = {
    "BANKNIFTY": {"index": "BANKNIFTY", "market_index": "NIFTY"},
    "NIFTY": {"index": "NIFTY", "market_index": "NIFTYNEXT50"},
}


def source_frame(index: str) -> pl.DataFrame:
    """Mirror the dashboard's row selection for the day-forensics date selector."""

    scored = RESULTS / "tier1_banknifty_scored.parquet"
    if index == "BANKNIFTY" and scored.exists():
        frame = pl.read_parquet(scored)
    else:
        frame = pl.read_parquet(FEATURES / f"index={index}" / "features.parquet")
    return frame.select(["date", "index", "beta", "constituent_symbols"]).sort("date")


def symbol_list(value: object) -> list[str]:
    if hasattr(value, "to_list"):
        return [str(x) for x in value.to_list()]  # type: ignore[union-attr]
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return []


def source_rows() -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {}
    for index in INDEXES:
        records: list[dict[str, Any]] = []
        for row in source_frame(index).iter_rows(named=True):
            beta = row.get("beta")
            records.append(
                {
                    "date": row["date"],
                    "index": index,
                    "beta": float(beta) if beta is not None and np.isfinite(beta) else 1.0,
                    "symbols": symbol_list(row.get("constituent_symbols")),
                }
            )
        rows[index] = records
    return rows


def scan_month(root: Path, dataset: str, year: int, month: int) -> pl.LazyFrame | None:
    base = root / dataset
    month_pattern = f"symbol=*/year={year}/month={month:02d}/*.parquet"
    if not list(base.glob(month_pattern)):
        return None
    pattern = str(base / "symbol=*" / f"year={year}" / f"month={month:02d}" / "*.parquet")
    try:
        return pl.scan_parquet(pattern, hive_partitioning=False)
    except Exception:
        return None


def load_index_frame(start: date, end: date) -> pl.DataFrame:
    symbols = sorted({cfg["index"] for cfg in INDEXES.values()} | {cfg["market_index"] for cfg in INDEXES.values()})
    scans: list[pl.LazyFrame] = []
    cursor = date(start.year, start.month, 1)
    while cursor <= end:
        scan = scan_month(RAW_MINUTE, "index", cursor.year, cursor.month)
        if scan is not None:
            scans.append(scan)
        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)
    if not scans:
        return pl.DataFrame()
    lf = pl.concat(scans).filter(pl.col("symbol").is_in(symbols))
    lf = lf.with_columns(pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata"))
    lf = lf.filter(pl.col("timestamp").dt.date().ge(start), pl.col("timestamp").dt.date().le(end))
    try:
        return lf.select(["timestamp", "symbol", "close"]).collect()
    except Exception:
        return pl.DataFrame()


def build_index_paths(rows_by_index: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    all_dates = [row["date"] for rows in rows_by_index.values() for row in rows]
    if not all_dates:
        return pd.DataFrame()
    frame = load_index_frame(min(all_dates), max(all_dates))
    if frame.is_empty():
        return pd.DataFrame()

    parts: list[pd.DataFrame] = []
    for index, rows in rows_by_index.items():
        cfg = INDEXES[index]
        pair = frame.filter(pl.col("symbol").is_in([cfg["index"], cfg["market_index"]]))
        if pair.is_empty():
            continue
        pdf = pair.to_pandas()
        wide = pdf.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last").sort_index()
        if cfg["index"] not in wide.columns or cfg["market_index"] not in wide.columns:
            continue
        wide = wide[[cfg["index"], cfg["market_index"]]].copy()
        wide = wide.dropna()
        if wide.empty:
            continue
        returns = np.log(wide / wide.shift(1))
        day_index = pd.Series(wide.index.date, index=wide.index)
        for row in rows:
            mask = day_index.eq(row["date"])
            if not bool(mask.any()):
                continue
            day_returns = returns.loc[mask]
            day_levels = wide.loc[mask]
            part = pd.DataFrame(
                {
                    "index": index,
                    "date": row["date"].isoformat(),
                    "time": day_levels.index,
                    "index_cumret": day_returns[cfg["index"]].fillna(0.0).cumsum(),
                    "market_cumret": day_returns[cfg["market_index"]].fillna(0.0).cumsum(),
                    "residual_cumret": (
                        day_returns[cfg["index"]].fillna(0.0)
                        - row["beta"] * day_returns[cfg["market_index"]].fillna(0.0)
                    ).cumsum(),
                    "beta": row["beta"],
                }
            )
            parts.append(part)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def load_cash_month(year: int, month: int, symbols: set[str], days: set[date]) -> pl.DataFrame:
    scan = scan_month(RAW_MINUTE, "cash", year, month)
    if scan is None or not symbols:
        return pl.DataFrame()
    lf = scan.filter(pl.col("symbol").is_in(sorted(symbols)))
    lf = lf.with_columns(pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata"))
    lf = lf.filter(pl.col("timestamp").dt.date().is_in(sorted(days)))
    try:
        return lf.select(["timestamp", "symbol", "close", "volume"]).collect()
    except Exception:
        return pl.DataFrame()


def build_constituent_heatmaps(rows_by_index: dict[str, list[dict[str, Any]]]) -> pd.DataFrame:
    by_month: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for rows in rows_by_index.values():
        for row in rows:
            by_month[(row["date"].year, row["date"].month)].append(row)

    parts: list[pd.DataFrame] = []
    for (year, month), items in sorted(by_month.items()):
        symbols = {symbol for row in items for symbol in row["symbols"]}
        days = {row["date"] for row in items}
        frame = load_cash_month(year, month, symbols, days)
        if frame.is_empty():
            continue
        pdf = frame.to_pandas()
        if pdf.empty:
            continue
        pdf["day"] = pdf["timestamp"].dt.date
        pdf["turnover"] = pdf["close"].astype(float) * pdf["volume"].astype(float)
        pdf["bucket"] = pdf["timestamp"].dt.floor("15min").dt.strftime("%H:%M")
        grouped = pdf.groupby(["day", "symbol", "bucket"], as_index=False)["turnover"].sum()
        grouped_by_day = {day: grouped[grouped["day"].eq(day)] for day in grouped["day"].unique()}

        for row in items:
            group = grouped_by_day.get(row["date"])
            if group is None or not row["symbols"]:
                continue
            group = group[group["symbol"].isin(row["symbols"])]
            if group.empty:
                continue
            pivot = group.pivot(index="symbol", columns="bucket", values="turnover").fillna(0.0)
            totals = pivot.sum(axis=1).replace(0.0, np.nan)
            shares = pivot.div(totals, axis=0).fillna(0.0)
            shares = shares[sorted(shares.columns)]
            long = shares.reset_index().melt(id_vars="symbol", var_name="bucket", value_name="share")
            long["index"] = row["index"]
            long["date"] = row["date"].isoformat()
            parts.append(long[["index", "date", "symbol", "bucket", "share"]])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows = source_rows()
    print({index: len(items) for index, items in rows.items()})
    index_paths = build_index_paths(rows)
    print(f"index path rows: {len(index_paths):,}")
    heatmaps = build_constituent_heatmaps(rows)
    print(f"constituent heatmap rows: {len(heatmaps):,}")

    args.output.mkdir(parents=True, exist_ok=True)
    index_path = args.output / "index_paths.parquet"
    heatmap_path = args.output / "constituent_heatmaps.parquet"
    index_paths.to_parquet(index_path, index=False, compression="zstd")
    heatmaps.to_parquet(heatmap_path, index=False, compression="zstd")
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(),
        "source": "aggregated from local raw minute bars; not raw tick or minute redistribution",
        "selected_days": {index: len(items) for index, items in rows.items()},
        "index_path_rows": len(index_paths),
        "index_path_days": int(index_paths[["index", "date"]].drop_duplicates().shape[0]) if not index_paths.empty else 0,
        "heatmap_rows": len(heatmaps),
        "heatmap_days": int(heatmaps[["index", "date"]].drop_duplicates().shape[0]) if not heatmaps.empty else 0,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
