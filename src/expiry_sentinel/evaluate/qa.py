"""Data-quality report for local raw data and feature tables."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl

from expiry_sentinel.config import Settings, get_settings, index_config
from expiry_sentinel.evaluate.run import PRIMARY_END, PRIMARY_START, load_feature_table
from expiry_sentinel.ingest.index_meta import members_on, union_members
from expiry_sentinel.ingest.local import scan_tree
from expiry_sentinel.storage import atomic_write_json

SESSION_BARS = 375


def _in_period(lf: pl.LazyFrame, start: date, end: date) -> pl.LazyFrame:
    stamp = pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata")
    return lf.with_columns(stamp.dt.date().alias("trade_date")).filter(
        pl.col("trade_date").is_between(start, end)
    )


def minute_bar_qa(settings: Settings, dataset: str, symbols: set[str], start: date, end: date) -> dict[str, object]:
    """Rows, duplicates and missing minutes for the symbols one index's features use."""

    tree = scan_tree(settings.raw_dir / "upstox" / "minute" / dataset)
    if tree is None:
        return {"available": False, "reason": "no local minute bars"}
    per_day = (
        _in_period(tree.filter(pl.col("symbol").is_in(sorted(symbols))), start, end)
        .group_by("symbol", "trade_date")
        .agg(pl.len().alias("rows"), pl.col("timestamp").n_unique().alias("minutes"))
        .collect()
    )
    regular = per_day.filter(pl.col("minutes") >= SESSION_BARS // 2)
    expected = regular.height * SESSION_BARS
    return {
        "available": True,
        "symbols_requested": len(symbols),
        "symbols_without_any_bars": sorted(symbols - set(per_day.get_column("symbol").to_list())),
        "rows": int(per_day["rows"].sum()),
        "duplicate_rows": int((per_day["rows"] - per_day["minutes"]).sum()),
        "missing_minute_share_on_regular_days": 1 - float(regular["minutes"].clip(0, SESSION_BARS).sum()) / expected,
    }


def turnover_reconciliation(settings: Settings, symbols: set[str], start: date, end: date) -> dict[str, object]:
    """Minute-bar turnover against NSE's official daily traded value, by symbol-day."""

    minute = scan_tree(settings.raw_dir / "upstox" / "minute" / "cash")
    official = scan_tree(settings.raw_dir / "bhavcopy" / "cm")
    if minute is None or official is None:
        return {"available": False, "reason": "minute bars or NSE cash files missing"}
    wanted = sorted(symbols)
    joined = (
        _in_period(minute.filter(pl.col("symbol").is_in(wanted)), start, end)
        .group_by("symbol", "trade_date")
        .agg((pl.col("close") * pl.col("volume")).sum().alias("minute_turnover"))
        .join(
            official.filter(pl.col("symbol").is_in(wanted), pl.col("series") == "EQ").select(
                "symbol", "trade_date", "total_traded_value"
            ),
            on=["symbol", "trade_date"],
        )
        .filter(pl.col("total_traded_value") > 0)
        .with_columns((pl.col("minute_turnover") / pl.col("total_traded_value")).alias("ratio"))
        .collect()
    )
    ratio = joined.get_column("ratio")
    return {
        "available": True,
        "symbol_days": joined.height,
        "median_ratio": ratio.median(),
        "share_within_5_percent": joined.filter((pl.col("ratio") - 1).abs() <= 0.05).height / joined.height,
        "lowest_symbol_median": joined.group_by("symbol").agg(pl.col("ratio").median()).sort("ratio").row(0),
    }


def membership_coverage(settings: Settings, key: str, days: list[date]) -> dict[str, object]:
    """Point-in-time members that have no minute bars, with the number of expiry days affected."""

    cash = settings.raw_dir / "upstox" / "minute" / "cash"
    missing: dict[str, int] = {}
    for day in days:
        for member in members_on(key, day, settings=settings):
            if not (cash / f"symbol={member.symbol}").exists():
                missing[member.symbol] = missing.get(member.symbol, 0) + 1
    return {"expiry_days_checked": len(days), "members_without_bars": missing}


def feature_table_qa(settings: Settings, index: str) -> dict[str, object]:
    """Fallback flags and completeness on primary-period expiry days."""

    df = load_feature_table(settings, index).filter(
        pl.col("date").is_between(PRIMARY_START, PRIMARY_END), pl.col("day_type") == "expiry"
    )
    z = [c for c in df.columns if c.endswith("_z")]
    return {
        "expiry_rows": df.height,
        "weight_fallback_days": int(df["weight_fallback"].sum()),
        "beta_fallback_days": int(df["beta_fallback"].sum()),
        "mean_missing_minute_share": df["missing_share"].mean(),
        "missing_z_scores": {c: int(df[c].null_count()) for c in z if df[c].null_count()},
    }


def write_qa_report(settings: Settings | None = None, *, index: str = "BANKNIFTY") -> Path:
    """Write `results/data_quality.json` for the primary period."""

    settings = settings or get_settings()
    cfg = index_config(index)
    start, end = PRIMARY_START, PRIMARY_END
    target = {m.symbol for m in union_members(cfg.membership_key, start, end, settings=settings)}
    market = {m.symbol for m in union_members(cfg.market_membership_key, start, end, settings=settings)}
    table = load_feature_table(settings, index)
    expiries = table.filter(pl.col("date").is_between(start, end), pl.col("day_type") == "expiry")
    fo = scan_tree(settings.raw_dir / "bhavcopy" / "fo")
    fo_rows = (
        fo.filter(pl.col("trade_date").is_between(start, end)).select(pl.len()).collect().item() if fo is not None else 0
    )
    payload: dict[str, object] = {
        "index": index,
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "constituent_and_market_minute_bars": minute_bar_qa(settings, "cash", target | market, start, end),
        "index_minute_bars": minute_bar_qa(settings, "index", {cfg.index, cfg.market_index, "INDIAVIX"}, start, end),
        "nse_fo_rows_scanned": int(fo_rows),
        "turnover_vs_nse": turnover_reconciliation(settings, target, start, end),
        "target_membership": membership_coverage(settings, cfg.membership_key, expiries["date"].to_list()),
        "market_membership": membership_coverage(settings, cfg.market_membership_key, expiries["date"].to_list()),
        "features": feature_table_qa(settings, index),
        "not_done": "Estimated index weights were not checked against published factsheet weights.",
    }
    path = settings.results_dir / "data_quality.json"
    atomic_write_json(path, payload)
    return path
