"""High-level public-data ingestion orchestration."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import polars as pl

from expiry_sentinel.config import AUX_INDEX_KEYS, Settings, get_settings, index_config
from expiry_sentinel.ingest.bhavcopy import ingest_bhavcopies
from expiry_sentinel.ingest.index_meta import (
    ensure_reference_files,
    union_members,
)
from expiry_sentinel.ingest.local import load_minute_bars
from expiry_sentinel.ingest.upstox import UpstoxClient, ingest_minute_candles
from expiry_sentinel.storage import hive_path

LogFn = Callable[[str], None]


def _master_instrument_keys(master: pl.DataFrame) -> dict[str, str]:
    if master.height == 0 or "trading_symbol" not in master.columns:
        return {}
    rows = master.filter(pl.col("segment").eq("NSE_EQ"))
    if "instrument_type" in rows.columns:
        rows = rows.filter(pl.col("instrument_type").eq("EQ"))
    rows = rows.select("trading_symbol", "instrument_key")
    return {str(row["trading_symbol"]): str(row["instrument_key"]) for row in rows.iter_rows(named=True)}


def ingest_index_universe(
    index: str,
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    refresh: bool = False,
    include_bhavcopy: bool = True,
    missing_only: bool = False,
    log: LogFn | None = None,
) -> dict[str, object]:
    """Ingest all public data needed for one target index.

    The function is idempotent because API responses and bhavcopy zips are cached and parquet monthly
    partitions are overwritten rather than appended. `missing_only` skips any symbol whose first and last
    requested months are already stored, which makes extending the universe cheap.
    """

    settings = settings or get_settings()
    cfg = index_config(index)
    emit = log or (lambda _msg: None)
    emit("ensuring point-in-time membership reference")
    ensure_reference_files(settings, refresh=refresh)

    stats: dict[str, object] = {"index": cfg.index, "cash": {}, "index_bars": {}}
    if include_bhavcopy:
        emit("ingesting NSE cash and F&O bhavcopy")
        stats["bhavcopy"] = ingest_bhavcopies(start, end, settings=settings, refresh=refresh)

    target = union_members(cfg.membership_key, start, end, settings=settings)
    market = union_members(cfg.market_membership_key, start, end, settings=settings)
    by_symbol = {m.symbol: m for m in target + market if m.symbol}
    client = UpstoxClient(settings)
    master, master_source = client.download_instrument_master(refresh=refresh)
    master_keys = _master_instrument_keys(master)
    stats["instrument_master_source"] = master_source

    def one_cash(item: tuple[str, object]) -> tuple[str, object]:
        symbol, member = item
        key = master_keys.get(symbol) or master_keys.get(member.current_symbol) or member.instrument_key  # type: ignore[attr-defined]
        if not key:
            return symbol, "error: no instrument key resolved"
        try:
            return symbol, ingest_minute_candles(
                symbol=symbol,
                instrument_key=key,
                start=start,
                end=end,
                dataset="cash",
                settings=settings,
                refresh=refresh,
                client=client,
            )
        except Exception as exc:
            return symbol, f"error: {exc}"

    def stored(dataset: str, symbol: str) -> bool:
        root = settings.raw_dir / "upstox" / "minute" / dataset
        return all(
            hive_path(root, {"symbol": symbol, "year": d.year, "month": f"{d.month:02d}"}).exists()
            for d in (start, end)
        )

    cash_items = sorted(by_symbol.items())
    if missing_only:
        cash_items = [item for item in cash_items if not stored("cash", item[0])]
        emit(f"{len(cash_items)} cash symbols need backfilling")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(one_cash, item): item[0] for item in cash_items}
        for future in as_completed(futures):
            symbol, result = future.result()
            stats["cash"][symbol] = result  # type: ignore[index]
            emit(f"finished minute bars {symbol}: {result if isinstance(result, int) else str(result)[:180]}")

    index_keys = {cfg.index: cfg.upstox_key, cfg.market_index: AUX_INDEX_KEYS[cfg.market_index]}
    if "INDIAVIX" in AUX_INDEX_KEYS:
        index_keys["INDIAVIX"] = AUX_INDEX_KEYS["INDIAVIX"]
    for symbol, key in index_keys.items():
        if missing_only and stored("index", symbol):
            continue
        emit(f"ingesting index minute bars {symbol}")
        try:
            stats["index_bars"][symbol] = ingest_minute_candles(  # type: ignore[index]
                symbol=symbol,
                instrument_key=key,
                start=start,
                end=end,
                dataset="index",
                settings=settings,
                refresh=refresh,
                client=client,
            )
        except Exception as exc:
            emit(f"error ingesting index {symbol}: {exc}")
            stats["index_bars"][symbol] = f"error: {exc}"  # type: ignore[index]

    if include_bhavcopy:
        # Weekend sessions (budget days, disaster-recovery drills) are only visible in the minute bars.
        bars = load_minute_bars(
            settings.raw_dir / "upstox" / "minute", dataset="index", symbols={cfg.index}, start=start, end=end
        )
        weekend = [d for d in bars["timestamp"].dt.date().unique() if d.weekday() >= 5] if bars.height else []
        if weekend:
            emit(f"ingesting bhavcopy for {len(weekend)} weekend sessions")
            stats["bhavcopy_weekend"] = ingest_bhavcopies(
                min(weekend), max(weekend), settings=settings, refresh=refresh, extra_days=weekend
            )
    return stats
