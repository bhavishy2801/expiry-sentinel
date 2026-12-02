"""High-level Tier-1 ingestion orchestration."""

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
    write_membership_reference,
)
from expiry_sentinel.ingest.upstox import UpstoxClient, ingest_minute_candles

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
    tier: int = 1,
    settings: Settings | None = None,
    refresh: bool = False,
    include_bhavcopy: bool = True,
    log: LogFn | None = None,
) -> dict[str, object]:
    """Ingest all public data needed for one target index.

    The function is idempotent because API responses and bhavcopy zips are cached and parquet monthly
    partitions are overwritten rather than appended.
    """

    settings = settings or get_settings()
    cfg = index_config(index)
    emit = log or (lambda _msg: None)
    emit("ensuring point-in-time membership reference")
    ensure_reference_files(settings, refresh=refresh)
    write_membership_reference(settings)

    stats: dict[str, object] = {"index": cfg.index, "tier": tier, "cash": {}, "index_bars": {}}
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

    cash_items = sorted(by_symbol.items())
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

    if tier >= 2 and not settings.upstox_token:
        stats["tier2_warning"] = "tier 2 requested but UPSTOX_TOKEN is not set; expired F&O skipped"
    return stats
