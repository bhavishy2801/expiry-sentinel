"""Cached, rate-limited Upstox historical candle client.

Tier 1 uses public historical candles for active equity and index instruments. Tier-2 expired
contracts require `UPSTOX_TOKEN` and the appropriate paid Upstox access; that path is isolated so the
project remains fully functional at Tier 1.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import threading
import time
import urllib.parse
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import polars as pl
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.storage import record_manifest, write_parquet_partition

UPSTOX_BASE = "https://api.upstox.com"
INSTRUMENT_MASTER_URL = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"


def _retryable_http_error(exc: BaseException) -> bool:
    """Retry transient network/rate/server failures, not deterministic 400/404 responses."""

    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False



def _one_month_chunk_end(start: date) -> date:
    """Largest inclusive end strictly within the API's calendar-style one-month limit."""

    year = start.year + (1 if start.month == 12 else 0)
    month = 1 if start.month == 12 else start.month + 1
    next_month_start = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = (next_month_start - timedelta(days=1)).day
    anniversary = date(year, month, min(start.day, last_day))
    return anniversary - timedelta(days=1)


class RateLimiter:
    """Simple serialized minimum-interval limiter; intentionally conservative."""

    def __init__(self, min_interval_seconds: float) -> None:
        self.min_interval_seconds = min_interval_seconds
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self.min_interval_seconds
        if sleep_for:
            time.sleep(sleep_for)


@dataclass
class UpstoxClient:
    settings: Settings | None = None

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = get_settings()
        headers = {"Accept": "application/json", "User-Agent": "expiry-sentinel/0.1"}
        if self.settings.upstox_token:
            headers["Authorization"] = f"Bearer {self.settings.upstox_token}"
        self._client = httpx.Client(
            timeout=self.settings.http_timeout_seconds,
            headers=headers,
            follow_redirects=True,
        )
        self._limiter = RateLimiter(self.settings.upstox_rate_seconds)

    @property
    def cache_root(self) -> Path:
        assert self.settings is not None
        return self.settings.cache_dir / "upstox"

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_root / digest[:2] / f"{digest}.json.gz"

    @retry(
        retry=retry_if_exception(_retryable_http_error),
        wait=wait_exponential(multiplier=1, min=1, max=30),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _get_network(self, url: str) -> bytes:
        self._limiter.wait()
        response = self._client.get(url)
        if response.status_code == 429:
            raise httpx.HTTPStatusError("rate limited", request=response.request, response=response)
        response.raise_for_status()
        return response.content

    def get_json(self, url: str, *, refresh: bool = False) -> tuple[dict[str, Any], str]:
        """GET JSON with a complete-response disk cache. The cache key is the URL hash."""

        assert self.settings is not None
        path = self._cache_path(url)
        if self.settings.cache_enabled and path.exists() and not refresh:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return json.load(fh), str(path)
        payload = self._get_network(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.write(payload.decode("utf-8"))
        return json.loads(payload.decode("utf-8")), url

    @staticmethod
    def historical_candle_url(
        instrument_key: str,
        from_date: date,
        to_date: date,
        *,
        unit: str = "minutes",
        interval: int = 1,
    ) -> str:
        key = urllib.parse.quote(instrument_key, safe="")
        return f"{UPSTOX_BASE}/v3/historical-candle/{key}/{unit}/{interval}/{to_date.isoformat()}/{from_date.isoformat()}"

    def minute_candles(
        self,
        instrument_key: str,
        from_date: date,
        to_date: date,
        *,
        refresh: bool = False,
    ) -> tuple[pl.DataFrame, list[str]]:
        """Fetch one-minute candles in API-compatible chunks of at most one month."""

        if from_date > to_date:
            raise ValueError("from_date must be <= to_date")
        frames: list[pl.DataFrame] = []
        sources: list[str] = []
        chunk_start = from_date
        while chunk_start <= to_date:
            chunk_end = min(to_date, _one_month_chunk_end(chunk_start))
            url = self.historical_candle_url(instrument_key, chunk_start, chunk_end)
            payload, source = self.get_json(url, refresh=refresh)
            sources.append(source)
            if payload.get("status") != "success":
                raise RuntimeError(f"Upstox error for {instrument_key} {chunk_start}/{chunk_end}: {payload}")
            candles = payload.get("data", {}).get("candles", [])
            frames.append(candles_to_frame(candles, instrument_key=instrument_key))
            chunk_start = chunk_end + timedelta(days=1)
        if not frames:
            return empty_candle_frame(), sources
        out = pl.concat(frames, how="vertical").unique(subset=["instrument_key", "timestamp"]).sort("timestamp")
        return out, sources

    def download_instrument_master(self, *, refresh: bool = False) -> tuple[pl.DataFrame, str]:
        """Download Upstox's public beginning-of-day NSE instrument master."""

        assert self.settings is not None
        cache = self.cache_root / "instruments" / "NSE.json.gz"
        if cache.exists() and not refresh and self.settings.cache_enabled:
            payload = cache.read_bytes()
            source: str = str(cache)
        else:
            self._limiter.wait()
            response = self._client.get(INSTRUMENT_MASTER_URL)
            response.raise_for_status()
            payload = response.content
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(payload)
            source = INSTRUMENT_MASTER_URL
        records = json.loads(gzip.decompress(payload).decode("utf-8"))
        return pl.DataFrame(records, infer_schema_length=1000), source

    def expired_minute_candles(
        self,
        instrument_key: str,
        from_date: date,
        to_date: date,
    ) -> pl.DataFrame:
        """Tier-2 expired-instrument candles.

        Upstox documents this family of endpoints separately from active historical candles and access
        depends on token/plan entitlements. The exact endpoint has changed across API versions; this
        implementation uses the v2 expired historical-candle path and raises a clear error if access is
        unavailable. Tier-1 project operation never calls this function.
        """

        if not self.settings or not self.settings.upstox_token:
            raise PermissionError("UPSTOX_TOKEN is required for expired-instrument candles")
        key = urllib.parse.quote(instrument_key, safe="")
        url = (
            f"{UPSTOX_BASE}/v2/expired-instruments/historical-candle/{key}/minutes/1/"
            f"{to_date.isoformat()}/{from_date.isoformat()}"
        )
        payload, _ = self.get_json(url)
        if payload.get("status") != "success":
            raise RuntimeError(f"expired-candle request failed: {payload}")
        return candles_to_frame(payload.get("data", {}).get("candles", []), instrument_key=instrument_key)


def empty_candle_frame() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "timestamp": pl.Datetime(time_zone="Asia/Kolkata"),
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "open_interest": pl.Float64,
            "instrument_key": pl.String,
        }
    )


def candles_to_frame(candles: list[list[Any]], *, instrument_key: str) -> pl.DataFrame:
    """Convert Upstox candle arrays to the canonical minute-bar schema.

    Upstox returns newest-first rows as `[timestamp, open, high, low, close, volume, oi]`.
    """

    rows: list[dict[str, Any]] = []
    for candle in candles:
        if len(candle) < 6:
            continue
        ts = datetime.fromisoformat(str(candle[0]))
        rows.append(
            {
                "timestamp": ts,
                "open": float(candle[1]),
                "high": float(candle[2]),
                "low": float(candle[3]),
                "close": float(candle[4]),
                "volume": float(candle[5]),
                "open_interest": float(candle[6]) if len(candle) > 6 and candle[6] is not None else 0.0,
                "instrument_key": instrument_key,
            }
        )
    if not rows:
        return empty_candle_frame()
    return pl.DataFrame(rows).sort("timestamp")


def write_minute_partitions(
    df: pl.DataFrame,
    *,
    root: Path,
    dataset: str,
    symbol: str,
    settings: Settings,
    source_url: str,
) -> list[Path]:
    """Write minute candles under year/month hive partitions, replacing each rebuilt month."""

    if df.height == 0:
        return []
    enriched = df.with_columns(
        pl.lit(symbol).alias("symbol"),
        pl.col("timestamp").dt.year().alias("year"),
        pl.col("timestamp").dt.month().alias("month"),
    )
    paths: list[Path] = []
    for key, part in enriched.partition_by(["year", "month"], as_dict=True).items():
        year, month = key
        clean = part.drop("year", "month")
        path = write_parquet_partition(
            clean,
            root / dataset,
            {"symbol": symbol, "year": year, "month": f"{month:02d}"},
        )
        record_manifest(
            settings.data_dir / "MANIFEST.json",
            path=path,
            source_url=source_url,
            row_count=clean.height,
            artifact_type=f"upstox_minute_{dataset}",
        )
        paths.append(path)
    return paths


def ingest_minute_candles(
    *,
    symbol: str,
    instrument_key: str,
    start: date,
    end: date,
    dataset: str,
    settings: Settings | None = None,
    refresh: bool = False,
    client: UpstoxClient | None = None,
) -> int:
    """Fetch and store one-minute candles for one symbol/index; return row count."""

    settings = settings or get_settings()
    client = client or UpstoxClient(settings)
    df, sources = client.minute_candles(instrument_key, start, end, refresh=refresh)
    paths = write_minute_partitions(
        df,
        root=settings.raw_dir / "upstox" / "minute",
        dataset=dataset,
        symbol=symbol,
        settings=settings,
        source_url=sources[0] if sources else "cache",
    )
    return sum(pl.scan_parquet(p).select(pl.len()).collect().item() for p in paths)


def chunk_months(start: date, end: date) -> list[tuple[date, date]]:
    """Inclusive calendar chunks no longer than one month, useful for progress reporting."""

    chunks: list[tuple[date, date]] = []
    cur = start
    while cur <= end:
        nxt = min(end, cur + timedelta(days=30))
        chunks.append((cur, nxt))
        cur = nxt + timedelta(days=1)
    return chunks


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()
