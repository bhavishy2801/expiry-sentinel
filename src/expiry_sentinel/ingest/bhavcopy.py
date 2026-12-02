"""NSE end-of-day bhavcopy ingestion and normalization.

NSE changed from legacy csv layouts to the UDiFF layout on 2024-07-08. This module accepts both.
Only public end-of-day files are handled here; nothing in this module identifies any trader.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import httpx
import polars as pl
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.storage import hive_path, record_manifest, write_parquet_partition

LEGACY_CUTOVER = date(2024, 7, 8)
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
)


def _retryable_http_error(exc: BaseException) -> bool:
    """Retry transient network/rate/server failures, not deterministic 400/404 responses."""

    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
        return exc.response.status_code == 429 or exc.response.status_code >= 500
    return False



class BhavcopyNotAvailable(RuntimeError):
    """Raised when no bhavcopy exists for a date (for example a holiday)."""


def bhavcopy_urls(day: date, segment: str) -> list[str]:
    """Return candidate URLs for a cash (`cm`) or derivatives (`fo`) bhavcopy."""

    segment = segment.lower()
    if segment not in {"cm", "fo"}:
        raise ValueError("segment must be 'cm' or 'fo'")
    if day < LEGACY_CUTOVER:
        yyyy = day.strftime("%Y")
        mon = day.strftime("%b").upper()
        ddmonyyyy = f"{day.day:02d}{mon}{yyyy}"
        prefix = "EQUITIES" if segment == "cm" else "DERIVATIVES"
        stem = "cm" if segment == "cm" else "fo"
        return [
            f"https://archives.nseindia.com/content/historical/{prefix}/{yyyy}/{mon}/{stem}{ddmonyyyy}bhav.csv.zip",
            f"https://nsearchives.nseindia.com/content/historical/{prefix}/{yyyy}/{mon}/{stem}{ddmonyyyy}bhav.csv.zip",
        ]
    upper = segment.upper()
    yyyymmdd = day.strftime("%Y%m%d")
    return [
        f"https://nsearchives.nseindia.com/content/{segment}/BhavCopy_NSE_{upper}_0_0_0_{yyyymmdd}_F_0000.csv.zip",
        f"https://archives.nseindia.com/content/{segment}/BhavCopy_NSE_{upper}_0_0_0_{yyyymmdd}_F_0000.csv.zip",
    ]


@dataclass
class BhavcopyClient:
    settings: Settings | None = None

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = get_settings()
        self._client = httpx.Client(
            timeout=self.settings.http_timeout_seconds,
            headers={"User-Agent": USER_AGENT, "Accept": "application/zip,text/csv,*/*"},
            follow_redirects=True,
        )

    @property
    def cache_root(self) -> Path:
        assert self.settings is not None
        return self.settings.cache_dir / "bhavcopy"

    def cache_path(self, day: date, segment: str) -> Path:
        return self.cache_root / segment / f"{day.isoformat()}.zip"

    @retry(
        retry=retry_if_exception(_retryable_http_error),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _get_url(self, url: str) -> bytes:
        response = self._client.get(url)
        response.raise_for_status()
        return response.content

    def fetch_zip(self, day: date, segment: str, *, refresh: bool = False) -> tuple[bytes, str]:
        """Fetch a zip, using the on-disk cache before touching the network."""

        assert self.settings is not None
        path = self.cache_path(day, segment)
        if not refresh and self.settings.cache_enabled and path.exists():
            return path.read_bytes(), str(path)
        errors: list[str] = []
        for url in bhavcopy_urls(day, segment):
            try:
                payload = self._get_url(url)
            except Exception as exc:  # Converted into an availability error below.
                errors.append(f"{url}: {exc}")
                continue
            if not zipfile.is_zipfile(io.BytesIO(payload)):
                errors.append(f"{url}: response was not a zip file")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            return payload, url
        raise BhavcopyNotAvailable(f"no {segment} bhavcopy for {day}: {'; '.join(errors)[:500]}")

    def read_csv(self, day: date, segment: str, *, refresh: bool = False) -> tuple[pl.DataFrame, str]:
        payload, source = self.fetch_zip(day, segment, refresh=refresh)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            csv_names = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_names:
                raise BhavcopyNotAvailable(f"zip for {day} {segment} contains no csv")
            raw = zf.read(csv_names[0])
        return pl.read_csv(io.BytesIO(raw), infer_schema_length=10000, null_values=[""]), source


def _drop_unnamed(df: pl.DataFrame) -> pl.DataFrame:
    drop = [
        c
        for c in df.columns
        if c == "" or c.lower().startswith("unnamed") or c.startswith("_duplicated")
    ]
    return df.drop(drop) if drop else df


def _date_expr(column: str) -> pl.Expr:
    text = pl.col(column).cast(pl.String).str.strip_chars()
    return pl.coalesce(
        [
            text.str.strptime(pl.Date, "%Y-%m-%d", strict=False),
            text.str.strptime(pl.Date, "%d-%b-%Y", strict=False),
            text.str.strptime(pl.Date, "%d-%B-%Y", strict=False),
        ]
    )


def _num(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.Float64, strict=False)


def normalize_cash_bhavcopy(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize legacy and UDiFF cash bhavcopy schemas to one canonical schema."""

    df = _drop_unnamed(df)
    columns = set(df.columns)
    if {"SYMBOL", "SERIES", "TIMESTAMP"}.issubset(columns):
        out = df.select(
            _date_expr("TIMESTAMP").alias("trade_date"),
            pl.col("SYMBOL").cast(pl.String).alias("symbol"),
            pl.col("SERIES").cast(pl.String).alias("series"),
            _num("OPEN").alias("open"),
            _num("HIGH").alias("high"),
            _num("LOW").alias("low"),
            _num("CLOSE").alias("close"),
            _num("LAST").alias("last"),
            _num("PREVCLOSE").alias("prev_close"),
            _num("TOTTRDQTY").alias("total_traded_quantity"),
            _num("TOTTRDVAL").alias("total_traded_value"),
            _num("TOTALTRADES").alias("total_trades"),
            pl.col("ISIN").cast(pl.String).alias("isin"),
            pl.lit("legacy").alias("raw_format"),
        )
    elif {"TradDt", "TckrSymb", "SctySrs"}.issubset(columns):
        out = df.select(
            _date_expr("TradDt").alias("trade_date"),
            pl.col("TckrSymb").cast(pl.String).alias("symbol"),
            pl.col("SctySrs").cast(pl.String).alias("series"),
            _num("OpnPric").alias("open"),
            _num("HghPric").alias("high"),
            _num("LwPric").alias("low"),
            _num("ClsPric").alias("close"),
            _num("LastPric").alias("last"),
            _num("PrvsClsgPric").alias("prev_close"),
            _num("TtlTradgVol").alias("total_traded_quantity"),
            _num("TtlTrfVal").alias("total_traded_value"),
            _num("TtlNbOfTxsExctd").alias("total_trades"),
            pl.col("ISIN").cast(pl.String).alias("isin"),
            pl.lit("udiff").alias("raw_format"),
        )
    else:
        raise ValueError(f"unrecognized cash bhavcopy columns: {df.columns[:12]}")
    return out.filter(pl.col("series") == "EQ")


def normalize_fo_bhavcopy(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize legacy and UDiFF derivatives bhavcopy schemas.

    Canonical traded-value units are rupees. Legacy `VAL_INLAKH` is multiplied by 100,000.
    """

    df = _drop_unnamed(df)
    columns = set(df.columns)
    if {"INSTRUMENT", "SYMBOL", "EXPIRY_DT", "TIMESTAMP"}.issubset(columns):
        out = df.select(
            _date_expr("TIMESTAMP").alias("trade_date"),
            pl.col("INSTRUMENT").cast(pl.String).str.strip_chars().alias("instrument_type"),
            pl.col("SYMBOL").cast(pl.String).str.strip_chars().alias("symbol"),
            _date_expr("EXPIRY_DT").alias("expiry_date"),
            _num("STRIKE_PR").alias("strike"),
            pl.col("OPTION_TYP").cast(pl.String).str.strip_chars().alias("option_type"),
            _num("OPEN").alias("open"),
            _num("HIGH").alias("high"),
            _num("LOW").alias("low"),
            _num("CLOSE").alias("close"),
            pl.lit(None, dtype=pl.Float64).alias("underlying_price"),
            _num("SETTLE_PR").alias("settle_price"),
            _num("OPEN_INT").alias("open_interest"),
            _num("CHG_IN_OI").alias("change_in_oi"),
            _num("CONTRACTS").alias("contracts_traded"),
            (_num("VAL_INLAKH") * 100000.0).alias("traded_value"),
            pl.lit(None, dtype=pl.Float64).alias("lot_size"),
            pl.lit("legacy").alias("raw_format"),
        )
    elif {"TradDt", "FinInstrmTp", "TckrSymb", "XpryDt"}.issubset(columns):
        out = df.select(
            _date_expr("TradDt").alias("trade_date"),
            pl.col("FinInstrmTp").cast(pl.String).str.strip_chars().alias("instrument_type"),
            pl.col("TckrSymb").cast(pl.String).str.strip_chars().alias("symbol"),
            _date_expr("XpryDt").alias("expiry_date"),
            _num("StrkPric").alias("strike"),
            pl.col("OptnTp").cast(pl.String).str.strip_chars().alias("option_type"),
            _num("OpnPric").alias("open"),
            _num("HghPric").alias("high"),
            _num("LwPric").alias("low"),
            _num("ClsPric").alias("close"),
            _num("UndrlygPric").alias("underlying_price"),
            _num("SttlmPric").alias("settle_price"),
            _num("OpnIntrst").alias("open_interest"),
            _num("ChngInOpnIntrst").alias("change_in_oi"),
            _num("TtlTradgVol").alias("contracts_traded"),
            _num("TtlTrfVal").alias("traded_value"),
            _num("NewBrdLotQty").alias("lot_size"),
            pl.lit("udiff").alias("raw_format"),
        )
    else:
        raise ValueError(f"unrecognized F&O bhavcopy columns: {df.columns[:12]}")
    return out.with_columns(
        pl.when(pl.col("option_type").is_in(["XX", "FF", ""]))
        .then(pl.lit(None))
        .otherwise(pl.col("option_type"))
        .alias("option_type")
    )


def is_index_option(instrument_type: str) -> bool:
    return instrument_type in {"OPTIDX", "IDO"}


def is_index_future(instrument_type: str) -> bool:
    return instrument_type in {"FUTIDX", "IDF"}


def is_stock_future(instrument_type: str) -> bool:
    return instrument_type in {"FUTSTK", "STF"}


def is_stock_option(instrument_type: str) -> bool:
    return instrument_type in {"OPTSTK", "STO"}


def extract_index_expiry_days(fo: pl.DataFrame, index_symbol: str) -> pl.DataFrame:
    """Derive expiry days strictly from contract expiry fields in one or more bhavcopy rows."""

    rows = fo.filter(
        pl.col("symbol").str.to_uppercase().eq(index_symbol.upper()),
        pl.col("expiry_date").is_not_null(),
        pl.col("instrument_type").is_in(["OPTIDX", "IDO"]),
    ).select("trade_date", "expiry_date").unique()
    rows = rows.filter(pl.col("trade_date") == pl.col("expiry_date"))
    return rows.sort("trade_date")


def expiry_type_by_chain(fo: pl.DataFrame, index_symbol: str, day: date) -> str:
    """Classify an expiry as monthly when it is the last expiry visible in its calendar month.

    This deliberately uses contract expiry fields rather than weekday rules.
    """

    chain = (
        fo.filter(
            pl.col("symbol").str.to_uppercase().eq(index_symbol.upper()),
            pl.col("instrument_type").is_in(["OPTIDX", "IDO"]),
            pl.col("expiry_date").is_not_null(),
        )
        .select("expiry_date")
        .unique()
        .sort("expiry_date")
    )
    values = chain.get_column("expiry_date").to_list()
    month_values = [d for d in values if isinstance(d, date) and d.year == day.year and d.month == day.month]
    return "monthly" if month_values and day == max(month_values) else "weekly"


def write_bhavcopy_partition(
    df: pl.DataFrame,
    settings: Settings,
    day: date,
    segment: str,
    source_url: str,
) -> Path:
    normalized = normalize_fo_bhavcopy(df) if segment == "fo" else normalize_cash_bhavcopy(df)
    path = write_parquet_partition(
        normalized,
        settings.raw_dir / "bhavcopy" / segment,
        {"year": day.year, "month": f"{day.month:02d}", "date": day.isoformat()},
    )
    record_manifest(
        settings.data_dir / "MANIFEST.json",
        path=path,
        source_url=source_url,
        row_count=normalized.height,
        artifact_type=f"bhavcopy_{segment}",
    )
    return path


def daterange(start: date, end: date) -> Iterable[date]:
    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def ingest_bhavcopies(
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    segments: tuple[str, ...] = ("cm", "fo"),
    refresh: bool = False,
    workers: int = 4,
) -> dict[str, int]:
    """Fetch and normalize all available weekday bhavcopies in a date range."""

    settings = settings or get_settings()
    client = BhavcopyClient(settings)
    counts: dict[str, int] = {}
    failures: dict[str, int] = {}
    for segment in segments:
        ok = 0
        failed = 0

        def one(day: date, segment: str = segment) -> bool:
            target = hive_path(
                settings.raw_dir / "bhavcopy" / segment,
                {"year": day.year, "month": f"{day.month:02d}", "date": day.isoformat()},
            )
            if not refresh and target.exists() and client.cache_path(day, segment).exists():
                return True
            try:
                thread_client = BhavcopyClient(settings)
                raw, source = thread_client.read_csv(day, segment, refresh=refresh)
                write_bhavcopy_partition(raw, settings, day, segment, source)
                return True
            except BhavcopyNotAvailable:
                return False

        days = [day for day in daterange(start, end) if day.weekday() < 5]
        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = {pool.submit(one, day): day for day in days}
            for future in as_completed(futures):
                if future.result():
                    ok += 1
                else:
                    failed += 1
        counts[segment] = ok
        failures[segment] = failed
    return {
        **{f"{k}_days": v for k, v in counts.items()},
        **{f"{k}_missing": v for k, v in failures.items()},
    }
