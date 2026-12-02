"""Point-in-time index membership and symbol-to-instrument metadata.

The preferred operational input is the public MIT-licensed reconstruction in
`marketcalls/india-index-pit-universe`, which is itself built from official NSE index-change
announcements and archived official lists. The local API is source-agnostic: a manually curated,
audited interval file can replace the downloaded cache without changing downstream code.
"""

from __future__ import annotations

import csv
import functools
import urllib.request
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

from expiry_sentinel.config import Settings, get_settings

PIT_RAW_BASE = "https://raw.githubusercontent.com/marketcalls/india-index-pit-universe/main"
REFERENCE_FILES = {
    "NIFTYBANK": "broad/intervals/NIFTYBANK.csv",
    "NIFTY50": "broad/intervals/NIFTY50.csv",
    "NIFTYNEXT50": "broad/intervals/NIFTYNEXT50.csv",
    "SYMBOL_MAP": "symbol_map.csv",
}


@dataclass(frozen=True)
class Member:
    symbol: str
    current_symbol: str
    company: str
    isin: str | None
    instrument_key: str | None
    source: str


def _download_text(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "expiry-sentinel/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8")


def _parse_date(value: object) -> date | None:
    if value is None or value == "":
        return None
    return date.fromisoformat(str(value)[:10])


@functools.lru_cache(maxsize=8)
def _read_csv_rows(path: str) -> tuple[dict[str, str], ...]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return tuple(dict(row) for row in csv.DictReader(fh))


def reference_cache_dir(settings: Settings) -> Path:
    return settings.cache_dir / "reference" / "pit_universe"


def ensure_reference_files(settings: Settings | None = None, *, refresh: bool = False) -> dict[str, Path]:
    """Ensure the small membership reference CSVs exist in the ignored local cache."""

    settings = settings or get_settings()
    root = reference_cache_dir(settings)
    root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, rel in REFERENCE_FILES.items():
        path = root / rel.replace("/", "__")
        paths[key] = path
        if path.exists() and not refresh and settings.cache_enabled:
            continue
        url = f"{PIT_RAW_BASE}/{rel}"
        path.write_text(_download_text(url, settings.http_timeout_seconds), encoding="utf-8", newline="\n")
    return paths


def load_intervals(settings: Settings | None, key: str) -> list[dict[str, object]]:
    paths = ensure_reference_files(settings)
    if key not in REFERENCE_FILES or key == "SYMBOL_MAP":
        raise ValueError(f"unsupported membership key {key!r}")
    rows: list[dict[str, object]] = [dict(row) for row in _read_csv_rows(str(paths[key]))]
    for row in rows:
        row["start_date"] = _parse_date(row.get("start"))
        row["end_date"] = _parse_date(row.get("end"))
    return rows


def load_symbol_map(settings: Settings | None) -> list[dict[str, object]]:
    paths = ensure_reference_files(settings)
    rows: list[dict[str, object]] = [dict(row) for row in _read_csv_rows(str(paths["SYMBOL_MAP"]))]
    for row in rows:
        row["first_traded_date"] = _parse_date(row.get("first_traded"))
        row["last_traded_date"] = _parse_date(row.get("last_traded"))
    return rows


def _overlaps(row_start: date | None, row_end: date | None, start: date, end: date) -> bool:
    left_ok = row_end is None or row_end >= start
    right_ok = row_start is None or row_start <= end
    return left_ok and right_ok


def resolve_isin(
    symbol: str,
    current_symbol: str,
    on: date,
    symbol_rows: list[dict[str, object]],
) -> str | None:
    """Resolve a historical ticker to an ISIN using dated ticker/ISIN continuity rows."""

    candidates: list[dict[str, object]] = []
    for row in symbol_rows:
        if row.get("isin") in {None, ""}:
            continue
        row_symbol = str(row.get("symbol") or "")
        if row_symbol not in {symbol, current_symbol}:
            continue
        first = row.get("first_traded_date")
        last = row.get("last_traded_date")
        first_ok = not isinstance(first, date) or first <= on
        last_ok = not isinstance(last, date) or last >= on
        if first_ok and last_ok:
            candidates.append(row)
    if candidates:
        exact = [r for r in candidates if r.get("symbol") == symbol]
        chosen = exact[0] if exact else candidates[0]
        return str(chosen.get("isin"))
    for row in symbol_rows:
        if row.get("isin") not in {None, ""} and row.get("current_or_last_symbol") == current_symbol:
            return str(row.get("isin"))
    return None


def members_on(
    key: str,
    on: date,
    *,
    settings: Settings | None = None,
    instrument_master: pl.DataFrame | None = None,
) -> list[Member]:
    """Return point-in-time members of one index on a date.

    Membership intervals are half-open in practice: `start <= on < end` when an end date exists.
    """

    settings = settings or get_settings()
    intervals = load_intervals(settings, key)
    all_symbol_rows = load_symbol_map(settings)
    needed: set[str] = set()
    for row in intervals:
        start = row.get("start_date")
        end = row.get("end_date")
        if isinstance(start, date) and start > on:
            continue
        if isinstance(end, date) and end <= on:
            continue
        needed.add(str(row.get("symbol_at_entry") or row.get("current_symbol") or ""))
        needed.add(str(row.get("current_symbol") or ""))
    symbol_rows = [
        row
        for row in all_symbol_rows
        if str(row.get("symbol") or "") in needed or str(row.get("current_or_last_symbol") or "") in needed
    ]
    out: list[Member] = []
    for row in intervals:
        start = row.get("start_date")
        end = row.get("end_date")
        if isinstance(start, date) and start > on:
            continue
        if isinstance(end, date) and end <= on:
            continue
        symbol = str(row.get("symbol_at_entry") or row.get("current_symbol") or "")
        current_symbol = str(row.get("current_symbol") or symbol)
        isin = resolve_isin(symbol, current_symbol, on, symbol_rows)
        instrument_key = f"NSE_EQ|{isin}" if isin else None
        if instrument_key is None and instrument_master is not None and instrument_master.height:
            matches = instrument_master.filter(
                pl.col("trading_symbol").cast(pl.String).is_in([symbol, current_symbol]),
                pl.col("segment").eq("NSE_EQ"),
            )
            if matches.height:
                instrument_key = str(matches.row(0, named=True)["instrument_key"])
        out.append(
            Member(
                symbol=symbol,
                current_symbol=current_symbol,
                company=str(row.get("company") or ""),
                isin=isin,
                instrument_key=instrument_key,
                source=f"{PIT_RAW_BASE}/{REFERENCE_FILES[key]}",
            )
        )
    return sorted({m.symbol: m for m in out}.values(), key=lambda m: m.symbol)


def union_members(
    key: str,
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
) -> list[Member]:
    """Return the union of members appearing at any point in a date range."""

    settings = settings or get_settings()
    intervals = load_intervals(settings, key)
    all_symbol_rows = load_symbol_map(settings)
    needed: set[str] = set()
    for row in intervals:
        row_start = row.get("start_date")
        row_end_value = row.get("end_date")
        row_end = row_end_value if isinstance(row_end_value, date) else None
        if isinstance(row_start, date) and _overlaps(row_start, row_end, start, end):
            needed.add(str(row.get("symbol_at_entry") or row.get("current_symbol") or ""))
            needed.add(str(row.get("current_symbol") or ""))
    symbol_rows = [
        row
        for row in all_symbol_rows
        if str(row.get("symbol") or "") in needed or str(row.get("current_or_last_symbol") or "") in needed
    ]
    seen: dict[str, Member] = {}
    for row in intervals:
        row_start = row.get("start_date")
        row_end_value = row.get("end_date")
        row_end = row_end_value if isinstance(row_end_value, date) else None
        if not isinstance(row_start, date) or not _overlaps(row_start, row_end, start, end):
            continue
        symbol = str(row.get("symbol_at_entry") or row.get("current_symbol") or "")
        current_symbol = str(row.get("current_symbol") or symbol)
        probe = max(start, row_start)
        isin = resolve_isin(symbol, current_symbol, probe, symbol_rows)
        if symbol not in seen:
            seen[symbol] = Member(
                symbol=symbol,
                current_symbol=current_symbol,
                company=str(row.get("company") or ""),
                isin=isin,
                instrument_key=f"NSE_EQ|{isin}" if isin else None,
                source=f"{PIT_RAW_BASE}/{REFERENCE_FILES[key]}",
            )
    return sorted(seen.values(), key=lambda m: m.symbol)


def membership_frame(key: str, start: date, end: date, *, settings: Settings | None = None) -> pl.DataFrame:
    """Return membership spells overlapping a range as a dataframe for storage/QA."""

    settings = settings or get_settings()
    rows = []
    for row in load_intervals(settings, key):
        row_start = row.get("start_date")
        row_end_value = row.get("end_date")
        row_end = row_end_value if isinstance(row_end_value, date) else None
        if isinstance(row_start, date) and _overlaps(row_start, row_end, start, end):
            rows.append(
                {
                    "index_key": key,
                    "symbol": row.get("symbol_at_entry") or row.get("current_symbol"),
                    "current_symbol": row.get("current_symbol"),
                    "company": row.get("company"),
                    "start": row_start,
                    "end": row_end,
                    "source": f"{PIT_RAW_BASE}/{REFERENCE_FILES[key]}",
                }
            )
    return pl.DataFrame(rows)


def rebalance_dates(key: str, start: date, end: date, *, settings: Settings | None = None) -> list[date]:
    """Dates on which an overlapping membership spell starts or ends."""

    settings = settings or get_settings()
    dates: set[date] = set()
    for row in load_intervals(settings, key):
        for field in ("start_date", "end_date"):
            value = row.get(field)
            if isinstance(value, date) and start <= value <= end:
                dates.add(value)
    return sorted(dates)


def write_membership_reference(settings: Settings | None = None) -> list[Path]:
    """Materialize membership reference CSVs into gitignored raw storage for reproducibility logs."""

    settings = settings or get_settings()
    paths = ensure_reference_files(settings)
    out: list[Path] = []
    target_root = settings.raw_dir / "reference" / "pit_universe"
    target_root.mkdir(parents=True, exist_ok=True)
    for _key, path in paths.items():
        target = target_root / path.name
        target.write_bytes(path.read_bytes())
        out.append(target)
    return out
