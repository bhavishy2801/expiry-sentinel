"""Minute-bar alignment, bounded missing-data handling and QA."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

IST = ZoneInfo("Asia/Kolkata")
SESSION_START = time(9, 15)
SESSION_END_BAR_OPEN = time(15, 29)
N_SESSION_MINUTES = 375


@dataclass
class BarMatrix:
    times: list[datetime]
    symbols: list[str]
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    present: np.ndarray
    duplicate_count: int

    @property
    def missing_share(self) -> float:
        return float(1.0 - self.present.mean()) if self.present.size else 1.0


def session_minutes(day: date) -> list[datetime]:
    """Regular-session one-minute bar-open times, 09:15 through 15:29 inclusive."""

    start = datetime.combine(day, SESSION_START, tzinfo=IST)
    return [start + timedelta(minutes=i) for i in range(N_SESSION_MINUTES)]


def minute_index(ts: datetime) -> int | None:
    """Return integer minute index for a bar-open timestamp, or None outside the session."""

    ts = ts.replace(tzinfo=IST) if ts.tzinfo is None else ts.astimezone(IST)
    base = datetime.combine(ts.date(), SESSION_START, tzinfo=IST)
    idx = int((ts - base).total_seconds() // 60)
    if ts.second != 0 or ts.microsecond != 0 or idx < 0 or idx >= N_SESSION_MINUTES:
        return None
    return idx


def normalize_timestamps(df: pl.DataFrame) -> pl.DataFrame:
    """Ensure timestamps are timezone-aware Asia/Kolkata datetimes."""

    dtype = df.schema.get("timestamp")
    if dtype is None:
        raise ValueError("bars dataframe requires a timestamp column")
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return df.with_columns(pl.col("timestamp").dt.replace_time_zone("Asia/Kolkata"))
        return df.with_columns(pl.col("timestamp").dt.convert_time_zone("Asia/Kolkata"))
    return df.with_columns(
        pl.col("timestamp").cast(pl.String).str.to_datetime(time_zone="Asia/Kolkata", strict=False)
    )


def matrix_from_bars(
    df: pl.DataFrame,
    day: date,
    symbols: list[str],
    *,
    max_forward_fill: int = 3,
) -> BarMatrix:
    """Align one day of bars into dense minute-by-symbol matrices.

    Missing volume is zero. Missing prices are forward-filled only for return alignment and only for at
    most `max_forward_fill` consecutive bars; the `present` matrix preserves actual observations.
    """

    if not symbols:
        raise ValueError("symbols must not be empty")
    n = len(symbols)
    open_raw = np.full((N_SESSION_MINUTES, n), np.nan, dtype=float)
    high = np.full((N_SESSION_MINUTES, n), np.nan, dtype=float)
    low = np.full((N_SESSION_MINUTES, n), np.nan, dtype=float)
    close_raw = np.full((N_SESSION_MINUTES, n), np.nan, dtype=float)
    volume = np.zeros((N_SESSION_MINUTES, n), dtype=float)
    present = np.zeros((N_SESSION_MINUTES, n), dtype=bool)
    duplicates = 0
    dtype = df.schema.get("timestamp")
    working = df if isinstance(dtype, pl.Datetime) and dtype.time_zone == "Asia/Kolkata" else normalize_timestamps(df)
    day_df = working.filter(
        pl.col("timestamp").dt.date().eq(day),
        pl.col("symbol").cast(pl.String).is_in(symbols),
    )
    if day_df.height:
        minute_of_day = pl.col("timestamp").dt.hour().cast(pl.Int32) * 60 + pl.col("timestamp").dt.minute().cast(pl.Int32)
        day_df = day_df.with_columns(
            (minute_of_day - (9 * 60 + 15)).alias("minute_idx"),
            pl.lit(1, dtype=pl.Int8).alias("_present"),
        ).filter(
            pl.col("minute_idx").ge(0),
            pl.col("minute_idx").lt(N_SESSION_MINUTES),
            pl.col("timestamp").dt.second().eq(0),
            pl.col("timestamp").dt.microsecond().eq(0),
        )
        duplicates = int(day_df.height - day_df.unique(subset=["symbol", "minute_idx"]).height)

        base = pl.DataFrame({"minute_idx": pl.arange(0, N_SESSION_MINUTES, eager=True)})

        pivot = day_df.pivot(
            values=["open", "high", "low", "close", "volume", "_present"],
            index="minute_idx",
            on="symbol",
            aggregate_function="first",
        )
        aligned = base.join(pivot, on="minute_idx", how="left").sort("minute_idx")

        def wide(field: str, *, fill_zero: bool = False) -> np.ndarray:
            arr = np.zeros((N_SESSION_MINUTES, n), dtype=float) if fill_zero else np.full((N_SESSION_MINUTES, n), np.nan, dtype=float)
            for j, symbol in enumerate(symbols):
                column = f"{field}_{symbol}"
                if column in aligned.columns:
                    values = aligned.get_column(column).to_numpy().astype(float)
                    if fill_zero:
                        values = np.where(np.isfinite(values), values, 0.0)
                    arr[:, j] = values
            return arr

        open_raw = wide("open")
        high = wide("high")
        low = wide("low")
        close_raw = wide("close")
        volume = wide("volume", fill_zero=True)
        present = wide("_present", fill_zero=True).astype(bool)

    close = close_raw.copy()
    for j in range(n):
        last = np.nan
        gap = 0
        for i in range(N_SESSION_MINUTES):
            if np.isfinite(close_raw[i, j]):
                last = close_raw[i, j]
                gap = 0
            elif np.isfinite(last) and gap < max_forward_fill:
                close[i, j] = last
                gap += 1
            else:
                gap += 1
    open_arr = open_raw.copy()
    for j in range(n):
        for i in range(N_SESSION_MINUTES):
            if not np.isfinite(open_arr[i, j]) and np.isfinite(close[i, j]):
                open_arr[i, j] = close[i, j]
            if not np.isfinite(high[i, j]) and np.isfinite(close[i, j]):
                high[i, j] = close[i, j]
                low[i, j] = close[i, j]
    return BarMatrix(
        times=session_minutes(day),
        symbols=symbols,
        open=open_arr,
        high=high,
        low=low,
        close=close,
        volume=volume,
        present=present,
        duplicate_count=duplicates,
    )


def close_returns(close: np.ndarray) -> np.ndarray:
    """Close-to-close log returns along the first axis; first return is zero."""

    arr = np.asarray(close, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = arr[1:, ...] / arr[:-1, ...]
        valid = np.isfinite(ratio) & (ratio > 0)
        out[1:, ...][valid] = np.log(ratio[valid])
    out[~np.isfinite(out)] = 0.0
    return out


def qa_bars(matrix: BarMatrix) -> dict[str, float | int | bool]:
    """Small per-day QA summary used in the data-quality report."""

    zero_volume_bars = int(((matrix.volume == 0) & matrix.present).sum())
    return {
        "missing_share": matrix.missing_share,
        "missing_bars": int((~matrix.present).sum()),
        "zero_volume_present_bars": zero_volume_bars,
        "duplicate_count": matrix.duplicate_count,
        "missing_flag": matrix.missing_share > 0.10,
    }
