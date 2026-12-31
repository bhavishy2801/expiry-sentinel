"""End-to-end feature-table construction from local public data.

Raw per-day features depend only on that day, the trailing 20 trading days and the declared next-day
window. They can therefore be computed in independent date chunks (`workers`), after which A3 and the
trailing z-scores are added in one chronological pass.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date, time, timedelta
from itertools import pairwise
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl

from expiry_sentinel.clean.bars import (
    N_SESSION_MINUTES,
    SESSION_END_BAR_OPEN,
    SESSION_START,
    BarMatrix,
    close_returns,
    matrix_from_bars,
    qa_bars,
)
from expiry_sentinel.config import Settings, get_settings, index_config
from expiry_sentinel.features.blocks import (
    add_baseline_zscores,
    constrained_weight_estimate,
    estimate_beta,
    portfolio_returns,
)
from expiry_sentinel.features.controls import add_control_columns
from expiry_sentinel.features.strategy_a import (
    TIER1_A_FEATURES,
    compute_strategy_a_raw,
    finalize_a3,
)
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES, compute_strategy_b_raw
from expiry_sentinel.features.types import DayFeatureInputs
from expiry_sentinel.ingest.bhavcopy import expiry_type_by_chain, extract_index_expiry_days
from expiry_sentinel.ingest.index_meta import members_on, rebalance_dates, union_members
from expiry_sentinel.ingest.local import load_bhavcopy, load_minute_bars
from expiry_sentinel.storage import record_manifest, write_parquet_partition

ALL_TIER1_FEATURES = TIER1_A_FEATURES + TIER1_B_FEATURES
# Covers 20 trading days plus holidays before the first requested day.
LOOKBACK_CALENDAR_DAYS = 50
MINUTE_0930 = 15
MIN_REGULAR_SESSION_BARS = N_SESSION_MINUTES // 2
# Strategy-A quantities that move with the changepoint and so are recomputed for each search window.
CHANGEPOINT_DEPENDENT = ("A1", "A2", "A4", "A5", "pre_turnover_by_symbol")
ChangepointWindows = Mapping[str, tuple[time, time]]


class BarCache:
    """Small caching adapter around canonical minute-bar dataframes."""

    def __init__(self, cash_bars: pl.DataFrame, index_bars: pl.DataFrame) -> None:
        self._cash_parts, self._cash_empty = self._partition_bars(cash_bars)
        self._index_parts, self._index_empty = self._partition_bars(index_bars)
        self._matrix_cache: dict[tuple[str, date, tuple[str, ...]], BarMatrix] = {}

    @staticmethod
    def _partition_bars(df: pl.DataFrame) -> tuple[dict[date, pl.DataFrame], pl.DataFrame]:
        if df.height == 0:
            return {}, df
        enriched = df.with_columns(pl.col("timestamp").dt.date().alias("_matrix_date"))
        parts: dict[date, pl.DataFrame] = {}
        for key, part in enriched.partition_by("_matrix_date", as_dict=True, maintain_order=False).items():
            day = key[0] if isinstance(key, tuple) else key
            if isinstance(day, date):
                parts[day] = part.drop("_matrix_date")
        return parts, df.head(0)

    def matrix(self, dataset: str, day: date, symbols: Iterable[str]) -> BarMatrix:
        ordered = tuple(sorted(dict.fromkeys(symbols)))
        key = (dataset, day, ordered)
        if key not in self._matrix_cache:
            parts = self._cash_parts if dataset == "cash" else self._index_parts
            empty = self._cash_empty if dataset == "cash" else self._index_empty
            df = parts.get(day, empty)
            self._matrix_cache[key] = matrix_from_bars(df, day, list(ordered))
        # Feature construction is strictly chronological and needs only a trailing estimation window
        # plus the declared next trading day. Evicting older aligned matrices bounds memory use without
        # changing any value; entries are deterministic functions of the immutable input data.
        cutoff = day - timedelta(days=50)
        for old_key in list(self._matrix_cache):
            if old_key[1] < cutoff:
                del self._matrix_cache[old_key]
        return self._matrix_cache[key]

    def index_matrix(self, day: date, index_symbol: str) -> BarMatrix:
        return self.matrix("index", day, [index_symbol])


def _sum_5min(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """Aggregate one-minute log returns into non-overlapping five-minute log returns."""

    out: list[np.ndarray] = []
    for array in arrays:
        arr = np.asarray(array, dtype=float)
        core = arr[1:]  # first close-to-close return is zero by construction
        usable = (core.shape[0] // 5) * 5
        if usable == 0:
            out.append(core[:0])
            continue
        if arr.ndim == 1:
            out.append(core[:usable].reshape(-1, 5).sum(axis=1))
        else:
            out.append(core[:usable, :].reshape(-1, 5, arr.shape[1]).sum(axis=1))
    return tuple(out)


def estimate_weights_for_day(
    cache: BarCache,
    trading_days: list[date],
    day: date,
    symbols: list[str],
    index_symbol: str,
    *,
    lookback_days: int = 20,
) -> tuple[np.ndarray, bool, float]:
    """Estimate point-in-time weights from trailing five-minute returns."""

    try:
        pos = trading_days.index(day)
    except ValueError:
        return np.full(len(symbols), 1.0 / len(symbols)), True, 0.0
    trailing = trading_days[max(0, pos - lookback_days) : pos]
    if len(trailing) < 8 or not symbols:
        return np.full(max(1, len(symbols)), 1.0 / max(1, len(symbols))), True, 0.0
    x_chunks: list[np.ndarray] = []
    y_chunks: list[np.ndarray] = []
    finite_counts = np.zeros(len(symbols), dtype=float)
    total_rows = 0
    for hist in trailing:
        cm = cache.matrix("cash", hist, symbols)
        im = cache.index_matrix(hist, index_symbol)
        finite_counts += np.isfinite(cm.close).sum(axis=0)
        total_rows += cm.close.shape[0]
        x = close_returns(cm.close)
        y = close_returns(im.close[:, 0])
        # The frozen protocol estimates weights from trailing five-minute returns.
        x5, y5 = _sum_5min(x, y)
        x_chunks.append(x5)
        y_chunks.append(y5)
    if not x_chunks:
        return np.full(len(symbols), 1.0 / len(symbols)), True, 0.0
    x_all = np.concatenate(x_chunks, axis=0)
    y_all = np.concatenate(y_chunks, axis=0)
    availability = finite_counts / max(total_rows, 1)
    keep = availability >= 0.20
    if not np.any(keep):
        return np.full(len(symbols), 1.0 / len(symbols)), True, 0.0
    estimate = constrained_weight_estimate(x_all[:, keep], y_all)
    weights = np.zeros(len(symbols), dtype=float)
    weights[keep] = estimate.weights
    total = float(weights.sum())
    weights = weights / total if total > 0 else np.full(len(symbols), 1.0 / len(symbols))
    fallback = estimate.fallback or int(keep.sum()) < max(2, int(np.ceil(0.7 * len(symbols))))
    return weights, bool(fallback), estimate.r2


def estimate_beta_for_day(
    cache: BarCache,
    trading_days: list[date],
    day: date,
    target_index_symbol: str,
    market_symbols: list[str],
    market_weights: np.ndarray,
    *,
    lookback_days: int = 20,
) -> tuple[float, bool]:
    try:
        pos = trading_days.index(day)
    except ValueError:
        return 1.0, True
    trailing = trading_days[max(0, pos - lookback_days) : pos]
    if len(trailing) < 8:
        return 1.0, True
    idx_chunks: list[np.ndarray] = []
    mkt_chunks: list[np.ndarray] = []
    for hist in trailing:
        im = cache.index_matrix(hist, target_index_symbol)
        mm = cache.matrix("cash", hist, market_symbols)
        idx = close_returns(im.close[:, 0])
        mkt = portfolio_returns(mm.close, market_weights)
        idx5, mkt5 = _sum_5min(idx, mkt)
        idx_chunks.append(idx5)
        mkt_chunks.append(mkt5)
    if len(idx_chunks) < 8:
        return 1.0, True
    return estimate_beta(np.concatenate(idx_chunks), np.concatenate(mkt_chunks)), False


def _sum_column(df: pl.DataFrame, column: str) -> float:
    if df.height == 0 or column not in df.columns:
        return 0.0
    value = df.select(pl.col(column).sum()).item()
    return float(value) if value is not None and math.isfinite(float(value)) else 0.0


def fo_aggregates(
    fo_day: pl.DataFrame,
    cash_day: pl.DataFrame,
    *,
    index_symbol: str,
    constituent_symbols: list[str],
    day: date,
) -> tuple[float, float, float, float]:
    """Return option-notional, cash, index-futures and stock-futures turnover."""

    required_fo = {"symbol", "instrument_type", "expiry_date", "traded_value"}
    if (fo_day.height == 0 or not required_fo.issubset(fo_day.columns)) and (
        cash_day.height == 0 or "total_traded_value" not in cash_day.columns
    ):
        return 0.0, 0.0, 0.0, 0.0
    if fo_day.height == 0 or not required_fo.issubset(fo_day.columns):
        cash = cash_day.filter(pl.col("symbol").str.to_uppercase().is_in([s.upper() for s in constituent_symbols]))
        return 0.0, _sum_column(cash, "total_traded_value"), 0.0, 0.0
    symbol_upper = [s.upper() for s in constituent_symbols]
    opt = fo_day.filter(
        pl.col("symbol").str.to_uppercase().eq(index_symbol.upper()),
        pl.col("instrument_type").is_in(["OPTIDX", "IDO"]),
    )
    idx_fut = fo_day.filter(
        pl.col("symbol").str.to_uppercase().eq(index_symbol.upper()),
        pl.col("instrument_type").is_in(["FUTIDX", "IDF"]),
    )
    stock_fut = fo_day.filter(
        pl.col("symbol").str.to_uppercase().is_in(symbol_upper),
        pl.col("instrument_type").is_in(["FUTSTK", "STF"]),
    )
    cash = cash_day.filter(pl.col("symbol").str.to_uppercase().is_in(symbol_upper))
    return (
        _sum_column(opt, "traded_value"),
        _sum_column(cash, "total_traded_value"),
        _sum_column(idx_fut, "traded_value"),
        _sum_column(stock_fut, "traded_value"),
    )


def previous_option_oi(
    fo_prev: pl.DataFrame,
    *,
    index_symbol: str,
    expiry_day: date,
) -> dict[float, float]:
    required = {"symbol", "instrument_type", "expiry_date", "strike", "open_interest"}
    if fo_prev.height == 0 or not required.issubset(fo_prev.columns):
        return {}
    rows = fo_prev.filter(
        pl.col("symbol").str.to_uppercase().eq(index_symbol.upper()),
        pl.col("instrument_type").is_in(["OPTIDX", "IDO"]),
        pl.col("expiry_date").eq(expiry_day),
        pl.col("strike").is_not_null(),
        pl.col("open_interest").is_not_null(),
    ).group_by("strike").agg(pl.col("open_interest").sum())
    return {float(row["strike"]): float(row["open_interest"]) for row in rows.iter_rows(named=True)}


def next_market_return(
    current_market_close: np.ndarray,
    next_market_close: np.ndarray,
    weights: np.ndarray,
    minute_0930_index: int = 15,
) -> float | None:
    """Weighted constituent log return from today's close to next-day 09:30."""

    if next_market_close.shape[0] <= minute_0930_index:
        return None
    current = current_market_close[-1, :]
    nxt = next_market_close[minute_0930_index, :]
    valid = np.isfinite(current) & np.isfinite(nxt) & (current > 0) & (nxt > 0)
    if not np.any(valid):
        return None
    w = np.asarray(weights, dtype=float) * valid.astype(float)
    denom = float(w.sum())
    if denom <= 0:
        return None
    return float((w[valid] * np.log(nxt[valid] / current[valid])).sum() / denom)


def weighted_day_return(first: np.ndarray, last: np.ndarray, weights: np.ndarray) -> float | None:
    """Weighted open-bar-to-close-bar log return over constituents priced at both ends.

    Unpriced constituents are removed before the sum. Zero-weighting them is not enough: `0 * nan` is
    `nan`, so a single missing member used to erase the whole day's market return.
    """

    valid = np.isfinite(first) & np.isfinite(last) & (first > 0) & (last > 0)
    w = np.asarray(weights, dtype=float)[valid]
    total = float(w.sum())
    if total <= 0:
        return None
    return float((w * np.log(last[valid] / first[valid])).sum() / total)


def regular_trading_days(index_bars: pl.DataFrame) -> list[date]:
    """Dates with a normal session.

    Diwali "muhurat" evenings and the two short disaster-recovery Saturdays have few or no bars between
    09:15 and 15:29. Treating them as trading days made them the "previous day" or "next day" of real
    sessions and silently removed those sessions' gap and next-morning features.
    """

    if index_bars.height == 0:
        return []
    stamp = pl.col("timestamp")
    counts = (
        index_bars.filter(stamp.dt.time().is_between(SESSION_START, SESSION_END_BAR_OPEN))
        .group_by(stamp.dt.date().alias("date"))
        .len()
        .filter(pl.col("len") >= MIN_REGULAR_SESSION_BARS)
        .sort("date")
    )
    return counts.get_column("date").to_list()


def build_day_inputs(
    cache: BarCache,
    trading_days: list[date],
    day: date,
    *,
    target_index: str,
    target_index_symbol: str,
    target_symbols: list[str],
    market_index_symbol: str,
    market_symbols: list[str],
    market_weight_symbols: list[str],
    day_type: str,
    fo: pl.DataFrame,
    cash_eod: pl.DataFrame,
) -> DayFeatureInputs | None:
    """Construct aligned inputs for one day; return None if target-index bars are absent."""

    target_matrix = cache.index_matrix(day, target_index_symbol)
    if not np.isfinite(target_matrix.close[:, 0]).any():
        return None
    constituent_matrix = cache.matrix("cash", day, target_symbols)
    market_matrix = cache.matrix("cash", day, market_symbols)

    target_weights, target_weight_fallback, _target_r2 = estimate_weights_for_day(
        cache, trading_days, day, target_symbols, target_index_symbol
    )
    market_weights_full, _market_weight_fallback, _market_r2 = estimate_weights_for_day(
        cache, trading_days, day, market_weight_symbols, market_index_symbol
    )
    weight_by_symbol = {symbol: float(weight) for symbol, weight in zip(market_weight_symbols, market_weights_full, strict=False)}
    market_weights = np.array([weight_by_symbol.get(symbol, 0.0) for symbol in market_symbols], dtype=float)
    market_weight_total = float(market_weights.sum())
    market_weights = (
        market_weights / market_weight_total
        if market_weight_total > 0
        else np.full(len(market_symbols), 1.0 / max(1, len(market_symbols)))
    )
    beta, beta_fallback = estimate_beta_for_day(
        cache,
        trading_days,
        day,
        target_index_symbol,
        market_symbols,
        market_weights,
    )

    pos = trading_days.index(day) if day in trading_days else -1
    prev_close = None
    next_index_level = None
    next_mkt_ret = None
    if pos > 0:
        prev_day = trading_days[pos - 1]
        value = float(cache.index_matrix(prev_day, target_index_symbol).close[-1, 0])
        prev_close = value if math.isfinite(value) else None
    if 0 <= pos < len(trading_days) - 1:
        next_day = trading_days[pos + 1]
        value = float(cache.index_matrix(next_day, target_index_symbol).close[MINUTE_0930, 0])
        next_index_level = value if math.isfinite(value) else None
        next_mkt_ret = next_market_return(
            market_matrix.close,
            cache.matrix("cash", next_day, market_symbols).close,
            market_weights,
            minute_0930_index=MINUTE_0930,
        )

    fo_day = fo.filter(pl.col("trade_date") == day) if fo.height else fo
    cash_day = cash_eod.filter(pl.col("trade_date") == day) if cash_eod.height else cash_eod
    option_notional, cash_turnover, index_fut_turnover, stock_fut_turnover = fo_aggregates(
        fo_day,
        cash_day,
        index_symbol=target_index,
        constituent_symbols=target_symbols,
        day=day,
    )
    prev_oi: dict[float, float] = {}
    if pos > 0 and fo.height:
        prev_day = trading_days[pos - 1]
        prev_oi = previous_option_oi(
            fo.filter(pl.col("trade_date") == prev_day),
            index_symbol=target_index,
            expiry_day=day,
        )

    first_open = float(target_matrix.open[0, 0])
    return DayFeatureInputs(
        day=day,
        index=target_index,
        times=target_matrix.times,
        index_open=first_open,
        index_close=target_matrix.close[:, 0],
        constituent_close=constituent_matrix.close,
        constituent_volume=constituent_matrix.volume,
        constituent_symbols=list(constituent_matrix.symbols),
        constituent_weights=target_weights,
        market_close=market_matrix.close,
        market_weights=market_weights,
        beta=beta,
        prev_index_close=prev_close,
        next_index_level_0930=next_index_level,
        next_market_return_0930=next_mkt_ret,
        settlement_value=float(target_matrix.close[-1, 0]),
        prev_option_oi_by_strike=prev_oi,
        option_notional_turnover=option_notional,
        cash_turnover=cash_turnover,
        index_futures_turnover=index_fut_turnover,
        stock_futures_turnover=stock_fut_turnover,
        day_type=day_type,
        missing_share=constituent_matrix.missing_share,
        weight_fallback=target_weight_fallback,
        beta_fallback=beta_fallback,
    )


def _merge_rows(a: dict[str, object], b: dict[str, object]) -> dict[str, object]:
    out = dict(a)
    for key, value in b.items():
        if key in out and out[key] != value and key not in {"date", "index", "day_type"}:
            out[f"close_{key}"] = value
        elif key not in out:
            out[key] = value
    return out


def finalize_a3_column(rows: list[dict[str, object]], *, baseline_window: int = 20) -> None:
    """Fill A3 row-wise using trailing same-day-type per-symbol turnover baselines."""

    groups: dict[object, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        groups[row.get("day_type")].append(row)
    for group_rows in groups.values():
        group_rows.sort(key=lambda r: cast(date, r["date"]))
        history: list[dict[str, object]] = []
        for row in group_rows:
            baseline_rows = [h for h in history if isinstance(h.get("pre_turnover_by_symbol"), (list, tuple))]
            baseline = [cast(Iterable[float], h.get("pre_turnover_by_symbol")) for h in baseline_rows]
            baseline_symbols = [
                cast(Iterable[str], h.get("constituent_symbols"))
                for h in baseline_rows
                if isinstance(h.get("constituent_symbols"), (list, tuple))
            ]
            current_turnover = row.get("pre_turnover_by_symbol")
            current_weights = row.get("constituent_weights")
            current_symbols = row.get("constituent_symbols")
            row["A3"] = finalize_a3(
                cast(Iterable[float], current_turnover if isinstance(current_turnover, (list, tuple)) else []),
                baseline,
                cast(Iterable[float], current_weights if isinstance(current_weights, (list, tuple)) else []),
                current_symbols=cast(Iterable[str], current_symbols) if isinstance(current_symbols, (list, tuple)) else None,
                baseline_symbols=baseline_symbols if len(baseline_symbols) == len(baseline) else None,
            )
            history.append(row)
            if len(history) > baseline_window:
                del history[: len(history) - baseline_window]


@dataclass(frozen=True)
class DayContext:
    """One day's model inputs with the row-level facts that are not feature inputs."""

    inputs: DayFeatureInputs
    expiry_type: str
    target_matrix: BarMatrix
    vix_close: float | None
    prev_vix_close: float | None
    qa: dict[str, float | int | bool]


def iter_day_contexts(
    index: str,
    start: date,
    end: date,
    *,
    settings: Settings,
    as_of: date | None = None,
    include_nonexpiry: bool = True,
    only_days: set[date] | None = None,
) -> Iterator[DayContext]:
    """Yield point-in-time inputs for each regular trading day in `[start, end]`.

    This is the only place raw data become model inputs, so feature construction and synthetic injection
    cannot drift apart. `as_of` hides everything after that date.
    """

    cfg = index_config(index)
    load_start = start - timedelta(days=LOOKBACK_CALENDAR_DAYS)
    load_end = end + timedelta(days=10)
    if as_of is not None:
        load_end = min(load_end, as_of)
    target_union = union_members(cfg.membership_key, load_start, end, settings=settings)
    market_union = union_members(cfg.market_membership_key, load_start, end, settings=settings)
    minute_root = settings.raw_dir / "upstox" / "minute"
    index_bars = load_minute_bars(
        minute_root,
        dataset="index",
        symbols={cfg.index, cfg.market_index, "INDIAVIX"},
        start=load_start,
        end=load_end,
    )
    if index_bars.height == 0:
        return
    all_days = regular_trading_days(index_bars.filter(pl.col("symbol") == cfg.index))
    days = [d for d in all_days if start <= d <= end and (only_days is None or d in only_days)]
    if not days:
        return
    cash_bars = load_minute_bars(
        minute_root,
        dataset="cash",
        symbols={m.symbol for m in target_union + market_union if m.symbol},
        start=load_start,
        end=load_end,
    )
    bhav_symbols = {m.symbol.upper() for m in target_union} | {cfg.bhavcopy_symbol.upper()}
    bhav_root = settings.raw_dir / "bhavcopy"
    fo = load_bhavcopy(bhav_root, "fo", load_start, load_end, symbols=bhav_symbols)
    cash_eod = load_bhavcopy(bhav_root, "cm", load_start, load_end, symbols=bhav_symbols)
    expiry_days = (
        set(extract_index_expiry_days(fo, cfg.bhavcopy_symbol).get_column("trade_date").to_list())
        if fo.height
        else set()
    )
    cache = BarCache(cash_bars, index_bars)

    def vix_on(day: date) -> float | None:
        value = float(cache.index_matrix(day, "INDIAVIX").close[-1, 0])
        return value if math.isfinite(value) else None

    for day in days:
        is_expiry = day in expiry_days
        if not is_expiry and not include_nonexpiry:
            continue
        target_symbols = sorted({m.symbol for m in members_on(cfg.membership_key, day, settings=settings)})
        market_members = sorted({m.symbol for m in members_on(cfg.market_membership_key, day, settings=settings)})
        excluded = set(target_symbols) if cfg.index == "BANKNIFTY" else set()
        market_symbols = [s for s in market_members if s not in excluded]
        if not target_symbols or not market_symbols:
            raise ValueError(f"no point-in-time members for {cfg.index} on {day}")
        inputs = build_day_inputs(
            cache,
            all_days,
            day,
            target_index=cfg.index,
            target_index_symbol=cfg.index,
            target_symbols=target_symbols,
            market_index_symbol=cfg.market_index,
            market_symbols=market_symbols,
            market_weight_symbols=market_members,
            day_type="expiry" if is_expiry else "nonexpiry",
            fo=fo,
            cash_eod=cash_eod,
        )
        if inputs is None:
            continue
        pos = all_days.index(day)
        yield DayContext(
            inputs=inputs,
            expiry_type=(
                expiry_type_by_chain(fo.filter(pl.col("trade_date") == day), cfg.bhavcopy_symbol, day)
                if is_expiry
                else "nonexpiry"
            ),
            target_matrix=cache.index_matrix(day, cfg.index),
            vix_close=vix_on(day),
            prev_vix_close=vix_on(all_days[pos - 1]) if pos > 0 else None,
            qa=qa_bars(cache.matrix("cash", day, target_symbols)),
        )


def raw_feature_row(ctx: DayContext, changepoint_windows: ChangepointWindows | None = None) -> dict[str, object]:
    """Unnormalized features, baseline quantities and controls for one day."""

    inputs = ctx.inputs
    row = _merge_rows(compute_strategy_a_raw(inputs), compute_strategy_b_raw(inputs))
    # Index levels are vendor data that may not be redistributed, and nothing downstream needs them.
    for level in ("level_1430", "settlement_value"):
        row.pop(level)
    for name, (cp_start, cp_end) in (changepoint_windows or {}).items():
        variant = compute_strategy_a_raw(
            inputs, changepoint_search_start=cp_start, changepoint_search_end=cp_end
        )
        row.update({f"{key}__{name}": variant[key] for key in CHANGEPOINT_DEPENDENT})
    high = float(np.nanmax(ctx.target_matrix.high[:, 0]))
    low = float(np.nanmin(ctx.target_matrix.low[:, 0]))
    row["index_intraday_range"] = math.log(high / low)
    row["overnight_gap"] = (
        math.log(inputs.index_open / inputs.prev_index_close)
        if inputs.prev_index_close and inputs.index_open > 0
        else None
    )
    row["market_day_return"] = weighted_day_return(
        inputs.market_close[0, :], inputs.market_close[-1, :], inputs.market_weights
    )
    row["india_vix_level"] = ctx.vix_close
    row["india_vix_change"] = (
        ctx.vix_close - ctx.prev_vix_close
        if ctx.vix_close is not None and ctx.prev_vix_close is not None
        else None
    )
    row["control_expiry_type"] = ctx.expiry_type
    row.update(ctx.qa)
    return row


def _raw_rows(
    index: str,
    start: date,
    end: date,
    settings: Settings,
    as_of: date | None,
    include_nonexpiry: bool,
    changepoint_windows: ChangepointWindows | None,
) -> list[dict[str, object]]:
    return [
        raw_feature_row(ctx, changepoint_windows)
        for ctx in iter_day_contexts(
            index, start, end, settings=settings, as_of=as_of, include_nonexpiry=include_nonexpiry
        )
    ]


def date_chunks(start: date, end: date, n: int) -> list[tuple[date, date]]:
    """Split an inclusive date range into at most `n` contiguous, non-overlapping ranges."""

    total = (end - start).days + 1
    n = max(1, min(n, total))
    edges = [start + timedelta(days=round(i * total / n)) for i in range(n + 1)]
    return [(a, b - timedelta(days=1)) for a, b in pairwise(edges)]


def add_trailing_features(
    rows: list[dict[str, object]],
    *,
    baseline_window: int = 20,
    min_periods: int = 8,
    exclude_dates: set[date] | None = None,
) -> list[dict[str, object]]:
    """Second pass: A3 and robust z-scores, both from strictly earlier same-type days."""

    rows = [dict(row) for row in rows]
    finalize_a3_column(rows, baseline_window=baseline_window)
    return add_baseline_zscores(
        rows,
        ALL_TIER1_FEATURES,
        baseline_window=baseline_window,
        min_periods=min_periods,
        exclude_dates=exclude_dates,
    )


def compute_feature_table(
    index: str,
    start: date,
    end: date,
    *,
    settings: Settings | None = None,
    baseline_window: int = 20,
    min_baseline_periods: int = 8,
    as_of: date | None = None,
    include_nonexpiry: bool = True,
    expiry_only_after: date | None = None,
    changepoint_windows: ChangepointWindows | None = None,
    workers: int = 1,
) -> pl.DataFrame:
    """Compute the merged Strategy A/B feature table for an index.

    `as_of` truncates the input data at that date. Declared next-day B4 is available only when the next
    day is inside the loaded data; it is never inferred beyond `as_of`. After `expiry_only_after`, only
    expiry days are built.
    """

    settings = settings or get_settings()
    split = expiry_only_after or end
    jobs = [
        (index, a, b, settings, as_of, include_nonexpiry, changepoint_windows)
        for a, b in date_chunks(start, min(split, end), workers * 2 if workers > 1 else 1)
    ]
    if split < end:
        jobs += [
            (index, a, b, settings, as_of, False, changepoint_windows)
            for a, b in date_chunks(split + timedelta(days=1), end, workers)
        ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = [future.result() for future in [pool.submit(_raw_rows, *job) for job in jobs]]
    else:
        parts = [_raw_rows(*job) for job in jobs]
    rows = [row for part in parts for row in part]
    if not rows:
        return pl.DataFrame()
    rows = add_trailing_features(rows, baseline_window=baseline_window, min_periods=min_baseline_periods)
    df = pl.DataFrame(rows, infer_schema_length=len(rows))
    rebalance = set(rebalance_dates(index_config(index).membership_key, start, end, settings=settings))
    return add_control_columns(df, rebalance_dates=rebalance, index=index_config(index).index).sort("date")


def write_feature_table(
    df: pl.DataFrame,
    index: str,
    *,
    settings: Settings | None = None,
) -> Path | None:
    settings = settings or get_settings()
    if df.height == 0:
        return None
    path = write_parquet_partition(
        df,
        settings.feature_dir,
        {"index": index.upper()},
        filename="features.parquet",
    )
    record_manifest(
        settings.data_dir / "MANIFEST.json",
        path=path,
        source_url="derived:expiry_sentinel.features.pipeline",
        row_count=df.height,
        artifact_type="feature_table",
    )
    return path
