"""A small SYNTHETIC market with planted footprints, for running the real pipeline without any download.

Prices are random walks for invented tickers. Nothing here is market data and no result from it says
anything about real trading. Because the answer is known, it also serves as an end-to-end test.
"""

from __future__ import annotations

import csv
import shutil
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from expiry_sentinel.clean.bars import N_SESSION_MINUTES, session_minutes
from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.run import evaluate_index
from expiry_sentinel.features.pipeline import compute_feature_table, write_feature_table
from expiry_sentinel.simulate.inject import impact_path, run_injection
from expiry_sentinel.storage import atomic_write_json, write_parquet_partition

FIRST_DAY = date(2022, 10, 3)
N_WEEKS = 44
BANKS = [f"DEMOBANK{i}" for i in range(1, 5)]
OTHERS = [f"DEMOFIRM{i}" for i in range(1, 7)]
SEED = 7
PLANTED_IMPACT_IN_DAILY_SIGMAS = 1.5
INTRADAY_EVERY = 5  # every fifth eligible expiry gets an intraday reversal
CLOSE_EVERY = 9


def _planted_days(expiries: list[date]) -> tuple[list[date], list[date]]:
    eligible = [d for d in expiries if d >= date(2023, 1, 1)]
    intraday = eligible[2::INTRADAY_EVERY]
    return intraday, [d for d in eligible[4::CLOSE_EVERY] if d not in intraday]


def _write_bars(root: Path, dataset: str, symbol: str, days: list[date], close: np.ndarray, volume: np.ndarray) -> None:
    stamps = [t for d in days for t in session_minutes(d)]
    frame = pl.DataFrame(
        {
            "timestamp": stamps,
            "open": close,
            "high": close * 1.0001,
            "low": close * 0.9999,
            "close": close,
            "volume": volume,
            "open_interest": np.zeros(len(close)),
            "symbol": [symbol] * len(close),
        }
    ).with_columns(pl.col("timestamp").dt.year().alias("y"), pl.col("timestamp").dt.month().alias("m"))
    for (year, month), part in frame.group_by("y", "m"):
        write_parquet_partition(
            part.drop("y", "m").sort("timestamp"),
            root / dataset,
            {"symbol": symbol, "year": int(str(year)), "month": f"{int(str(month)):02d}"},
        )


def _write_reference(settings: Settings) -> None:
    folder = settings.cache_dir / "reference" / "pit_universe"
    folder.mkdir(parents=True, exist_ok=True)
    for key, members in (("NIFTYBANK", BANKS), ("NIFTY50", BANKS + OTHERS), ("NIFTYNEXT50", OTHERS)):
        with (folder / f"broad__intervals__{key}.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["symbol_at_entry", "current_symbol", "company", "start", "end"])
            writer.writerows([s, s, "synthetic", "2020-01-01", ""] for s in members)
    (folder / "symbol_map.csv").write_text(
        "symbol,current_or_last_symbol,isin,first_traded,last_traded\n", encoding="utf-8"
    )


def _write_end_of_day(settings: Settings, day: date, expiry: date, spot: float, turnover: dict[str, float]) -> None:
    parts: dict[str, str | int] = {"year": day.year, "month": f"{day.month:02d}", "date": day.isoformat()}
    strikes = np.round(spot / 100) * 100 + np.arange(-10, 11) * 100.0
    options = [("OPTIDX", "BANKNIFTY", expiry, float(k), side) for k in strikes for side in ("CE", "PE")]
    futures = [("FUTIDX", "BANKNIFTY", expiry, 0.0, None)] + [("FUTSTK", s, expiry, 0.0, None) for s in BANKS]
    contracts = options + futures
    pl.DataFrame(
        {
            "trade_date": [day] * len(contracts),
            "instrument_type": [c[0] for c in contracts],
            "symbol": [c[1] for c in contracts],
            "expiry_date": [c[2] for c in contracts],
            "strike": [c[3] for c in contracts],
            "option_type": [c[4] for c in contracts],
            "open_interest": [1000.0] * len(contracts),
            "traded_value": [1e9 if c[0] == "OPTIDX" else 1e8 for c in contracts],
        }
    ).pipe(write_parquet_partition, settings.raw_dir / "bhavcopy" / "fo", parts)
    pl.DataFrame(
        {
            "trade_date": [day] * len(turnover),
            "symbol": list(turnover),
            "series": ["EQ"] * len(turnover),
            "total_traded_value": list(turnover.values()),
        }
    ).pipe(write_parquet_partition, settings.raw_dir / "bhavcopy" / "cm", parts)


def build_demo_project(root: Path, *, repo_root: Path) -> Settings:
    """Write synthetic raw data, membership, labels and the pre-registration copy under `root`."""

    settings = Settings(project_root=root, data_source="SYNTHETIC demo data")
    days = [FIRST_DAY + timedelta(days=7 * w + d) for w in range(N_WEEKS) for d in range(5)]
    expiries = [d for d in days if d.weekday() == 3]
    intraday, close_days = _planted_days(expiries)
    rng = np.random.default_rng(SEED)
    n = len(days) * N_SESSION_MINUTES
    minute = 0.0004
    broad = rng.normal(0, minute, n)
    returns = {s: broad + rng.normal(0, minute, n) for s in BANKS + OTHERS}
    volumes = {s: rng.lognormal(9, 0.3, n) for s in BANKS + OTHERS}

    impact = PLANTED_IMPACT_IN_DAILY_SIGMAS * minute * np.sqrt(N_SESSION_MINUTES)
    for i, day in enumerate(days):
        path = np.zeros(N_SESSION_MINUTES)
        if day in intraday:
            path += impact_path(0, 140, impact, 60.0, N_SESSION_MINUTES)
            path += impact_path(141, N_SESSION_MINUTES - 1, -impact, 60.0, N_SESSION_MINUTES)
        elif day in close_days:
            path += impact_path(N_SESSION_MINUTES - 60, N_SESSION_MINUTES - 1, impact, 60.0, N_SESSION_MINUTES)
        if path.any():
            window = slice(i * N_SESSION_MINUTES, (i + 1) * N_SESSION_MINUTES)
            for symbol in BANKS:
                returns[symbol][window] += np.diff(path, prepend=0.0)
                volumes[symbol][window] *= 1.0 + 0.5 * (np.abs(np.diff(path, prepend=0.0)) > 0)

    bars = settings.raw_dir / "upstox" / "minute"
    prices = {s: 500.0 * np.exp(np.cumsum(r)) for s, r in returns.items()}
    for symbol, price in prices.items():
        _write_bars(bars, "cash", symbol, days, price, volumes[symbol])
    zero = np.zeros(n)
    bank = 40_000 * np.exp(np.cumsum(np.mean([returns[s] for s in BANKS], axis=0)))
    whole = 18_000 * np.exp(np.cumsum(np.mean([returns[s] for s in BANKS + OTHERS], axis=0)))
    _write_bars(bars, "index", "BANKNIFTY", days, bank, zero)
    _write_bars(bars, "index", "NIFTY", days, whole, zero)
    _write_bars(bars, "index", "INDIAVIX", days, 15 + np.cumsum(rng.normal(0, 0.002, n)), zero)
    for i, day in enumerate(days):
        window = slice(i * N_SESSION_MINUTES, (i + 1) * N_SESSION_MINUTES)
        expiry = next(d for d in [*expiries, days[-1] + timedelta(days=7)] if d >= day)
        turnover = {s: float((prices[s][window] * volumes[s][window]).sum()) for s in BANKS + OTHERS}
        _write_end_of_day(settings, day, expiry, float(bank[window][-1]), turnover)

    _write_reference(settings)
    settings.labels_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.labels_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["date", "index", "strategy", "source_table"])
        writer.writerows([d, "BANKNIFTY", "intraday", "synthetic"] for d in intraday)
        writer.writerows([d, "BANKNIFTY", "marking_close", "synthetic"] for d in close_days)
    settings.preregistration_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(repo_root / "docs" / "PREREGISTRATION.md", settings.preregistration_path)
    return settings


def run_demo(root: Path, *, repo_root: Path, workers: int = 1) -> dict[str, object]:
    """Build the synthetic project, run features, evaluation and injection, and summarize recovery."""

    settings = build_demo_project(root.resolve(), repo_root=repo_root)
    end = FIRST_DAY + timedelta(days=7 * N_WEEKS)
    table = compute_feature_table("BANKNIFTY", FIRST_DAY, end, settings=settings, workers=workers)
    write_feature_table(table, "BANKNIFTY", settings=settings)
    evaluation = evaluate_index(
        "BANKNIFTY", settings=settings, n_permutations=1_000, n_bootstrap=1_000, n_refits=100
    )
    injection = run_injection("BANKNIFTY", settings=settings, workers=workers)
    detectors = evaluation["registered"]["detectors"]  # type: ignore[index]
    summary: dict[str, object] = {
        "data_source": settings.data_source,
        "population": evaluation["population"],
        "planted_day_recovery": {
            name: {k: detectors[name][k] for k in ("n_labels", "mean_rank_pct", "permutation_p")}
            for name in ("scorecard_intraday", "anomaly_intraday", "pu_A_05", "baseline_abs_return_intraday")
        },
        "injection_rows": len(injection["rows"]),  # type: ignore[arg-type]
    }
    atomic_write_json(settings.results_dir / "demo_summary.json", summary)
    return summary
