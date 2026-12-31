"""One entry point that rebuilds every result in order."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import date

from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.qa import write_qa_report
from expiry_sentinel.evaluate.run import evaluate_index, run_nifty_may2025_holdout
from expiry_sentinel.evaluate.sensitivity import CHANGEPOINT_WINDOWS, run_sensitivity
from expiry_sentinel.evaluate.summary import write_results
from expiry_sentinel.features.pipeline import compute_feature_table, write_feature_table
from expiry_sentinel.report.build import build_report
from expiry_sentinel.simulate.inject import run_injection

FEATURE_START = date(2022, 8, 1)  # five months of baselines before the primary period
FEATURE_END = date(2025, 5, 31)
REGIME_END = date(2026, 11, 30)


def build_features(index: str, settings: Settings, *, workers: int = 1) -> int:
    """Build and store the study-period feature table; returns the row count."""

    bank = index == "BANKNIFTY"
    df = compute_feature_table(
        index,
        FEATURE_START,
        REGIME_END if bank else FEATURE_END,
        settings=settings,
        expiry_only_after=FEATURE_END if bank else None,
        changepoint_windows=CHANGEPOINT_WINDOWS if bank else None,
        workers=workers,
    )
    if df.height == 0:
        raise RuntimeError(f"no raw data found for {index}; run `sentinel ingest` first")
    write_feature_table(df, index, settings=settings)
    return df.height


def reproduce_all(
    settings: Settings,
    *,
    from_features: bool = False,
    workers: int = 1,
    log: Callable[[str], None] = print,
) -> None:
    """Run every stage. `from_features` starts from the committed feature tables and keeps the stored
    injection and data-quality results, which need licensed minute data."""

    raw: list[tuple[str, Callable[[], object]]] = [
        ("features_banknifty", lambda: build_features("BANKNIFTY", settings, workers=workers)),
        ("features_nifty", lambda: build_features("NIFTY", settings, workers=workers)),
        ("data_quality", lambda: write_qa_report(settings)),
    ]
    core: list[tuple[str, Callable[[], object]]] = [
        ("evaluation", lambda: evaluate_index("BANKNIFTY", settings=settings, freeze_check=True)),
        ("holdout", lambda: run_nifty_may2025_holdout(settings)),
        ("sensitivity", lambda: run_sensitivity("BANKNIFTY", settings=settings)),
    ]
    injection: list[tuple[str, Callable[[], object]]] = [
        ("injection", lambda: run_injection("BANKNIFTY", settings=settings, workers=workers))
    ]
    seconds: dict[str, float] = {}
    for name, step in core if from_features else raw + core + injection:
        log(f"{name} ...")
        began = time.perf_counter()
        step()
        seconds[name] = round(time.perf_counter() - began, 1)
        log(f"{name} finished in {seconds[name]} s")
    write_results(settings, seconds=None if from_features else seconds, workers=workers)
    build_report(settings)
    log("wrote results/results.json and docs/REPORT.md")
