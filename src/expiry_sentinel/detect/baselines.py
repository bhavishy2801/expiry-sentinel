"""Trivial baseline scores that research detectors must beat."""

from __future__ import annotations

import numpy as np
import polars as pl

from expiry_sentinel.detect.common import descending_rank_pct
from expiry_sentinel.features.blocks import robust_z

RANDOM_SEED = 20260703


def trailing_robust_z(values: np.ndarray, *, window: int = 20, min_periods: int = 8) -> np.ndarray:
    """Point-in-time trailing median/MAD z-scores without using the current or future row."""

    out = np.full(values.shape, np.nan, dtype=float)
    history: list[float] = []
    for i, value in enumerate(values):
        z = robust_z(float(value), history, min_periods=min_periods) if np.isfinite(value) else None
        out[i] = z if z is not None else np.nan
        if np.isfinite(value):
            history.append(float(value))
            if len(history) > window:
                del history[:-window]
    return out


def trivial_baseline_scores(df: pl.DataFrame) -> pl.DataFrame:
    """Random, absolute-return, turnover and intraday-range baselines."""

    n = df.height
    rng = np.random.default_rng(RANDOM_SEED)
    random_scores = rng.random(n)
    data: dict[str, object] = {
        "date": df.get_column("date").to_list(),
        "index": df.get_column("index").to_list(),
        "baseline_random_score": random_scores.tolist(),
        "baseline_random_rank_pct": descending_rank_pct(random_scores).tolist(),
    }
    specs = {
        "baseline_abs_return": np.abs(df.get_column("index_day_return").to_numpy()).astype(float)
        if "index_day_return" in df.columns
        else np.full(n, np.nan),
        "baseline_turnover": trailing_robust_z(df.get_column("total_constituent_turnover").to_numpy().astype(float))
        if "total_constituent_turnover" in df.columns
        else np.full(n, np.nan),
        "baseline_range": df.get_column("index_intraday_range").to_numpy().astype(float)
        if "index_intraday_range" in df.columns
        else np.full(n, np.nan),
    }
    for name, values in specs.items():
        data[f"{name}_score"] = values.tolist()
        data[f"{name}_rank_pct"] = descending_rank_pct(values).tolist()
    return pl.DataFrame(data)
