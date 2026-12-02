"""Trivial baseline scores that research detectors must beat."""

from __future__ import annotations

import numpy as np
import polars as pl

from expiry_sentinel.detect.common import descending_rank_pct

RANDOM_SEED = 20260703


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
        "baseline_turnover": df.get_column("total_constituent_turnover").to_numpy().astype(float)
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
