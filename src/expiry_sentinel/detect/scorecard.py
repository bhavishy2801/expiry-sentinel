"""Transparent pre-registered rule scorecard."""

from __future__ import annotations

import numpy as np
import polars as pl

from expiry_sentinel.detect.common import (
    descending_rank_pct,
    matrix_from_z,
    reason_from_hits,
    z_columns,
)
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES

THRESHOLD_Z = 2.0


def _score_one(
    df: pl.DataFrame,
    *,
    feature_ids: list[str],
    prefix: str,
    strategy_label: str,
    threshold: float,
) -> pl.DataFrame:
    cols = z_columns(df, feature_ids)
    x = matrix_from_z(df, cols)
    scores: list[float] = []
    missing: list[int] = []
    reasons: list[str] = []
    top_features: list[str] = []
    for row in x:
        hits: list[tuple[str, float]] = []
        miss = 0
        for col, value in zip(cols, row, strict=False):
            if not np.isfinite(value):
                miss += 1
            elif value > threshold:
                hits.append((col.removesuffix("_z"), float(value)))
        scores.append(float(len(hits)))
        missing.append(miss + (len(feature_ids) - len(cols)))
        reasons.append(reason_from_hits(hits, strategy=strategy_label))
        top_features.append(",".join(name for name, _ in sorted(hits, key=lambda item: -item[1])))
    result = df.select("date", "index").with_columns(
        pl.Series(f"{prefix}_score", scores),
        pl.Series(f"{prefix}_missing_features", missing),
        pl.Series(f"{prefix}_top_features", top_features),
        pl.Series(f"{prefix}_reason", reasons),
    )
    return result.with_columns(
        pl.Series(f"{prefix}_rank_pct", descending_rank_pct(np.asarray(scores, dtype=float)))
    )


def scorecard_scores(df: pl.DataFrame, *, threshold: float = THRESHOLD_Z) -> pl.DataFrame:
    """Return per-day scorecard outputs for both alleged strategy footprints."""

    a = _score_one(df, feature_ids=TIER1_A_FEATURES, prefix="scorecard_A", strategy_label="intraday reversal", threshold=threshold)
    b = _score_one(df, feature_ids=TIER1_B_FEATURES, prefix="scorecard_B", strategy_label="extended close move", threshold=threshold)
    return a.join(b, on=["date", "index"], how="full").with_columns(
        pl.coalesce(["date", "date_right"]).alias("date"),
        pl.coalesce(["index", "index_right"]).alias("index"),
    ).drop("date_right", "index_right")
