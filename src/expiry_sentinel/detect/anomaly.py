"""Unsupervised robust anomaly detector; labels are never used."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.covariance import MinCovDet

from expiry_sentinel.detect.common import (
    descending_rank_pct,
    matrix_from_z,
    median_impute,
    z_columns,
)
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES, TIER2_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES, TIER2_B_FEATURES


def robust_anomaly_distance(x: np.ndarray) -> np.ndarray:
    """Positive-direction robust Mahalanobis distance with small-sample fallback."""

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        return np.full(x.shape[0] if x.ndim else 0, np.nan)
    x, _medians = median_impute(x)
    x = np.maximum(x, 0.0)
    if x.shape[0] <= x.shape[1] + 2 or np.allclose(x, 0.0):
        return np.sqrt(np.sum(np.square(x), axis=1))
    try:
        mcd = MinCovDet(random_state=20260703).fit(x)
        squared = mcd.mahalanobis(x)
        return np.sqrt(np.maximum(squared, 0.0))
    except Exception:
        center = np.median(x, axis=0)
        scale = np.median(np.abs(x - center), axis=0) * 1.4826
        scale = np.where(scale <= 0, 1.0, scale)
        return np.sqrt(np.sum(np.square((x - center) / scale), axis=1))


def _anomaly_one(df: pl.DataFrame, *, feature_ids: list[str], prefix: str) -> pl.DataFrame:
    cols = z_columns(df, feature_ids)
    x = matrix_from_z(df, cols)
    scores = robust_anomaly_distance(x)
    return df.select("date", "index").with_columns(
        pl.Series(f"{prefix}_score", scores),
        pl.Series(f"{prefix}_rank_pct", descending_rank_pct(scores)),
        pl.Series(f"{prefix}_feature_count", [len(cols)] * df.height),
    )


def anomaly_scores(df: pl.DataFrame, *, tier: int = 1) -> pl.DataFrame:
    a_features = list(TIER1_A_FEATURES)
    b_features = list(TIER1_B_FEATURES)
    if tier >= 2:
        a_features += list(TIER2_A_FEATURES)
        b_features += list(TIER2_B_FEATURES)
    a = _anomaly_one(df, feature_ids=a_features, prefix="anomaly_A")
    b = _anomaly_one(df, feature_ids=b_features, prefix="anomaly_B")
    return a.join(b, on=["date", "index"], how="full").with_columns(
        pl.coalesce(["date", "date_right"]).alias("date"),
        pl.coalesce(["index", "index_right"]).alias("index"),
    ).drop("date_right", "index_right")
