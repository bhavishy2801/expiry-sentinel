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
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES


class AnomalyModel:
    """Positive-direction robust Mahalanobis distance fitted on one unlabeled population.

    Imputation medians and the covariance come only from the fitting rows, so days outside the population
    (placebos, injected days) can be scored without changing the model.
    """

    def __init__(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=float)
        imputed, self.medians = median_impute(x)
        clipped = np.maximum(imputed, 0.0)
        self.model: MinCovDet | None = None
        if x.shape[0] > x.shape[1] + 2 and not np.allclose(clipped, 0.0):
            self.model = MinCovDet(random_state=20260703).fit(clipped)

    def score(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        x = np.maximum(np.where(np.isfinite(x), x, self.medians), 0.0)
        if self.model is None or len(x) == 0:
            return np.sqrt(np.sum(np.square(x), axis=1))
        return np.sqrt(np.maximum(self.model.mahalanobis(x), 0.0))


def robust_anomaly_distance(x: np.ndarray) -> np.ndarray:
    """Fit on `x` and score the same rows, as pre-registered."""

    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        return np.full(x.shape[0] if x.ndim else 0, np.nan)
    return AnomalyModel(x).score(x)


def _anomaly_one(df: pl.DataFrame, *, feature_ids: list[str], prefix: str) -> pl.DataFrame:
    cols = z_columns(df, feature_ids)
    x = matrix_from_z(df, cols)
    scores = robust_anomaly_distance(x)
    return df.select("date", "index").with_columns(
        pl.Series(f"{prefix}_score", scores),
        pl.Series(f"{prefix}_rank_pct", descending_rank_pct(scores)),
        pl.Series(f"{prefix}_feature_count", [len(cols)] * df.height),
    )


def anomaly_scores(df: pl.DataFrame) -> pl.DataFrame:
    a = _anomaly_one(df, feature_ids=TIER1_A_FEATURES, prefix="anomaly_A")
    b = _anomaly_one(df, feature_ids=TIER1_B_FEATURES, prefix="anomaly_B")
    return a.join(b, on=["date", "index"], how="full").with_columns(
        pl.coalesce(["date", "date_right"]).alias("date"),
        pl.coalesce(["index", "index_right"]).alias("index"),
    ).drop("date_right", "index_right")
