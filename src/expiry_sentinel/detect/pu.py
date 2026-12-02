"""Positive-unlabeled logistic classifier with leave-one-label-out evaluation support."""

from __future__ import annotations

import math
from collections.abc import Iterable
from datetime import date

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from expiry_sentinel.detect.common import (
    descending_rank_pct,
    matrix_from_z,
    median_impute,
    z_columns,
)
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES, TIER2_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES, TIER2_B_FEATURES

PRIORS = (0.02, 0.05, 0.10)


def _logit(p: float) -> float:
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p / (1.0 - p))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def prior_correct(probability: float, train_prevalence: float, assumed_prior: float) -> float:
    """Simple prevalence correction documented in the pre-registration."""

    return float(
        _sigmoid(
            _logit(probability)
            + _logit(assumed_prior)
            - _logit(train_prevalence)
            - _logit(1.0 - assumed_prior)
            + _logit(1.0 - train_prevalence)
        )
    )


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(x_train, y_train)
    return model.predict_proba(x_pred)[:, 1]


def pu_scores(
    df: pl.DataFrame,
    label_dates: Iterable[date],
    *,
    strategy: str,
    tier: int = 1,
    priors: tuple[float, ...] = PRIORS,
) -> pl.DataFrame:
    """Score days with PU logistic regression.

    Labeled rows are scored by models excluding that label. Unlabeled rows are scored by the model
    using all labels. The unlabeled class is explicitly not clean; output is a PU pattern score only.
    """

    if strategy.upper() == "A":
        feature_ids = list(TIER1_A_FEATURES) + (list(TIER2_A_FEATURES) if tier >= 2 else [])
        prefix = "pu_A"
    elif strategy.upper() == "B":
        feature_ids = list(TIER1_B_FEATURES) + (list(TIER2_B_FEATURES) if tier >= 2 else [])
        prefix = "pu_B"
    else:
        raise ValueError("strategy must be A or B")
    cols = z_columns(df, feature_ids)
    x = matrix_from_z(df, cols)
    x, _ = median_impute(x)
    dates = df.get_column("date").to_list()
    labels = set(label_dates)
    y = np.array([1 if day in labels else 0 for day in dates], dtype=int)
    out = np.full((df.height, len(priors)), np.nan, dtype=float)
    if x.shape[1] and y.sum() >= 2 and len(y) - y.sum() >= 2:
        full_train_prev = float(y.mean())
        train_prob_full = _fit_predict(x, y, x)
        for prior_i, prior in enumerate(priors):
            for i, _day in enumerate(dates):
                if y[i] == 1:
                    keep = np.arange(len(y)) != i
                    if y[keep].sum() < 1 or len(y[keep]) - y[keep].sum() < 1:
                        continue
                    prob = _fit_predict(x[keep], y[keep], x[i : i + 1])[0]
                    prevalence = float(y[keep].mean())
                else:
                    prob = float(train_prob_full[i])
                    prevalence = full_train_prev
                out[i, prior_i] = prior_correct(float(prob), prevalence, prior)
    data = {"date": dates, "index": df.get_column("index").to_list()}
    for prior_i, prior in enumerate(priors):
        label = f"{prefix}_{int(prior * 100):02d}"
        data[f"{label}_score"] = out[:, prior_i].tolist()
        data[f"{label}_rank_pct"] = descending_rank_pct(out[:, prior_i]).tolist()
    return pl.DataFrame(data)
