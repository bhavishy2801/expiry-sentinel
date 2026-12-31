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
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES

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
        )
    )


def _fit_predict(x_train: np.ndarray, y_train: np.ndarray, x_pred: np.ndarray) -> np.ndarray:
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    model.fit(x_train, y_train)
    return model.predict_proba(x_pred)[:, 1]


FEATURES = {"A": TIER1_A_FEATURES, "B": TIER1_B_FEATURES}


def _design(df: pl.DataFrame, label_dates: Iterable[date], strategy: str) -> tuple[np.ndarray, np.ndarray, list[date]]:
    if strategy not in FEATURES:
        raise ValueError("strategy must be A or B")
    x, _ = median_impute(matrix_from_z(df, z_columns(df, FEATURES[strategy])))
    dates = df.get_column("date").to_list()
    labels = set(label_dates)
    return x, np.array([day in labels for day in dates], dtype=int), dates


def pu_scores(
    df: pl.DataFrame,
    label_dates: Iterable[date],
    *,
    strategy: str,
    priors: tuple[float, ...] = PRIORS,
) -> pl.DataFrame:
    """Pre-registered PU logistic regression.

    Labeled rows are scored by models excluding that label; unlabeled rows are scored in-sample. That
    asymmetry is what was registered. `pu_out_of_fold_scores` treats every row alike.

    The prior correction adds nearly the same constant to every logit, so the three assumed priors give
    the same ranking up to fold-level prevalence differences. It is not a sensitivity analysis.
    """

    x, y, dates = _design(df, label_dates, strategy)
    out = np.full((df.height, len(priors)), np.nan, dtype=float)
    if x.shape[1] and y.sum() >= 2 and len(y) - y.sum() >= 2:
        probability = _fit_predict(x, y, x)
        prevalence = np.full(len(y), float(y.mean()))
        for i in np.flatnonzero(y):
            keep = np.arange(len(y)) != i
            probability[i] = _fit_predict(x[keep], y[keep], x[i : i + 1])[0]
            prevalence[i] = float(y[keep].mean())
        for j, prior in enumerate(priors):
            out[:, j] = [
                prior_correct(float(p), float(q), prior) for p, q in zip(probability, prevalence, strict=True)
            ]
    data: dict[str, object] = {"date": dates, "index": df.get_column("index").to_list()}
    for j, prior in enumerate(priors):
        label = f"pu_{strategy}_{int(prior * 100):02d}"
        data[f"{label}_score"] = out[:, j].tolist()
        data[f"{label}_rank_pct"] = descending_rank_pct(out[:, j]).tolist()
    return pl.DataFrame(data)


def out_of_fold_logits(x: np.ndarray, y: np.ndarray, groups: np.ndarray, *, max_iter: int = 50) -> np.ndarray:
    """Prevalence-adjusted logits where no row is scored by a model that saw its group.

    Solves the same objective as scikit-learn's `LogisticRegression(C=1.0)` (unpenalized intercept) by
    Newton's method, for all folds at once, which makes a refit permutation test affordable.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    unique, inverse = np.unique(groups, return_inverse=True)
    design = np.column_stack([np.ones(len(y)), x])
    use = (inverse[None, :] != np.arange(len(unique))[:, None]).astype(float)
    penalty = np.diag([0.0] + [1.0] * x.shape[1])
    positives = use @ y
    totals = use.sum(axis=1)
    valid = (positives >= 1) & (totals - positives >= 1)
    prevalence = np.clip(positives / totals, 1e-9, 1 - 1e-9)
    offset = np.log(prevalence / (1 - prevalence))
    beta = np.zeros((len(unique), design.shape[1]))
    beta[:, 0] = offset
    for _ in range(max_iter):
        p = 1.0 / (1.0 + np.exp(-np.clip(beta @ design.T, -35, 35)))
        gradient = (use * (p - y)) @ design + beta @ penalty
        curvature = np.einsum("fn,ni,nj->fij", use * p * (1 - p), design, design, optimize=True) + penalty
        curvature += 1e-10 * np.eye(design.shape[1])
        step = np.linalg.solve(curvature, gradient[:, :, None])[:, :, 0]
        beta -= step
        if float(np.max(np.abs(step))) < 1e-8:
            break
    logits = np.einsum("ni,ni->n", design, beta[inverse]) - offset[inverse]
    return np.where(valid[inverse], logits, np.nan)


def pu_out_of_fold_scores(
    df: pl.DataFrame,
    label_dates: Iterable[date],
    *,
    strategy: str,
    by_month: bool = False,
) -> np.ndarray:
    """Exploratory: score every day, labeled or not, out of fold.

    `by_month` leaves out the whole calendar month, so neighbouring expiries cannot leak into training.
    """

    x, y, dates = _design(df, label_dates, strategy)
    groups = np.array([d.year * 12 + d.month for d in dates]) if by_month else np.arange(len(dates))
    if y.sum() < 2:
        return np.full(len(y), np.nan)
    return out_of_fold_logits(x, y, groups)


def refit_permutation_p(
    df: pl.DataFrame,
    label_dates: Iterable[date],
    *,
    strategy: str,
    by_month: bool = False,
    n_permutations: int = 1_000,
    seed: int = 20260703,
) -> float:
    """Permutation p-value for out-of-fold PU scores, refitting on every shuffled label set.

    Shuffling label positions over fixed scores is not a valid null here, because the scores themselves
    were trained on the true labels.
    """

    x, y, dates = _design(df, label_dates, strategy)
    groups = np.array([d.year * 12 + d.month for d in dates]) if by_month else np.arange(len(dates))

    def statistic(labels: np.ndarray) -> float:
        ranks = descending_rank_pct(out_of_fold_logits(x, labels, groups))
        chosen = ranks[labels == 1]
        # All labels in one left-out month cannot be scored; counting that as an exceedance is conservative.
        return float(np.nanmean(chosen)) if np.isfinite(chosen).any() else math.inf

    rng = np.random.default_rng(seed)
    observed = statistic(y)
    exceed = sum(statistic(rng.permutation(y)) >= observed for _ in range(n_permutations))
    return (exceed + 1) / (n_permutations + 1)
