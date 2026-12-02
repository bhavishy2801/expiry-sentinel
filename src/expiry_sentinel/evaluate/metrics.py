"""Ranking and positive-unlabeled evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from sklearn.metrics import roc_auc_score

from expiry_sentinel.detect.common import descending_rank_pct

SEED = 20260703


@dataclass(frozen=True)
class RankEvaluation:
    n_population: int
    n_labels: int
    mean_rank_pct: float
    median_rank_pct: float
    recall_at: dict[str, float]
    auroc_unlabeled_negative_lower_bound: float | None
    permutation_p: float | None
    bootstrap_ci95_mean_rank_pct: tuple[float, float] | None
    label_rank_percentiles: list[float]
    label_dates_missing_from_population: list[str]


def finite_scores(scores: Sequence[float]) -> np.ndarray:
    return np.asarray(scores, dtype=float)


def label_metrics(
    dates: Sequence[date],
    scores: Sequence[float],
    label_dates: Iterable[date],
    *,
    ks: Sequence[int] = (10, 20, 30),
    n_permutations: int = 10_000,
    n_bootstrap: int = 10_000,
    seed: int = SEED,
) -> RankEvaluation:
    """Compute pre-registered rank metrics for one detector/score column."""

    dates = list(dates)
    scores_arr = finite_scores(scores)
    valid = np.isfinite(scores_arr)
    dates_valid = [d for d, ok in zip(dates, valid, strict=False) if ok]
    scores_valid = scores_arr[valid]
    n = len(scores_valid)
    labels_requested = set(label_dates)
    labels = sorted(labels_requested.intersection(dates_valid))
    missing = sorted(labels_requested.difference(dates_valid))
    if n == 0 or not labels:
        return RankEvaluation(
            n_population=n,
            n_labels=0,
            mean_rank_pct=math.nan,
            median_rank_pct=math.nan,
            recall_at={str(k): math.nan for k in ks},
            auroc_unlabeled_negative_lower_bound=None,
            permutation_p=None,
            bootstrap_ci95_mean_rank_pct=None,
            label_rank_percentiles=[],
            label_dates_missing_from_population=[d.isoformat() for d in missing],
        )

    order = np.argsort(-scores_valid, kind="mergesort")
    rank_pct = descending_rank_pct(scores_valid)
    pos = {day: i for i, day in enumerate(dates_valid)}
    label_indices = np.array([pos[day] for day in labels], dtype=int)
    label_ranks = rank_pct[label_indices]
    mean_rank = float(np.mean(label_ranks))
    median_rank = float(np.median(label_ranks))

    recall: dict[str, float] = {}
    sorted_days = [dates_valid[i] for i in order]
    label_set = set(labels)
    for k in ks:
        top = set(sorted_days[: min(k, n)])
        recall[str(k)] = float(len(label_set.intersection(top)) / len(label_set))

    y = np.array([1 if day in label_set else 0 for day in dates_valid], dtype=int)
    auroc: float | None = None
    if y.sum() and len(y) - y.sum():
        auroc = float(roc_auc_score(y, scores_valid))

    rng = np.random.default_rng(seed)
    observed_mean = mean_rank
    perm_count = 0
    if n_permutations > 0 and len(labels) < n:
        for _ in range(n_permutations):
            sampled = rng.choice(n, size=len(labels), replace=False)
            if float(np.mean(rank_pct[sampled])) >= observed_mean:
                perm_count += 1
    permutation_p = float((perm_count + 1) / (n_permutations + 1)) if n_permutations else None

    ci: tuple[float, float] | None = None
    if n_bootstrap > 0 and len(label_ranks) > 1:
        boot = np.empty(n_bootstrap, dtype=float)
        for i in range(n_bootstrap):
            boot[i] = float(np.mean(rng.choice(label_ranks, size=len(label_ranks), replace=True)))
        ci = (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))

    return RankEvaluation(
        n_population=n,
        n_labels=len(labels),
        mean_rank_pct=mean_rank,
        median_rank_pct=median_rank,
        recall_at=recall,
        auroc_unlabeled_negative_lower_bound=auroc,
        permutation_p=permutation_p,
        bootstrap_ci95_mean_rank_pct=ci,
        label_rank_percentiles=[float(x) for x in label_ranks],
        label_dates_missing_from_population=[d.isoformat() for d in missing],
    )


def rank_evaluation_to_dict(result: RankEvaluation) -> dict[str, object]:
    return {
        "n_population": result.n_population,
        "n_labels": result.n_labels,
        "mean_rank_pct": result.mean_rank_pct,
        "median_rank_pct": result.median_rank_pct,
        "recall_at": result.recall_at,
        "auroc_unlabeled_negative_lower_bound": result.auroc_unlabeled_negative_lower_bound,
        "permutation_p": result.permutation_p,
        "bootstrap_ci95_mean_rank_pct": list(result.bootstrap_ci95_mean_rank_pct)
        if result.bootstrap_ci95_mean_rank_pct
        else None,
        "label_rank_percentiles": result.label_rank_percentiles,
        "label_dates_missing_from_population": result.label_dates_missing_from_population,
    }
