"""Checks of the statistical functions against reference implementations and known answers."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from sklearn.linear_model import LogisticRegression
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from expiry_sentinel.detect.anomaly import AnomalyModel, robust_anomaly_distance
from expiry_sentinel.detect.common import descending_rank_pct
from expiry_sentinel.detect.pu import out_of_fold_logits, pu_scores, refit_permutation_p
from expiry_sentinel.evaluate.inference import (
    benjamini_hochberg,
    circular_shift_p,
    fixed_fpr_threshold,
    holm,
    paired_bootstrap_difference,
    upper_tail_p,
    wilson_interval,
    windowed_permutation_p,
)

DAYS = [date(2023, 1, 5) + timedelta(days=7 * i) for i in range(80)]


def _frame(rng: np.random.Generator) -> pl.DataFrame:
    columns = {f"{f}_z": rng.normal(size=len(DAYS)) for f in ("A1", "A2", "A3", "A4", "A5", "A8")}
    return pl.DataFrame({"date": DAYS, "index": ["X"] * len(DAYS), **columns})


@given(st.lists(st.floats(0, 1), min_size=1, max_size=30))
def test_corrections_match_statsmodels(p):
    names = [str(i) for i in range(len(p))]
    ours = holm(dict(zip(names, p, strict=True)))
    assert [ours[n] for n in names] == pytest.approx(multipletests(p, method="holm")[1])
    assert benjamini_hochberg(p) == pytest.approx(multipletests(p, method="fdr_bh")[1])


@given(st.integers(0, 50), st.integers(1, 50))
def test_wilson_matches_statsmodels(hits, n):
    hits = min(hits, n)
    assert wilson_interval(hits, n) == pytest.approx(proportion_confint(hits, n, method="wilson"), abs=1e-9)


@given(st.lists(st.integers(0, 6), min_size=5, max_size=200), st.sampled_from([0.01, 0.05, 0.2]))
def test_fixed_fpr_threshold_never_exceeds_alpha(scores, alpha):
    scores = np.array(scores, dtype=float)
    assert (scores >= fixed_fpr_threshold(scores, alpha)).mean() <= alpha + 1e-12


def test_upper_tail_p_counts_ties_against_the_score():
    assert upper_tail_p(np.array([0.0, 2.0, 5.0]), np.array([0.0, 0.0, 2.0])) == pytest.approx([1.0, 0.5, 0.25])


def test_circular_shift_keeps_label_spacing():
    ranks = np.zeros(20)
    ranks[[3, 5]] = 1.0
    labels = np.zeros(20, dtype=bool)
    labels[[3, 5]] = True
    assert circular_shift_p(ranks, labels) == pytest.approx(1 / 20)
    assert circular_shift_p(np.ones(20), labels) == 1.0


def test_window_permutation_removes_an_era_effect():
    """Labels sit in a high-score era but are ordinary inside it."""
    rng = np.random.default_rng(3)
    scores = np.r_[rng.normal(0, 1, 100), rng.normal(5, 1, 40)]
    labels = np.zeros(140, dtype=bool)
    labels[100 + np.arange(0, 40, 3)] = True
    naive = np.mean([descending_rank_pct(scores)[labels].mean() <= descending_rank_pct(scores)[rng.permutation(labels)].mean() for _ in range(500)])
    p, _, n = windowed_permutation_p(descending_rank_pct(scores), labels, n_permutations=2_000)
    assert naive < 0.01
    assert p > 0.05
    assert n == 40


def test_paired_bootstrap_brackets_the_mean():
    mean, (low, high) = paired_bootstrap_difference(np.arange(10.0), np.zeros(10))
    assert mean == 4.5
    assert low < mean < high


def test_out_of_fold_logits_match_scikit_learn():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(40, 4))
    y = (np.arange(40) % 6 == 0).astype(int)
    groups = np.arange(40) // 4
    ours = out_of_fold_logits(x, y, groups)
    for g in (0, 3, 9):
        keep = groups != g
        model = LogisticRegression(C=1.0, tol=1e-10, max_iter=5000).fit(x[keep], y[keep])
        prevalence = y[keep].mean()
        expected = model.decision_function(x[~keep]) - np.log(prevalence / (1 - prevalence))
        assert ours[~keep] == pytest.approx(expected, abs=1e-4)


def test_a_day_cannot_influence_its_own_out_of_fold_score():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(40, 4))
    y = (np.arange(40) % 5 == 0).astype(int)
    groups = np.arange(40) // 2
    before = out_of_fold_logits(x, y, groups)
    y[6:8] = 1 - y[6:8]
    assert out_of_fold_logits(x, y, groups)[6:8] == pytest.approx(before[6:8])


def test_assumed_priors_do_not_change_the_ranking():
    scores = pu_scores(_frame(np.random.default_rng(5)), DAYS[::8], strategy="A")
    ranks = [scores.get_column(f"pu_A_{p}_rank_pct").to_numpy() for p in ("02", "05", "10")]
    assert (ranks[0] == ranks[1]).all()
    assert (ranks[1] == ranks[2]).all()


def test_refit_permutation_is_calibrated_when_features_are_noise():
    values = [
        refit_permutation_p(_frame(np.random.default_rng(100 + i)), DAYS[3::9], strategy="A", n_permutations=39)
        for i in range(40)
    ]
    assert 0.3 < np.mean(values) < 0.7
    assert np.mean(np.array(values) <= 0.1) <= 0.25


def test_anomaly_model_scores_new_rows_like_the_fitted_ones():
    x = np.random.default_rng(6).normal(size=(80, 4))
    assert AnomalyModel(x).score(x[:5]) == pytest.approx(robust_anomaly_distance(x)[:5])
