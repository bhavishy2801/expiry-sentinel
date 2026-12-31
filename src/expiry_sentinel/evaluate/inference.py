"""Statistical procedures added after the pre-registration. Everything here is exploratory."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import norm

SEED = 20260703


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (family-wise error control under any dependence)."""

    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - i) * p))
        adjusted[name] = running
    return adjusted


def benjamini_hochberg(p_values: Sequence[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""

    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(scaled[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def wilson_interval(hits: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a proportion."""

    if n <= 0:
        return (math.nan, math.nan)
    z = float(norm.ppf(0.5 + level / 2))
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def circular_shift_p(ranks: np.ndarray, is_label: np.ndarray) -> float:
    """Permutation p-value that keeps the labels' spacing in time and moves them as one block.

    `ranks` must be in date order. The observed alignment counts as one of the `n` shifts, so the
    smallest attainable value is `1 / n`.
    """

    ranks = np.asarray(ranks, dtype=float)
    positions = np.flatnonzero(is_label)
    n = len(ranks)
    means = np.array([ranks[(positions + shift) % n].mean() for shift in range(n)])
    return float((means >= means[0] - 1e-12).mean())


def windowed_permutation_p(
    ranks: np.ndarray, is_label: np.ndarray, *, n_permutations: int = 10_000, seed: int = SEED
) -> tuple[float, float, int]:
    """Uniform permutation restricted to days between the first and last label.

    Returns the p-value, the labels' mean rank percentile re-ranked inside that window, and the window
    length. This removes differences between the labeled era and the rest of the sample.
    """

    from expiry_sentinel.detect.common import descending_rank_pct

    positions = np.flatnonzero(is_label)
    window = slice(positions[0], positions[-1] + 1)
    inside = descending_rank_pct(np.asarray(ranks, dtype=float)[window])
    labels = np.asarray(is_label, dtype=bool)[window]
    observed = float(inside[labels].mean())
    rng = np.random.default_rng(seed)
    draws = rng.permuted(np.tile(inside, (n_permutations, 1)), axis=1)[:, : int(labels.sum())].mean(axis=1)
    return float(((draws >= observed - 1e-12).sum() + 1) / (n_permutations + 1)), observed, len(inside)


def paired_bootstrap_difference(
    a: np.ndarray, b: np.ndarray, *, n_bootstrap: int = 10_000, seed: int = SEED
) -> tuple[float, tuple[float, float]]:
    """Mean of `a - b` over the same labeled days with a percentile bootstrap 95% interval."""

    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boot = diff[rng.integers(0, len(diff), size=(n_bootstrap, len(diff)))].mean(axis=1)
    return float(diff.mean()), (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))


def upper_tail_p(scores: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Conservative empirical p-values `(1 + #{reference >= score}) / (1 + n)`; ties count against."""

    ref = np.sort(np.asarray(reference, dtype=float))
    at_least = len(ref) - np.searchsorted(ref, np.asarray(scores, dtype=float), side="left")
    return (1 + at_least) / (1 + len(ref))


def fixed_fpr_threshold(reference: np.ndarray, alpha: float) -> float:
    """Smallest observed cut-off with at most `alpha` of `reference` at or above it.

    Works for discrete scores, where the achieved rate can be well below `alpha`. Returns infinity when
    even the maximum is too common.
    """

    ref = np.asarray(reference, dtype=float)
    ref = ref[np.isfinite(ref)]
    values, counts = np.unique(ref, return_counts=True)
    tail = np.cumsum(counts[::-1])[::-1] / len(ref)
    allowed = values[tail <= alpha + 1e-12]
    return float(allowed[0]) if len(allowed) else math.inf
