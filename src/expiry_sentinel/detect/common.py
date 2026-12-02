"""Shared detector helpers."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import rankdata


def descending_rank_pct(values: np.ndarray) -> np.ndarray:
    """Rank percentile where the highest score is near 1.0; ties use average ranks."""

    x = np.asarray(values, dtype=float)
    out = np.full(x.shape, np.nan, dtype=float)
    valid = np.isfinite(x)
    if valid.any():
        ranks = rankdata(-x[valid], method="average")
        out[valid] = (len(ranks) - ranks + 0.5) / len(ranks)
    return out


def z_columns(df: pl.DataFrame, feature_ids: list[str]) -> list[str]:
    return [f"{feature}_z" for feature in feature_ids if f"{feature}_z" in df.columns]


def matrix_from_z(df: pl.DataFrame, columns: list[str]) -> np.ndarray:
    if not columns:
        return np.empty((df.height, 0))
    return df.select(columns).to_numpy().astype(float)


def median_impute(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median-impute columns, using zero for all-missing columns."""

    x = np.asarray(x, dtype=float).copy()
    medians = np.zeros(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        col = x[:, j]
        finite = np.isfinite(col)
        medians[j] = float(np.median(col[finite])) if finite.any() else 0.0
        col[~finite] = medians[j]
        x[:, j] = col
    return x, medians


def reason_from_hits(hits: list[tuple[str, float]], *, strategy: str, max_items: int = 3) -> str:
    """Plain-language, non-attributive explanation required by project ground rules."""

    if not hits:
        return (
            f"No strong public-data feature crossed the frozen threshold for the alleged "
            f"{strategy} pattern."
        )
    top = sorted(hits, key=lambda item: -item[1])[:max_items]
    pieces = ", ".join(f"{name} z={value:.2f}" for name, value in top)
    return (
        f"Public data showed a stronger than usual pattern consistent with the alleged "
        f"{strategy} footprint: {pieces}. This is not attribution to any trader."
    )
