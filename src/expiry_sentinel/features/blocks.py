"""Common feature-building blocks defined by the pre-registration."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import cast

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

from expiry_sentinel.clean.bars import close_returns


@dataclass(frozen=True)
class ChangePoint:
    index: int
    time: datetime
    pre_residual: float
    post_residual: float
    opposite_sign: bool
    objective: float


@dataclass(frozen=True)
class WeightEstimate:
    weights: np.ndarray
    r2: float
    converged: bool
    fallback: bool


def minute_mask(times: Sequence[datetime], start: time, end: time) -> np.ndarray:
    """Inclusive bar-open time mask."""

    return np.array([start <= ts.time() <= end for ts in times], dtype=bool)


def returns_1d(close: np.ndarray) -> np.ndarray:
    return close_returns(np.asarray(close, dtype=float))


def portfolio_returns(close_matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted average of constituent close-to-close log returns.

    Constituent weights are renormalized among columns finite at both endpoints of each minute. Columns
    with unavailable prices therefore do not create artificial zero returns.
    """

    close_matrix = np.asarray(close_matrix, dtype=float)
    weights = np.asarray(weights, dtype=float)
    rets = close_returns(close_matrix)
    valid = np.isfinite(close_matrix)
    valid_pair = valid[1:, :] & valid[:-1, :]
    valid_pair = np.vstack([np.zeros((1, close_matrix.shape[1]), dtype=bool), valid_pair])
    w = np.broadcast_to(weights.reshape(1, -1), rets.shape).astype(float)
    w = np.where(valid_pair, w, 0.0)
    denom = w.sum(axis=1)
    numer = (rets * w).sum(axis=1)
    out = np.zeros(close_matrix.shape[0], dtype=float)
    np.divide(numer, denom, out=out, where=denom > 0)
    return out


def estimate_beta(index_returns: np.ndarray, market_returns: np.ndarray) -> float:
    """Trailing market beta, clamped to [0, 3] as pre-registered."""

    x = np.asarray(market_returns, dtype=float)
    y = np.asarray(index_returns, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if x.size < 20 or np.var(x) <= 0:
        return 1.0
    beta = float(np.cov(x, y, ddof=0)[0, 1] / np.var(x))
    return float(np.clip(beta, 0.0, 3.0))


def residual_returns(
    index_close: np.ndarray,
    market_close_matrix: np.ndarray,
    market_weights: np.ndarray,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(index_returns, market_returns, residual_returns)`."""

    idx = returns_1d(index_close)
    market = portfolio_returns(market_close_matrix, market_weights)
    return idx, market, idx - float(beta) * market


def residual_volatility(residual: np.ndarray) -> float:
    return float(np.sqrt(np.sum(np.square(np.asarray(residual, dtype=float)))))


def find_changepoint(
    residual: np.ndarray,
    times: Sequence[datetime],
    *,
    search_start: time = time(10, 30),
    search_end: time = time(13, 30),
) -> ChangePoint:
    """Find the pre-registered opposite-sign cumulative-residual changepoint."""

    r = np.asarray(residual, dtype=float)
    if r.ndim != 1 or len(r) != len(times) or len(r) < 10:
        raise ValueError("residual must be one-dimensional and aligned to session times")
    cumulative = np.cumsum(r)
    total = float(cumulative[-1])
    candidates = np.flatnonzero(minute_mask(times, search_start, search_end))
    if candidates.size == 0:
        raise ValueError("changepoint search window contains no bars")

    rows: list[tuple[float, int, float, float, bool]] = []
    for idx in candidates:
        pre = float(cumulative[idx])
        post = float(total - pre)
        objective = abs(pre) + abs(post)
        opposite = pre * post < 0.0
        rows.append((objective, int(idx), pre, post, opposite))
    opposite_rows = [row for row in rows if row[4]]
    pool = opposite_rows if opposite_rows else rows
    objective, selected_idx, pre, post, opposite = max(pool, key=lambda row: (row[0], -row[1]))
    return ChangePoint(
        index=selected_idx,
        time=times[selected_idx],
        pre_residual=pre,
        post_residual=post,
        opposite_sign=opposite if opposite_rows else False,
        objective=float(objective),
    )


def turnover_matrix(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    close = np.asarray(close, dtype=float)
    volume = np.asarray(volume, dtype=float)
    return np.where(np.isfinite(close), close, 0.0) * np.where(np.isfinite(volume), volume, 0.0)


def bulk_signed_flow(close: np.ndarray, volume: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bulk-volume-classification signed flow.

    Returns `(weighted_flow_by_minute, signed_rupee_matrix)`. The implementation uses minute-bar close
    changes because public Tier-1 data do not contain individual trades.
    """

    close = np.asarray(close, dtype=float)
    turnover = turnover_matrix(close, volume)
    dp = np.zeros_like(close, dtype=float)
    dp[1:, :] = close[1:, :] - close[:-1, :]
    signed = np.zeros_like(turnover, dtype=float)
    for j in range(close.shape[1]):
        nonzero = dp[:, j][np.isfinite(dp[:, j]) & (dp[:, j] != 0.0)]
        scale = float(np.std(nonzero)) if nonzero.size >= 2 else 0.0
        scale = max(scale, 0.05)
        z = np.nan_to_num(dp[:, j] / scale, nan=0.0, posinf=0.0, neginf=0.0)
        signed[:, j] = turnover[:, j] * (2.0 * ndtr(z) - 1.0)
    weights = np.asarray(weights, dtype=float).reshape(1, -1)
    weighted = (signed * weights).sum(axis=1)
    return weighted, signed


def weighted_turnover(close: np.ndarray, volume: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float).reshape(1, -1)
    return (turnover_matrix(close, volume) * weights).sum(axis=1)


def gross_weighted_turnover(close: np.ndarray, volume: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(weighted_turnover(close, volume, weights)))


def constrained_weight_estimate(
    constituent_return_matrix: np.ndarray,
    index_returns: np.ndarray,
    *,
    min_r2: float = 0.70,
    initial_weights: np.ndarray | None = None,
) -> WeightEstimate:
    """Estimate non-negative weights summing to one by constrained least squares."""

    x = np.asarray(constituent_return_matrix, dtype=float)
    y = np.asarray(index_returns, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise ValueError("constituent matrix and index returns must align")
    n = x.shape[1]
    valid = np.isfinite(y) & np.isfinite(x).all(axis=1)
    x = x[valid]
    y = y[valid]
    if x.shape[0] < max(50, n * 5) or np.var(y) <= 0.0:
        return WeightEstimate(np.full(n, 1.0 / n), 0.0, False, True)

    def objective(w: np.ndarray) -> float:
        resid = x @ w - y
        return 0.5 * float(resid @ resid)

    def gradient(w: np.ndarray) -> np.ndarray:
        return x.T @ (x @ w - y)

    w0 = np.full(n, 1.0 / n)
    if initial_weights is not None:
        candidate = np.asarray(initial_weights, dtype=float)
        if candidate.shape == (n,) and np.isfinite(candidate).all() and candidate.sum() > 0:
            w0 = np.clip(candidate, 0.0, 1.0)
            w0 = w0 / float(w0.sum())
    result = minimize(
        objective,
        w0,
        jac=gradient,
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    w = np.asarray(result.x if result.success else w0, dtype=float)
    w = np.clip(w, 0.0, 1.0)
    total = float(w.sum())
    w = w / total if total > 0 else w0
    resid = x @ w - y
    rss = float(resid @ resid)
    tss = float((y - y.mean()) @ (y - y.mean()))
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    fallback = (not result.success) or r2 < min_r2
    if fallback:
        w = w0
    return WeightEstimate(w, float(r2), bool(result.success), bool(fallback))


def robust_z(value: float, baseline: Iterable[float], *, min_periods: int = 8) -> float | None:
    """Median/MAD robust z-score with the pre-registered zero-MAD fallback."""

    vals = np.asarray([v for v in baseline if v is not None and math.isfinite(float(v))], dtype=float)
    if vals.size < min_periods or not math.isfinite(float(value)):
        return None
    med = float(np.median(vals))
    deviations = np.abs(vals - med)
    mad = float(np.median(deviations))
    if mad == 0.0:
        nonzero = deviations[deviations > 0]
        mad = float(np.median(nonzero)) if nonzero.size else 0.0
    if mad == 0.0:
        return None
    return float((float(value) - med) / (1.4826 * mad))


def add_baseline_zscores(
    rows: list[dict[str, object]],
    feature_columns: Sequence[str],
    *,
    date_column: str = "date",
    group_column: str = "day_type",
    baseline_window: int = 20,
    min_periods: int = 8,
    exclude_dates: set[date] | None = None,
) -> list[dict[str, object]]:
    """Add trailing same-type robust z-scores to row dictionaries.

    Input rows are copied, sorted by date within each group. The current row and future rows are never
    included. `exclude_dates` supports the pre-registered sensitivity that excludes labeled dates from
    baselines.
    """

    exclude_dates = exclude_dates or set()
    output = [dict(row) for row in rows]
    groups: dict[object, list[int]] = {}
    for i, row in enumerate(output):
        groups.setdefault(row.get(group_column), []).append(i)
    for indices in groups.values():
        indices.sort(key=lambda i: cast(date, output[i][date_column]))
        history: list[dict[str, object]] = []
        for i in indices:
            row = output[i]
            for col in feature_columns:
                value = row.get(col)
                baseline = [
                    float(x)
                    for x in (h.get(col) for h in history if h.get(date_column) not in exclude_dates)
                    if isinstance(x, (int, float))
                ]
                z = robust_z(float(value), baseline, min_periods=min_periods) if isinstance(value, (int, float)) else None
                row[f"{col}_z"] = z
            history.append(row)
            if len(history) > baseline_window:
                del history[: len(history) - baseline_window]
    return output


def sign(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(float(value)) else None
