"""Mandatory validity checks: placebos, confounds, sensitivity and regime comparisons."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy.stats import ks_2samp

from expiry_sentinel.detect.common import descending_rank_pct
from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict


def placebo_rank_summary(
    placebo_df: pl.DataFrame,
    score_column: str,
    probe_dates: Iterable[date],
) -> dict[str, object]:
    """Summarize how probe-date scores rank inside a placebo population."""

    if placebo_df.height == 0 or score_column not in placebo_df.columns:
        return {"available": False, "reason": "placebo population or score column missing"}
    scores = placebo_df.get_column(score_column).to_numpy().astype(float)
    pct = descending_rank_pct(scores)
    dates = placebo_df.get_column("date").to_list()
    probes = set(probe_dates)
    values = [float(pct[i]) for i, day in enumerate(dates) if day in probes and np.isfinite(pct[i])]
    return {
        "available": True,
        "n_population": placebo_df.height,
        "n_probe_dates_found": len(values),
        "mean_rank_pct": float(np.mean(values)) if values else None,
        "median_rank_pct": float(np.median(values)) if values else None,
        "rank_percentiles": values,
        "interpretation": (
            "High values here mean the detector is probably finding broad volatile days rather than an "
            "expiry-specific footprint."
        ),
    }


def confound_residual_evaluation(
    df: pl.DataFrame,
    score_column: str,
    label_dates: Iterable[date],
    *,
    control_columns: list[str] | None = None,
    n_permutations: int = 10_000,
) -> dict[str, object]:
    """Regress scores on recorded controls and evaluate labels among residual scores."""

    control_columns = control_columns or ["overnight_gap", "market_day_return", "index_intraday_range"]
    needed = [c for c in control_columns if c in df.columns]
    if score_column not in df.columns or not needed:
        return {"available": False, "reason": "score or control columns missing"}
    work = df.select(["date", score_column, *needed]).drop_nulls()
    if work.height < max(12, len(needed) + 4):
        return {"available": False, "reason": "insufficient complete rows"}
    y_all = work.get_column(score_column).to_numpy().astype(float)
    x_all = work.select(needed).to_numpy().astype(float)
    finite = np.isfinite(y_all) & np.isfinite(x_all).all(axis=1)
    if int(finite.sum()) < max(12, len(needed) + 4):
        return {"available": False, "reason": "insufficient finite complete rows"}
    dates = [day for day, keep in zip(work.get_column("date").to_list(), finite, strict=False) if keep]
    y = y_all[finite]
    x = sm.add_constant(x_all[finite], has_constant="add")
    try:
        fit = sm.OLS(y, x).fit(cov_type="HC3")
    except Exception as exc:
        return {"available": False, "reason": f"OLS failed: {exc}"}
    residual = np.asarray(fit.resid)
    result = label_metrics(
        dates,
        residual.astype(float).tolist(),
        label_dates,
        n_permutations=n_permutations,
    )
    return {
        "available": True,
        "controls": needed,
        "r_squared": float(fit.rsquared),
        "residual_label_metrics": rank_evaluation_to_dict(result),
        "coefficients": {name: float(val) for name, val in zip(["const", *needed], fit.params, strict=False)},
    }


def sensitivity_grid(base_function: Callable[..., dict[str, object]], grid: dict[str, list[object]]) -> list[dict[str, object]]:
    """Evaluate a caller-supplied function over a small parameter grid.

    `base_function` must accept the grid keys as keyword arguments and return a JSON-serializable dict.
    This thin wrapper keeps sensitivity execution explicit and reproducible.
    """

    keys = list(grid)
    rows: list[dict[str, object]] = []

    def visit(pos: int, current: dict[str, object]) -> None:
        if pos == len(keys):
            result = base_function(**current)
            rows.append({**current, "result": result})
            return
        key = keys[pos]
        for value in grid[key]:
            current[key] = value
            visit(pos + 1, current)
        current.pop(key, None)

    visit(0, {})
    return rows


def regime_distribution_test(
    df: pl.DataFrame,
    score_column: str,
    split_date: date,
) -> dict[str, object]:
    """Two-sample Kolmogorov-Smirnov comparison before/after a regime date."""

    if score_column not in df.columns:
        return {"available": False, "reason": "score column missing"}
    before = df.filter(pl.col("date").lt(split_date)).get_column(score_column).to_numpy().astype(float)
    after = df.filter(pl.col("date").ge(split_date)).get_column(score_column).to_numpy().astype(float)
    before = before[np.isfinite(before)]
    after = after[np.isfinite(after)]
    if before.size < 3 or after.size < 3:
        return {"available": False, "reason": "insufficient observations"}
    stat = ks_2samp(before, after)
    return {
        "available": True,
        "split_date": split_date.isoformat(),
        "n_before": int(before.size),
        "n_after": int(after.size),
        "ks_statistic": float(stat.statistic),
        "p_value": float(stat.pvalue),
    }
