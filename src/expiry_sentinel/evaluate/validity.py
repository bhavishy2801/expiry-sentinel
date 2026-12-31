"""Mandatory validity checks: placebos, confounds, sensitivity and regime comparisons."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import date

import numpy as np
import polars as pl
import statsmodels.api as sm
from scipy.stats import ks_2samp

from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict


def nonexpiry_placebo(placebo_scores: np.ndarray, labeled_scores: np.ndarray) -> dict[str, object]:
    """Where labeled expiry-day scores fall in the non-expiry score distribution (mid-rank, 0.5 = same)."""

    placebo = np.asarray(placebo_scores, dtype=float)
    placebo = placebo[np.isfinite(placebo)]
    labeled = np.asarray(labeled_scores, dtype=float)
    labeled = labeled[np.isfinite(labeled)]
    if placebo.size < 5 or labeled.size == 0:
        return {"available": False, "reason": "fewer than five placebo scores or no labeled scores"}
    percentiles = [float((placebo < s).mean() + 0.5 * (placebo == s).mean()) for s in labeled]
    return {
        "available": True,
        "n_nonexpiry": int(placebo.size),
        "n_labels": int(labeled.size),
        "share_of_placebo_scores_tied_at_zero": float((placebo == 0).mean()),
        "mean_labeled_percentile": float(np.mean(percentiles)),
    }


def cross_index_placebo(
    other: pl.DataFrame,
    score_column: str,
    population_dates: Iterable[date],
    label_dates: Iterable[date],
    *,
    n_permutations: int,
) -> dict[str, object]:
    """Rank the label dates on another index, inside the same set of dates as the primary ranking."""

    frame = other.filter(pl.col("date").is_in(list(population_dates))).sort("date")
    labels = set(label_dates)
    found = labels.intersection(frame.get_column("date").to_list())
    if not labels or not found:
        return {
            "available": False,
            "reason": f"0 of {len(labels)} label dates exist in the other index's feature table",
        }
    metrics = label_metrics(
        frame.get_column("date").to_list(),
        frame.get_column(score_column).to_list(),
        labels,
        n_permutations=n_permutations,
    )
    return {"available": metrics.n_labels > 0, **rank_evaluation_to_dict(metrics)}


CONTINUOUS_CONTROLS = (
    "overnight_gap",
    "market_day_return",
    "india_vix_level",
    "india_vix_change",
)


def control_matrix(df: pl.DataFrame, extra: Sequence[str] = ()) -> pl.DataFrame:
    """Every pre-registered section-7 control that was collected, as numeric columns.

    Days since the last expiry-rule change are undefined before the first documented change, so they
    enter as `log1p(days)` plus an indicator for "no documented change yet". `extra` adds unregistered
    columns, for exploratory use only.
    """

    days = pl.col("control_days_since_expiry_rule_change").cast(pl.Float64)
    return df.select(
        *[pl.col(c).cast(pl.Float64) for c in (*CONTINUOUS_CONTROLS, *extra)],
        (pl.col("control_event_flags") != "").cast(pl.Float64).alias("scheduled_event"),
        pl.col("control_rebalance_day").cast(pl.Float64).alias("rebalance_day"),
        (pl.col("control_expiry_type") == "monthly").cast(pl.Float64).alias("monthly_expiry"),
        days.fill_null(0).log1p().alias("log_days_since_rule_change"),
        days.is_null().cast(pl.Float64).alias("before_first_rule_change"),
    )


def confound_residual_evaluation(
    df: pl.DataFrame,
    score_column: str,
    label_dates: Iterable[date],
    *,
    n_permutations: int = 10_000,
    extra_controls: Sequence[str] = (),
) -> dict[str, object]:
    """Regress scores on the recorded controls and re-rank the residuals.

    Rows lost to missing controls are counted and named, because silently dropping them once removed a
    third of the sample. A score that the controls reproduce exactly has no residual to rank: what is left
    is rounding noise that differs between machines.
    """

    label_dates = list(label_dates)
    controls = control_matrix(df, extra_controls)
    y_all = df.get_column(score_column).cast(pl.Float64).fill_null(np.nan).to_numpy()
    x_all = controls.fill_null(np.nan).to_numpy()
    finite = np.isfinite(y_all) & np.isfinite(x_all).all(axis=1)
    all_dates = df.get_column("date").to_list()
    varying = x_all[finite].std(axis=0) > 0 if finite.any() else np.zeros(x_all.shape[1], dtype=bool)
    names = [name for name, keep in zip(controls.columns, varying, strict=True) if keep]
    if int(finite.sum()) < len(names) + 12:
        return {"available": False, "reason": f"only {int(finite.sum())} complete rows"}
    x = x_all[finite][:, varying]
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    fit = sm.OLS(y_all[finite], sm.add_constant(x, has_constant="add")).fit(cov_type="HC3")
    if fit.rsquared > 1 - 1e-9:
        return {"available": False, "reason": "the controls reproduce this score exactly"}
    dates = [d for d, keep in zip(all_dates, finite, strict=True) if keep]
    result = label_metrics(dates, np.asarray(fit.resid).tolist(), label_dates, n_permutations=n_permutations)
    return {
        "available": True,
        "controls": names,
        "controls_dropped_as_constant": [n for n in controls.columns if n not in names],
        "n_population": len(all_dates),
        "n_used": len(dates),
        "dates_dropped_for_missing_controls": [
            d.isoformat() for d, keep in zip(all_dates, finite, strict=True) if not keep
        ],
        "r_squared": float(fit.rsquared),
        "standardized_coefficients": dict(zip(names, map(float, fit.params[1:]), strict=True)),
        "hc3_p_values": dict(zip(names, map(float, fit.pvalues[1:]), strict=True)),
        "residual_label_metrics": rank_evaluation_to_dict(result),
    }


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
