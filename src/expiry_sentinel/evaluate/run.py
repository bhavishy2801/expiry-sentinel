"""Pre-registered evaluation, its validity checks, and separately labeled exploratory analyses."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import cast

import numpy as np
import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.anomaly import AnomalyModel, anomaly_scores
from expiry_sentinel.detect.baselines import trivial_baseline_scores
from expiry_sentinel.detect.common import descending_rank_pct, matrix_from_z
from expiry_sentinel.detect.pu import PRIORS, pu_out_of_fold_scores, pu_scores, refit_permutation_p
from expiry_sentinel.detect.scorecard import scorecard_scores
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
from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict
from expiry_sentinel.evaluate.validity import (
    confound_residual_evaluation,
    cross_index_placebo,
    nonexpiry_placebo,
    regime_distribution_test,
)
from expiry_sentinel.features.strategy_a import TIER1_A_FEATURES
from expiry_sentinel.features.strategy_b import TIER1_B_FEATURES
from expiry_sentinel.storage import atomic_write_json, sha256_text_crlf

PRIMARY_START = date(2023, 1, 1)
PRIMARY_END = date(2025, 3, 31)
ORDER_DATE = date(2025, 7, 3)
ANALYSIS_VERSION = "1.1"
STRATEGIES = {"A": "intraday", "B": "marking_close"}


def preregistration_hash(settings: Settings) -> str:
    return sha256_text_crlf(settings.preregistration_path)


def check_or_create_freeze(settings: Settings, *, freeze_check: bool) -> str:
    """Create or verify the evaluation freeze record.

    The first evaluation establishes the hash. Later runs with `freeze_check=True` fail if the file has
    changed, satisfying the threshold-freeze validity requirement.
    """

    current = preregistration_hash(settings)
    path = settings.results_dir / "preregistration_freeze.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        old = payload.get("sha256")
        if freeze_check and old != current:
            raise RuntimeError(
                "docs/PREREGISTRATION.md changed after the first frozen evaluation; "
                f"old={old} current={current}. Create a new preregistration version instead of editing history."
            )
    else:
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            path,
            {
                "sha256": current,
                "created_at": datetime.now(UTC).isoformat(),
                "path": "docs/PREREGISTRATION.md",
            },
        )
    return current


def load_labels(settings: Settings) -> pl.DataFrame:
    labels = pl.read_csv(settings.labels_path)
    return labels.with_columns(pl.col("date").str.to_date())


def feature_table_path(settings: Settings, index: str) -> Path:
    return settings.feature_dir / f"index={index.upper()}" / "features.parquet"


def load_feature_table(settings: Settings, index: str) -> pl.DataFrame:
    path = feature_table_path(settings, index)
    if not path.exists():
        raise FileNotFoundError(f"feature table not found: {path}; run `sentinel features --index {index}`")
    return pl.read_parquet(path)


def label_dates_for(labels: pl.DataFrame, index: str, strategy: str) -> list[date]:
    return (
        labels.filter(pl.col("index").eq(index.upper()), pl.col("strategy").eq(strategy))
        .sort("date")
        .get_column("date")
        .to_list()
    )


def join_all_scores(df: pl.DataFrame, labels: pl.DataFrame, *, index: str) -> pl.DataFrame:
    """Join every registered detector and baseline score to the feature rows."""

    joined = df
    frames = [scorecard_scores(df), anomaly_scores(df), trivial_baseline_scores(df)]
    for strategy, group in STRATEGIES.items():
        frames.append(pu_scores(df, label_dates_for(labels, index, group), strategy=strategy, priors=PRIORS))
    for frame in frames:
        joined = joined.join(frame, on=["date", "index"], how="left")
    return joined


def score_like_population(frame: pl.DataFrame, population: pl.DataFrame) -> pl.DataFrame:
    """Score other days with the detectors as fitted on the ranking population."""

    out = frame.join(scorecard_scores(frame), on=["date", "index"], how="left")
    columns = []
    for strategy, features in (("A", TIER1_A_FEATURES), ("B", TIER1_B_FEATURES)):
        cols = [f"{f}_z" for f in features]
        model = AnomalyModel(matrix_from_z(population, cols))
        columns.append(pl.Series(f"anomaly_{strategy}_score", model.score(matrix_from_z(frame, cols))))
    return out.with_columns(
        *columns,
        pl.col("index_day_return").abs().alias("baseline_abs_return_score"),
        pl.col("index_intraday_range").alias("baseline_range_score"),
    )


def _rank_block(scored: pl.DataFrame, column: str, dates: list[date], n_perm: int, n_boot: int) -> dict[str, object]:
    return rank_evaluation_to_dict(
        label_metrics(
            scored.get_column("date").to_list(),
            scored.get_column(column).to_list(),
            dates,
            n_permutations=n_perm,
            n_bootstrap=n_boot,
        )
    )


def detector_columns() -> list[tuple[str, str, str, dict[str, object]]]:
    """`(name, score column, label group, extra fields)` for every registered evaluation."""

    rows: list[tuple[str, str, str, dict[str, object]]] = []
    for strategy, group in STRATEGIES.items():
        rows.append((f"scorecard_{group}", f"scorecard_{strategy}_score", group, {}))
        rows.append((f"anomaly_{group}", f"anomaly_{strategy}_score", group, {}))
        for prior in PRIORS:
            name = f"pu_{strategy}_{int(prior * 100):02d}"
            rows.append((name, f"{name}_score", group, {"assumed_prior": prior}))
        for base in ("random", "abs_return", "turnover", "range"):
            rows.append((f"baseline_{base}_{group}", f"baseline_{base}_score", group, {}))
    return rows


def build_validity_appendix(
    settings: Settings,
    all_features: pl.DataFrame,
    scored: pl.DataFrame,
    labels: pl.DataFrame,
    index: str,
    *,
    start: date,
    end: date,
    n_permutations: int,
) -> dict[str, object]:
    """Pre-registered placebo and confound checks for each detector and the two strongest baselines."""

    window = all_features.filter(pl.col("date").is_between(start, end))
    placebo = score_like_population(window.filter(pl.col("day_type") == "nonexpiry"), scored)
    other_index = "NIFTY" if index == "BANKNIFTY" else "BANKNIFTY"
    other: pl.DataFrame | None = None
    if feature_table_path(settings, other_index).exists():
        raw = load_feature_table(settings, other_index).filter(
            pl.col("date").is_in(scored.get_column("date").to_list())
        )
        other = score_like_population(raw, raw) if raw.height else None

    checks: dict[str, object] = {}
    for strategy, group in STRATEGIES.items():
        dates = label_dates_for(labels, index, group)
        for name, column in _validity_columns(strategy):
            labeled = scored.filter(pl.col("date").is_in(dates)).get_column(column)
            cross: dict[str, object] = {"available": False, "reason": f"no {other_index} feature rows"}
            if other is not None:
                cross = cross_index_placebo(
                    other, column, scored.get_column("date").to_list(), dates, n_permutations=n_permutations
                )
            checks[f"{name}_{group}"] = {
                "nonexpiry_placebo": nonexpiry_placebo(
                    placebo.get_column(column).to_numpy(), labeled.to_numpy()
                ),
                "cross_index_placebo": {"comparison_index": other_index, **cross},
                "confound_residual": confound_residual_evaluation(
                    scored, column, dates, n_permutations=n_permutations
                ),
            }
    return checks


def _validity_columns(strategy: str) -> list[tuple[str, str]]:
    return [
        ("scorecard", f"scorecard_{strategy}_score"),
        ("anomaly", f"anomaly_{strategy}_score"),
        ("baseline_abs_return", "baseline_abs_return_score"),
        ("baseline_range", "baseline_range_score"),
    ]


def flagged_days(scored: pl.DataFrame, placebo: pl.DataFrame, *, alpha: float = 0.05) -> dict[str, object]:
    """Days flagged against non-expiry placebo days, before and after Benjamini-Hochberg correction.

    The cut-off is set on the first half of the placebo days and its false-positive rate is measured on
    the second half. Per-day p-values then use all placebo days.
    """

    out: dict[str, object] = {}
    middle = placebo.height // 2
    for strategy, group in STRATEGIES.items():
        columns = _validity_columns(strategy)
        for name, column in columns if group == "intraday" else columns[:2]:
            key = name if name.startswith("baseline") else f"{name}_{group}"
            reference = placebo.get_column(column).drop_nulls().to_numpy()
            scores = scored.get_column(column).drop_nulls().to_numpy()
            threshold = fixed_fpr_threshold(placebo[:middle].get_column(column).drop_nulls().to_numpy(), alpha)
            check = placebo[middle:].get_column(column).drop_nulls().to_numpy()
            hits = int((check >= threshold).sum())
            p = upper_tail_p(scores, reference)
            out[key] = {
                "alpha": alpha,
                "n_expiry_days": len(scores),
                "n_placebo_days": len(reference),
                "flagged_uncorrected": int((p <= alpha).sum()),
                "flagged_after_benjamini_hochberg": int((benjamini_hochberg(p) <= alpha).sum()),
                "placebo_false_positive_rate_held_out": hits / len(check),
                "placebo_false_positive_rate_ci95": list(wilson_interval(hits, len(check))),
                "n_held_out_placebo_days": len(check),
            }
    return out


def exploratory_analyses(
    scored: pl.DataFrame,
    labels: pl.DataFrame,
    index: str,
    detectors: dict[str, dict[str, object]],
    all_features: pl.DataFrame,
    *,
    start: date,
    end: date,
    n_permutations: int,
    n_refits: int,
) -> dict[str, object]:
    """Analyses added after the pre-registered evaluation was known. None replaces a registered result."""

    # The three PU priors give one ranking, and the random baseline tests nothing, so neither inflates
    # the family.
    family = {
        name: cast(float, block["permutation_p"])
        for name, block in detectors.items()
        if block.get("permutation_p") is not None
        and not name.startswith("baseline_random")
        and not name.endswith(("_02", "_10"))
    }
    result: dict[str, object] = {
        "holm_adjusted_p": holm(family),
        "holm_family_size": len(family),
        "time_aware": {},
        "pu_out_of_fold": {},
        "detector_minus_abs_return": {},
        "confound_residual_with_range": {},
    }
    dates = scored.get_column("date").to_list()
    for strategy, group in STRATEGIES.items():
        wanted = set(label_dates_for(labels, index, group))
        is_label = np.array([d in wanted for d in dates])
        if is_label.sum() < 2:
            continue
        columns = {
            f"scorecard_{group}": f"scorecard_{strategy}_score",
            f"anomaly_{group}": f"anomaly_{strategy}_score",
            f"pu_{strategy}_05": f"pu_{strategy}_05_score",
            f"baseline_abs_return_{group}": "baseline_abs_return_score",
            f"baseline_range_{group}": "baseline_range_score",
        }
        ranks = {name: descending_rank_pct(scored.get_column(c).to_numpy()) for name, c in columns.items()}
        for name, rank in ranks.items():
            if not np.isfinite(rank).all():
                continue
            p_window, mean_window, n_window = windowed_permutation_p(
                rank, is_label, n_permutations=n_permutations
            )
            cast(dict, result["time_aware"])[name] = {
                "circular_shift_p": circular_shift_p(rank, is_label),
                "label_window_p": p_window,
                "label_window_mean_rank_pct": mean_window,
                "label_window_days": n_window,
                "lag1_autocorrelation": float(np.corrcoef(rank[:-1], rank[1:])[0, 1]),
            }
        # Version 1.0 also controlled for the day's high-low range, which is not a registered control.
        for name, column in _validity_columns(strategy):
            cast(dict, result["confound_residual_with_range"])[f"{name}_{group}"] = confound_residual_evaluation(
                scored, column, wanted, n_permutations=n_permutations, extra_controls=["index_intraday_range"]
            )
        base = ranks[f"baseline_abs_return_{group}"][is_label]
        for name in list(columns)[:3]:
            difference, interval = paired_bootstrap_difference(ranks[name][is_label], base)
            cast(dict, result["detector_minus_abs_return"])[name] = {
                "mean_rank_pct_difference": difference,
                "ci95": list(interval),
                "n_labels": int(is_label.sum()),
            }
        for by_month in (False, True):
            scores = pu_out_of_fold_scores(scored, wanted, strategy=strategy, by_month=by_month)
            metrics = label_metrics(dates, scores.tolist(), wanted, n_permutations=0)
            cast(dict, result["pu_out_of_fold"])[
                f"pu_{strategy}_{'leave_month_out' if by_month else 'leave_day_out'}"
            ] = {
                "mean_rank_pct": metrics.mean_rank_pct,
                "bootstrap_ci95_mean_rank_pct": metrics.bootstrap_ci95_mean_rank_pct,
                "recall_at": metrics.recall_at,
                "n_labels": metrics.n_labels,
                "n_population": metrics.n_population,
                "refit_permutation_p": refit_permutation_p(
                    scored, wanted, strategy=strategy, by_month=by_month, n_permutations=n_refits
                ),
                "n_refit_permutations": n_refits,
            }

    window = all_features.filter(pl.col("date").is_between(start, end))
    placebo = window.filter(pl.col("day_type") == "nonexpiry").sort("date")
    if placebo.height >= 40:
        # Fitting the anomaly model on odd-month placebo days keeps it independent of both the expiry
        # days it scores and the even-month placebo days that calibrate it.
        fit = placebo.filter(pl.col("date").dt.month() % 2 == 1)
        calibration = score_like_population(placebo.filter(pl.col("date").dt.month() % 2 == 0), fit)
        result["flagged_days"] = flagged_days(score_like_population(_features_only(scored), fit), calibration)

    expiry = all_features.filter(pl.col("day_type") == "expiry").sort("date")
    regime = score_like_population(expiry, scored)
    result["regime_after_order_2025_07_03"] = {
        name: regime_distribution_test(regime.filter(pl.col("date") >= start), column, ORDER_DATE)
        for name, column in {
            "scorecard_intraday": "scorecard_A_score",
            "scorecard_marking_close": "scorecard_B_score",
            "anomaly_intraday": "anomaly_A_score",
            "anomaly_marking_close": "anomaly_B_score",
        }.items()
    }
    return result


def _features_only(scored: pl.DataFrame) -> pl.DataFrame:
    drop = [c for c in scored.columns if c.startswith(("scorecard_", "anomaly_", "baseline_", "pu_"))]
    return scored.drop(drop)


def evaluate_index(
    index: str,
    *,
    settings: Settings | None = None,
    freeze_check: bool = False,
    start: date = PRIMARY_START,
    end: date = PRIMARY_END,
    n_permutations: int = 10_000,
    n_bootstrap: int = 10_000,
    n_refits: int = 1_000,
    output_name: str | None = None,
) -> dict[str, object]:
    """Run the registered evaluation plus clearly separated exploratory analyses for one index."""

    settings = settings or get_settings()
    index = index.upper()
    # The freeze is checked before labels are loaded in this function.
    prereg_hash = check_or_create_freeze(settings, freeze_check=freeze_check)
    labels = load_labels(settings)
    all_features = load_feature_table(settings, index).sort("date")
    features = all_features.filter(pl.col("date").is_between(start, end), pl.col("day_type") == "expiry")
    if features.height == 0:
        raise RuntimeError(f"no expiry-day feature rows for {index} in {start}..{end}")
    scored = join_all_scores(features, labels, index=index)

    detectors: dict[str, dict[str, object]] = {}
    for name, column, group, extra in detector_columns():
        detectors[name] = {
            "score_column": column,
            "label_group": group,
            **extra,
            **_rank_block(scored, column, label_dates_for(labels, index, group), n_permutations, n_bootstrap),
        }
    payload: dict[str, object] = {
        "metadata": {
            "analysis_version": ANALYSIS_VERSION,
            "data_source": settings.data_source,
            "index": index,
            "period": {"start": start.isoformat(), "end": end.isoformat()},
            "preregistration_sha256": prereg_hash,
            "labels_are_allegations_not_findings": True,
            "selection_bias_statement": (
                "Labels are a small, biased subset of one entity's most profitable expiry days. "
                "Unlabeled days are not confirmed clean, and recall for manipulation in general is unknown."
            ),
            "public_data_limitation": (
                "Public prices, volumes and open interest cannot identify who traded. High scores are "
                "patterns consistent with allegations, never attribution."
            ),
        },
        "population": {
            "expiry_days": features.height,
            "first_expiry": str(features.get_column("date").min()),
            "last_expiry": str(features.get_column("date").max()),
            "nonexpiry_days_in_period": all_features.filter(
                pl.col("date").is_between(start, end), pl.col("day_type") == "nonexpiry"
            ).height,
            **{f"{g}_labels": len(label_dates_for(labels, index, g)) for g in STRATEGIES.values()},
        },
        "registered": {
            "detectors": detectors,
            "validity": build_validity_appendix(
                settings,
                all_features,
                scored,
                labels,
                index,
                start=start,
                end=end,
                n_permutations=n_permutations,
            ),
        },
        "exploratory": exploratory_analyses(
            scored,
            labels,
            index,
            detectors,
            all_features,
            start=start,
            end=end,
            n_permutations=n_permutations,
            n_refits=n_refits,
        ),
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(settings.results_dir / (output_name or f"evaluation_{index.lower()}.json"), payload)
    keep = ["date", "index", *[c for c in scored.columns if c.endswith(("_score", "_z", "_rank_pct"))]]
    extra_columns = [
        c for c in scored.columns if c.endswith(("_reason", "_top_features", "_missing_features"))
    ]
    scored.select(*keep, *extra_columns, "changepoint_time", "control_expiry_type").write_parquet(
        settings.results_dir / f"scores_{index.lower()}.parquet"
    )
    return payload


def run_nifty_may2025_holdout(settings: Settings | None = None) -> dict[str, object]:
    """Score the May 2025 NIFTY expiries with the fixed scorecard, which has no fitted parameters.

    Registered as "score once". Version 1.0 did that on 2026-12-03. This is a re-run on corrected
    features, so it is no longer an untouched holdout and is reported as such.
    """

    settings = settings or get_settings()
    prereg_hash = check_or_create_freeze(settings, freeze_check=True)
    start, end = date(2025, 5, 1), date(2025, 5, 31)
    dates = [d for d in label_dates_for(load_labels(settings), "NIFTY", "marking_close") if start <= d <= end]
    features = (
        load_feature_table(settings, "NIFTY")
        .filter(pl.col("date").is_between(start, end), pl.col("day_type") == "expiry")
        .sort("date")
    )
    if features.height == 0:
        raise RuntimeError("no NIFTY May 2025 expiry feature rows")
    scored = features.join(scorecard_scores(features), on=["date", "index"], how="left")
    payload: dict[str, object] = {
        "metadata": {
            "analysis_version": ANALYSIS_VERSION,
            "preregistration_sha256": prereg_hash,
            "rerun_after_bug_fixes": True,
            "labels_are_allegations_not_findings": True,
        },
        "population": {"nifty_expiry_days_may2025": scored.height, "labels": len(dates)},
        "scorecard_marking_close": _rank_block(scored, "scorecard_B_score", dates, 10_000, 10_000),
        "rows": [
            {k: (v.isoformat() if isinstance(v, date) else v) for k, v in row.items()}
            for row in scored.select("date", "scorecard_B_score", "scorecard_B_top_features").to_dicts()
        ],
    }
    atomic_write_json(settings.results_dir / "holdout_nifty_may2025.json", payload)
    return payload
