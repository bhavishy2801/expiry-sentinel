"""Frozen evaluation orchestration."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.anomaly import anomaly_scores
from expiry_sentinel.detect.baselines import trivial_baseline_scores
from expiry_sentinel.detect.pu import PRIORS, pu_scores
from expiry_sentinel.detect.scorecard import scorecard_scores
from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict
from expiry_sentinel.evaluate.validity import (
    confound_residual_evaluation,
    placebo_rank_summary,
    regime_distribution_test,
)
from expiry_sentinel.storage import atomic_write_json, sha256_file

PRIMARY_START = date(2023, 1, 1)
PRIMARY_END = date(2025, 3, 31)


def preregistration_hash(settings: Settings) -> str:
    return sha256_file(settings.preregistration_path)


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


def join_all_scores(df: pl.DataFrame, labels: pl.DataFrame, *, index: str, tier: int = 1) -> pl.DataFrame:
    """Compute detector and trivial-baseline score frames and join them to features."""

    joined = df
    for frame in (
        scorecard_scores(df, tier=tier),
        anomaly_scores(df, tier=tier),
        trivial_baseline_scores(df),
    ):
        joined = joined.join(frame, on=["date", "index"], how="left")
    for strategy, label in (("A", "intraday"), ("B", "marking_close")):
        label_dates = labels.filter(
            pl.col("index").eq(index.upper()), pl.col("strategy").eq(label)
        ).get_column("date").to_list()
        joined = joined.join(
            pu_scores(df, label_dates, strategy=strategy, tier=tier, priors=PRIORS),
            on=["date", "index"],
            how="left",
        )
    return joined


def _evaluate_column(
    scored: pl.DataFrame,
    score_column: str,
    label_dates: Iterable[date],
    *,
    n_permutations: int,
    n_bootstrap: int,
) -> dict[str, object]:
    if score_column not in scored.columns:
        return {"error": f"missing score column {score_column}"}
    result = label_metrics(
        scored.get_column("date").to_list(),
        scored.get_column(score_column).to_list(),
        label_dates,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
    )
    return rank_evaluation_to_dict(result)


def _nonexpiry_placebo_summary(
    all_features: pl.DataFrame,
    score_column: str,
    labeled_scores: list[float],
) -> dict[str, object]:
    """Compare labeled expiry-day scores with the non-expiry score distribution."""

    base = all_features.filter(pl.col("day_type").eq("nonexpiry")) if "day_type" in all_features.columns else all_features
    if score_column not in base.columns or base.height < 5 or not labeled_scores:
        return {"available": False, "reason": "insufficient non-expiry rows or missing score column"}
    placebo = base.get_column(score_column).to_numpy().astype(float)
    placebo = placebo[pl.Series(placebo).is_finite().to_numpy()]
    if placebo.size < 5:
        return {"available": False, "reason": "insufficient finite placebo scores"}
    percentiles = [float((placebo <= x).mean()) for x in labeled_scores]
    return {
        "available": True,
        "n_nonexpiry": int(placebo.size),
        "nonexpiry_mean": float(placebo.mean()),
        "nonexpiry_q95": float(pl.Series(placebo).quantile(0.95) or 0.0),
        "labeled_score_percentile_in_nonexpiry_distribution": percentiles,
        "mean_labeled_percentile": float(sum(percentiles) / len(percentiles)),
        "interpretation": (
            "If labeled scores are not separated from this placebo distribution, the detector may be "
            "measuring ordinary volatile trading rather than an expiry-specific footprint."
        ),
    }


def build_validity_appendix(
    settings: Settings,
    all_features: pl.DataFrame,
    scored_expiry: pl.DataFrame,
    labels: pl.DataFrame,
    index: str,
    *,
    n_permutations: int,
    placebo_features: pl.DataFrame | None = None,
) -> dict[str, object]:
    """Build machine-generated placebo, confound and regime diagnostics.

    Non-expiry placebos use the primary evaluation window even when the stored feature table extends
    into a later regime-study period. Regime comparisons intentionally use the full stored sample.
    """

    placebo_frame = placebo_features if placebo_features is not None else all_features
    placebo_scored = placebo_frame.join(scorecard_scores(placebo_frame), on=["date", "index"], how="left")

    index_labels = labels.filter(pl.col("index").eq(index.upper()))
    intraday = index_labels.filter(pl.col("strategy").eq("intraday")).get_column("date").to_list()
    close = index_labels.filter(pl.col("strategy").eq("marking_close")).get_column("date").to_list()
    validity: dict[str, object] = {}
    for strategy, column, label_dates in (
        ("intraday", "scorecard_A_score", intraday),
        ("marking_close", "scorecard_B_score", close),
    ):
        label_scores: list[float] = []
        if column in scored_expiry.columns:
            rows = scored_expiry.filter(pl.col("date").is_in(label_dates)).select(column).drop_nulls()
            label_scores = [float(x) for x in rows.get_column(column).to_list()]
        validity[f"{strategy}_nonexpiry_placebo"] = _nonexpiry_placebo_summary(placebo_scored, column, label_scores)
        validity[f"{strategy}_confound_residual"] = confound_residual_evaluation(
            scored_expiry,
            column,
            label_dates,
            control_columns=["overnight_gap", "market_day_return", "index_intraday_range", "india_vix_level", "india_vix_change"],
            n_permutations=n_permutations,
        )

    # Cross-index same-date placebo when the counterpart feature table exists.
    other = "NIFTY" if index.upper() == "BANKNIFTY" else "BANKNIFTY"
    try:
        other_features = load_feature_table(settings, other)
        other_scored = other_features.join(scorecard_scores(other_features), on=["date", "index"], how="left")
        validity["cross_index_same_date_placebo"] = {
            "comparison_index": other,
            "intraday": placebo_rank_summary(other_scored, "scorecard_A_score", intraday),
            "marking_close": placebo_rank_summary(other_scored, "scorecard_B_score", close),
        }
    except Exception as exc:
        validity["cross_index_same_date_placebo"] = {"available": False, "reason": str(exc)}

    expiry_all = all_features.filter(pl.col("day_type").eq("expiry")) if "day_type" in all_features.columns else all_features
    if expiry_all.height:
        expiry_all = expiry_all.join(scorecard_scores(expiry_all), on=["date", "index"], how="left")
        validity["regime_2025_07_03"] = {
            "intraday": regime_distribution_test(expiry_all, "scorecard_A_score", date(2025, 7, 3)),
            "marking_close": regime_distribution_test(expiry_all, "scorecard_B_score", date(2025, 7, 3)),
        }
    validity["sensitivity_note"] = (
        "Baseline-window/changepoint sensitivity requires recomputing feature tables with alternative frozen "
        "settings; run the sensitivity CLI/workflow before interpreting the final report."
    )
    return validity


def evaluate_index(
    index: str,
    *,
    settings: Settings | None = None,
    tier: int = 1,
    freeze_check: bool = False,
    start: date = PRIMARY_START,
    end: date = PRIMARY_END,
    n_permutations: int = 10_000,
    n_bootstrap: int = 10_000,
    output_name: str | None = None,
) -> dict[str, object]:
    """Run the frozen evaluation for one index and write a results JSON artifact."""

    settings = settings or get_settings()
    # The freeze is established before labels are loaded in this function.
    prereg_hash = check_or_create_freeze(settings, freeze_check=freeze_check)
    labels = load_labels(settings)
    all_features = load_feature_table(settings, index)
    features = all_features.filter(
        pl.col("date").ge(start),
        pl.col("date").le(end),
        pl.col("day_type").eq("expiry"),
    ).sort("date")
    if features.height == 0:
        raise RuntimeError(f"no expiry-day feature rows for {index} in {start}..{end}")
    scored = join_all_scores(features, labels, index=index.upper(), tier=tier)

    index_labels = labels.filter(pl.col("index").eq(index.upper()))
    intraday_labels = index_labels.filter(pl.col("strategy").eq("intraday")).get_column("date").to_list()
    close_labels = index_labels.filter(pl.col("strategy").eq("marking_close")).get_column("date").to_list()

    detectors: dict[str, object] = {}
    for name, column, label_dates, label_group in [
        ("scorecard_intraday", "scorecard_A_score", intraday_labels, "intraday"),
        ("scorecard_marking_close", "scorecard_B_score", close_labels, "marking_close"),
        ("anomaly_intraday", "anomaly_A_score", intraday_labels, "intraday"),
        ("anomaly_marking_close", "anomaly_B_score", close_labels, "marking_close"),
    ]:
        detectors[name] = {
            "score_column": column,
            "label_group": label_group,
            **_evaluate_column(
                scored,
                column,
                label_dates,
                n_permutations=n_permutations,
                n_bootstrap=n_bootstrap,
            ),
        }
    for strategy, label_dates, group in (
        ("A", intraday_labels, "intraday"),
        ("B", close_labels, "marking_close"),
    ):
        for prior in PRIORS:
            column = f"pu_{strategy}_{int(prior * 100):02d}_score"
            detectors[f"pu_{strategy}_{int(prior * 100):02d}"] = {
                "score_column": column,
                "label_group": group,
                "assumed_prior": prior,
                **_evaluate_column(
                    scored,
                    column,
                    label_dates,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                ),
            }
    for base in ("baseline_random", "baseline_abs_return", "baseline_turnover", "baseline_range"):
        for group, label_dates in (("intraday", intraday_labels), ("marking_close", close_labels)):
            detectors[f"{base}_{group}"] = {
                "score_column": f"{base}_score",
                "label_group": group,
                **_evaluate_column(
                    scored,
                    f"{base}_score",
                    label_dates,
                    n_permutations=n_permutations,
                    n_bootstrap=n_bootstrap,
                ),
            }

    generated_at = datetime.now(UTC).isoformat()
    payload: dict[str, object] = {
        "metadata": {
            "generated_at": generated_at,
            "index": index.upper(),
            "tier": tier,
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
            "intraday_labels": len(intraday_labels),
            "marking_close_labels": len(close_labels),
        },
        "detectors": detectors,
        "validity": build_validity_appendix(
            settings,
            all_features,
            scored,
            labels,
            index.upper(),
            n_permutations=n_permutations,
            placebo_features=all_features.filter(
                pl.col("date").ge(start),
                pl.col("date").le(end),
            ),
        ),
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    name = output_name or f"tier{tier}_{index.lower()}.json"
    atomic_write_json(settings.results_dir / name, payload)
    scored.write_parquet(settings.results_dir / f"tier{tier}_{index.lower()}_scored.parquet")
    return payload


def run_nifty_may2025_holdout(settings: Settings | None = None) -> dict[str, object]:
    """Score the three NIFTY May 2025 labels once with the fixed transparent scorecard.

    The primary BANKNIFTY artifact must already exist. Only the rule scorecard is transferred because it
    has no fitted parameters or thresholds estimated from data; anomaly/PU models are not refit on the
    out-of-time NIFTY population in this Tier-1 implementation.
    """

    settings = settings or get_settings()
    primary = settings.results_dir / "tier1_banknifty.json"
    if not primary.exists():
        raise RuntimeError("run the primary frozen BANKNIFTY evaluation before the holdout")
    prereg_hash = check_or_create_freeze(settings, freeze_check=True)
    labels = load_labels(settings).filter(
        pl.col("index").eq("NIFTY"),
        pl.col("strategy").eq("marking_close"),
        pl.col("date").ge(date(2025, 5, 1)),
        pl.col("date").le(date(2025, 5, 31)),
    )
    label_dates = labels.get_column("date").to_list()
    features = load_feature_table(settings, "NIFTY").filter(
        pl.col("date").ge(date(2025, 5, 1)),
        pl.col("date").le(date(2025, 5, 31)),
        pl.col("day_type").eq("expiry"),
    ).sort("date")
    if features.height == 0:
        raise RuntimeError("no NIFTY May 2025 expiry feature rows")
    scored = features.join(scorecard_scores(features, tier=1), on=["date", "index"], how="left")
    result = label_metrics(
        scored.get_column("date").to_list(),
        scored.get_column("scorecard_B_score").to_list(),
        label_dates,
        n_permutations=10_000,
        n_bootstrap=10_000,
    )
    rows = []
    for row in scored.select("date", "scorecard_B_score", "scorecard_B_reason").iter_rows(named=True):
        rows.append({k: (v.isoformat() if isinstance(v, date) else v) for k, v in row.items()})
    payload: dict[str, object] = {
        "metadata": {
            "generated_at": datetime.now(UTC).isoformat(),
            "preregistration_sha256": prereg_hash,
            "scored_once_after_primary": True,
            "detector_scope": "fixed transparent scorecard only; no model is fitted or thresholded on NIFTY/2025 data",
            "labels_are_allegations_not_findings": True,
        },
        "population": {"nifty_expiry_days_may2025": scored.height, "labels": len(label_dates)},
        "scorecard_marking_close": rank_evaluation_to_dict(result),
        "rows": rows,
    }
    atomic_write_json(settings.results_dir / "holdout_nifty_may2025.json", payload)
    return payload
