"""Pre-registered sensitivity runs over baseline and changepoint construction choices."""

from __future__ import annotations

from datetime import time

import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.scorecard import scorecard_scores
from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict
from expiry_sentinel.evaluate.run import PRIMARY_END, PRIMARY_START, feature_table_path, load_labels
from expiry_sentinel.features.blocks import add_baseline_zscores
from expiry_sentinel.features.pipeline import (
    ALL_TIER1_FEATURES,
    compute_feature_table,
    finalize_a3_column,
)
from expiry_sentinel.storage import atomic_write_json


def _metric_rows(scored: pl.DataFrame, labels: pl.DataFrame, *, n_permutations: int) -> dict[str, object]:
    intraday = labels.filter(pl.col("strategy").eq("intraday")).get_column("date").to_list()
    close = labels.filter(pl.col("strategy").eq("marking_close")).get_column("date").to_list()
    result: dict[str, object] = {"rows": scored.height}
    for name, column, label_dates in (
        ("intraday", "scorecard_A_score", intraday),
        ("marking_close", "scorecard_B_score", close),
    ):
        result[name] = rank_evaluation_to_dict(
            label_metrics(
                scored.get_column("date").to_list(),
                scored.get_column(column).to_list(),
                label_dates,
                n_permutations=n_permutations,
                n_bootstrap=1_000,
            )
        )
    return result


def _score_feature_frame(df: pl.DataFrame, labels: pl.DataFrame, *, n_permutations: int) -> dict[str, object]:
    scoped = df.filter(pl.col("date").ge(PRIMARY_START), pl.col("date").le(PRIMARY_END))
    expiry = scoped.filter(pl.col("day_type").eq("expiry")) if scoped.height and "day_type" in scoped.columns else scoped
    if expiry.height == 0:
        return {"available": False, "reason": "no expiry feature rows"}
    scored = expiry.join(scorecard_scores(expiry), on=["date", "index"], how="left")
    return {"available": True, **_metric_rows(scored, labels, n_permutations=n_permutations)}


def baseline_window_sensitivity(
    index: str,
    *,
    settings: Settings | None = None,
    windows: tuple[int, ...] = (10, 20, 40),
    n_permutations: int = 2_000,
) -> dict[str, object]:
    """Recompute z-score baselines from the stored raw feature table.

    This is exact for the baseline-window sensitivity and avoids re-reading minute data: raw features are
    point-in-time quantities, while A3 and robust z-scores are recomputed from the stored per-symbol
    turnover/weight columns. Labels are used only to evaluate ranks and, in the declared sensitivity, to
    exclude labeled days from baselines.
    """

    settings = settings or get_settings()
    labels = load_labels(settings).filter(pl.col("index").eq(index.upper()))
    all_label_dates = set(labels.get_column("date").to_list())
    path = feature_table_path(settings, index)
    rows: list[dict[str, object]] = []
    if not path.exists():
        rows.append({"available": False, "reason": f"missing feature table {path}"})
    else:
        base = pl.read_parquet(path)
        for window in windows:
            for exclude_labeled in (False, True):
                row_dicts = base.to_dicts()
                finalize_a3_column(row_dicts, baseline_window=window)
                row_dicts = add_baseline_zscores(
                    row_dicts,
                    ALL_TIER1_FEATURES,
                    baseline_window=window,
                    exclude_dates=all_label_dates if exclude_labeled else None,
                )
                df = pl.DataFrame(row_dicts, infer_schema_length=len(row_dicts))
                result = _score_feature_frame(df, labels, n_permutations=n_permutations)
                rows.append(
                    {
                        "baseline_window": window,
                        "exclude_labeled_from_baseline": exclude_labeled,
                        **result,
                    }
                )
    payload: dict[str, object] = {
        "index": index.upper(),
        "period": {"start": PRIMARY_START.isoformat(), "end": PRIMARY_END.isoformat()},
        "method": "stored raw features with recomputed trailing robust baselines",
        "rows": rows,
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(settings.results_dir / f"sensitivity_{index.lower()}_baselines.json", payload)
    return payload


def changepoint_window_sensitivity(
    index: str,
    *,
    settings: Settings | None = None,
    n_permutations: int = 2_000,
) -> dict[str, object]:
    """Run the pre-registered changepoint search-window +/-30-minute sensitivity.

    Only expiry rows are materialized in these sensitivity runs. That is sufficient because detector
    baselines are same-day-type and the primary ranking population contains expiry days only.
    """

    settings = settings or get_settings()
    labels = load_labels(settings).filter(pl.col("index").eq(index.upper()))
    variants = [
        ("base", time(10, 30), time(13, 30)),
        ("widened_start_minus30_end_plus30", time(10, 0), time(14, 0)),
        ("narrowed_start_plus30_end_minus30", time(11, 0), time(13, 0)),
    ]
    rows: list[dict[str, object]] = []
    for name, start_time, end_time in variants:
        df = compute_feature_table(
            index.upper(),
            PRIMARY_START,
            PRIMARY_END,
            settings=settings,
            include_nonexpiry=False,
            changepoint_search_start=start_time,
            changepoint_search_end=end_time,
        )
        result = _score_feature_frame(df, labels, n_permutations=n_permutations)
        rows.append(
            {
                "variant": name,
                "search_start": start_time.isoformat(),
                "search_end": end_time.isoformat(),
                **result,
            }
        )
    payload: dict[str, object] = {
        "index": index.upper(),
        "period": {"start": PRIMARY_START.isoformat(), "end": PRIMARY_END.isoformat()},
        "rows": rows,
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(settings.results_dir / f"sensitivity_{index.lower()}_changepoint.json", payload)
    return payload
