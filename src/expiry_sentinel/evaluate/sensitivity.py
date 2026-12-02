"""Pre-registered sensitivity runs over baseline construction choices."""

from __future__ import annotations

import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.scorecard import scorecard_scores
from expiry_sentinel.evaluate.metrics import label_metrics, rank_evaluation_to_dict
from expiry_sentinel.evaluate.run import PRIMARY_END, PRIMARY_START, load_labels
from expiry_sentinel.features.pipeline import compute_feature_table
from expiry_sentinel.storage import atomic_write_json


def baseline_window_sensitivity(
    index: str,
    *,
    settings: Settings | None = None,
    windows: tuple[int, ...] = (10, 20, 40),
    n_permutations: int = 2_000,
) -> dict[str, object]:
    """Recompute features and scorecard ranks for baseline windows 10/20/40.

    The changepoint search range is fixed by the frozen protocol; this artifact covers the two sensitivity
    dimensions that can be varied without changing feature code: baseline length and exclusion of labeled
    days from baselines. A result is emitted only if the needed local data already exist.
    """

    settings = settings or get_settings()
    labels = load_labels(settings).filter(pl.col("index").eq(index.upper()))
    intraday = labels.filter(pl.col("strategy").eq("intraday")).get_column("date").to_list()
    close = labels.filter(pl.col("strategy").eq("marking_close")).get_column("date").to_list()
    all_label_dates = set(labels.get_column("date").to_list())
    rows: list[dict[str, object]] = []
    for window in windows:
        for exclude_labeled in (False, True):
            df = compute_feature_table(
                index.upper(),
                PRIMARY_START,
                PRIMARY_END,
                settings=settings,
                baseline_window=window,
                exclude_baseline_dates=all_label_dates if exclude_labeled else None,
            )
            df = df.filter(pl.col("day_type").eq("expiry")) if df.height and "day_type" in df.columns else df
            if df.height == 0:
                rows.append(
                    {
                        "baseline_window": window,
                        "exclude_labeled_from_baseline": exclude_labeled,
                        "available": False,
                        "reason": "no feature rows",
                    }
                )
                continue
            scored = df.join(scorecard_scores(df), on=["date", "index"], how="left")
            result: dict[str, object] = {
                "baseline_window": window,
                "exclude_labeled_from_baseline": exclude_labeled,
                "available": True,
                "rows": scored.height,
            }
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
            rows.append(result)
    payload: dict[str, object] = {
        "index": index.upper(),
        "period": {"start": PRIMARY_START.isoformat(), "end": PRIMARY_END.isoformat()},
        "rows": rows,
        "limitations": [
            "This sensitivity artifact covers baseline length and labeled-day exclusion.",
            "The changepoint search range remains the frozen 10:30-13:30 protocol value.",
        ],
    }
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(settings.results_dir / f"sensitivity_{index.lower()}_baselines.json", payload)
    return payload
