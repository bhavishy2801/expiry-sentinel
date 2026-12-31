"""How the registered rank results move under other reasonable parameter choices.

Everything is recomputed from the stored feature table: raw features do not depend on these parameters,
and the alternative changepoint windows are stored as extra columns when the table is built.
"""

from __future__ import annotations

from datetime import date, time

import polars as pl

from expiry_sentinel.config import Settings, get_settings
from expiry_sentinel.detect.anomaly import anomaly_scores
from expiry_sentinel.detect.scorecard import scorecard_scores
from expiry_sentinel.evaluate.metrics import label_metrics
from expiry_sentinel.evaluate.run import (
    PRIMARY_END,
    PRIMARY_START,
    STRATEGIES,
    label_dates_for,
    load_feature_table,
    load_labels,
)
from expiry_sentinel.features.pipeline import CHANGEPOINT_DEPENDENT, add_trailing_features
from expiry_sentinel.storage import atomic_write_json

CHANGEPOINT_WINDOWS = {
    "wide": (time(10, 0), time(14, 0)),
    "narrow": (time(11, 0), time(13, 0)),
}


def _rescore(
    rows: list[dict[str, object]],
    labels: pl.DataFrame,
    index: str,
    *,
    n_permutations: int,
    window: int = 20,
    exclude: set[date] | None = None,
    threshold: float = 2.0,
) -> dict[str, object]:
    done = add_trailing_features(rows, baseline_window=window, exclude_dates=exclude)
    df = pl.DataFrame(done, infer_schema_length=len(done)).filter(
        pl.col("date").is_between(PRIMARY_START, PRIMARY_END), pl.col("day_type") == "expiry"
    )
    scored = df.join(scorecard_scores(df, threshold=threshold), on=["date", "index"]).join(
        anomaly_scores(df), on=["date", "index"]
    )
    out: dict[str, object] = {}
    for strategy, group in STRATEGIES.items():
        for detector in ("scorecard", "anomaly"):
            metrics = label_metrics(
                scored.get_column("date").to_list(),
                scored.get_column(f"{detector}_{strategy}_score").to_list(),
                label_dates_for(labels, index, group),
                n_permutations=n_permutations,
                n_bootstrap=0,
            )
            out[f"{detector}_{group}"] = {
                "mean_rank_pct": metrics.mean_rank_pct,
                "median_rank_pct": metrics.median_rank_pct,
                "permutation_p": metrics.permutation_p,
            }
    return out


def run_sensitivity(
    index: str = "BANKNIFTY", *, settings: Settings | None = None, n_permutations: int = 2_000
) -> dict[str, object]:
    """Registered baseline-window, label-exclusion and changepoint checks, plus exploratory thresholds."""

    settings = settings or get_settings()
    index = index.upper()
    labels = load_labels(settings)
    labeled = set(labels.filter(pl.col("index") == index).get_column("date").to_list())
    base = load_feature_table(settings, index).sort("date").to_dicts()
    rows: list[dict[str, object]] = []

    def record(kind: str, setting: str, registered: bool, **result: object) -> None:
        rows.append({"parameter": kind, "setting": setting, "registered": registered, **result})

    for window in (10, 20, 40):
        for exclude in (False, True):
            record(
                "baseline_window",
                f"{window} days, labeled days {'excluded from' if exclude else 'kept in'} baselines",
                True,
                **_rescore(
                    base,
                    labels,
                    index,
                    n_permutations=n_permutations,
                    window=window,
                    exclude=labeled if exclude else None,
                ),
            )
    for name, (start, end) in CHANGEPOINT_WINDOWS.items():
        if f"A1__{name}" not in base[0]:
            raise RuntimeError(f"feature table lacks the {name} changepoint columns; rebuild features")
        variant = [{**row, **{c: row[f"{c}__{name}"] for c in CHANGEPOINT_DEPENDENT}} for row in base]
        record(
            "changepoint_window",
            f"{start:%H:%M}-{end:%H:%M}",
            True,
            **_rescore(variant, labels, index, n_permutations=n_permutations),
        )
    for threshold in (1.5, 2.5, 3.0):
        record(
            "scorecard_threshold",
            f"z > {threshold}",
            False,
            **_rescore(base, labels, index, n_permutations=n_permutations, threshold=threshold),
        )
    payload: dict[str, object] = {"index": index, "n_permutations": n_permutations, "rows": rows}
    atomic_write_json(settings.results_dir / f"sensitivity_{index.lower()}.json", payload)
    return payload
