"""Collect the published numbers into one file, `results/results.json`."""

from __future__ import annotations

import json
from typing import Any

from expiry_sentinel.config import Settings
from expiry_sentinel.storage import atomic_write_json

RANK_KEYS = (
    "n_labels",
    "n_population",
    "mean_rank_pct",
    "median_rank_pct",
    "bootstrap_ci95_mean_rank_pct",
    "permutation_p",
    "recall_at",
    "auroc_vs_unlabeled",
)


def _load(settings: Settings, name: str) -> dict[str, Any]:
    return json.loads((settings.results_dir / name).read_text(encoding="utf-8"))


def write_results(settings: Settings, *, seconds: dict[str, float] | None, workers: int) -> dict[str, Any]:
    """Every number quoted in the README, website and report comes from the file written here."""

    evaluation = _load(settings, "evaluation_banknifty.json")
    injection = _load(settings, "injection_banknifty.json")
    sensitivity = _load(settings, "sensitivity_banknifty.json")
    holdout = _load(settings, "holdout_nifty_may2025.json")
    quality = _load(settings, "data_quality.json")
    path = settings.results_dir / "results.json"
    if seconds is None:
        # A run from the committed feature tables cannot time the full pipeline; keep the last full run.
        runtime = json.loads(path.read_text(encoding="utf-8"))["runtime"]
    else:
        runtime = {"seconds_by_stage": seconds, "total_seconds": round(sum(seconds.values()), 1), "workers": workers}
    detectors = {
        name: {k: block[k] for k in RANK_KEYS} for name, block in evaluation["registered"]["detectors"].items()
    }
    spread = {}
    for name in ("scorecard_intraday", "anomaly_intraday", "scorecard_marking_close", "anomaly_marking_close"):
        means = [row[name]["mean_rank_pct"] for row in sensitivity["rows"]]
        spread[name] = {
            "settings_tried": len(means),
            "min_mean_rank_pct": min(means),
            "max_mean_rank_pct": max(means),
            "smallest_permutation_p": min(row[name]["permutation_p"] for row in sensitivity["rows"]),
        }
    payload: dict[str, Any] = {
        "analysis_version": evaluation["metadata"]["analysis_version"],
        "preregistration_sha256": evaluation["metadata"]["preregistration_sha256"],
        "command": "sentinel reproduce",
        "data": {
            **evaluation["population"],
            "minute_bars_constituents_and_market": quality["constituent_and_market_minute_bars"]["rows"],
            "minute_bars_indices": quality["index_minute_bars"]["rows"],
            "minute_bars_total": quality["constituent_and_market_minute_bars"]["rows"]
            + quality["index_minute_bars"]["rows"],
            "nse_fo_rows_scanned": quality["nse_fo_rows_scanned"],
        },
        "registered": {"detectors": detectors, "validity": evaluation["registered"]["validity"]},
        "exploratory": {
            **evaluation["exploratory"],
            "injection": injection,
            "sensitivity_range": spread,
        },
        "holdout_nifty_may2025": {
            "population": holdout["population"],
            **{k: holdout["scorecard_marking_close"][k] for k in RANK_KEYS},
        },
        "runtime": runtime,
    }
    atomic_write_json(path, payload)
    return payload
