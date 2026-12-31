"""Checks on what the repository publishes: no vendor prices, no local paths, no stale numbers."""

from __future__ import annotations

import json
import subprocess
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.run import (
    detector_columns,
    join_all_scores,
    label_dates_for,
    load_feature_table,
    load_labels,
)
from expiry_sentinel.report.build import readme_block, render_report
from expiry_sentinel.storage import sha256_text_crlf

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def tracked_files() -> list[Path]:
    listing = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False)
    if listing.returncode != 0:
        pytest.skip("not a git checkout")
    return [ROOT / name for name in listing.stdout.splitlines() if (ROOT / name).exists()]


def test_no_intraday_data_or_price_levels_are_tracked():
    price_columns = {"open", "high", "low", "close", "index_level", "level_1430", "settlement_value", "index_cumret"}
    for path in tracked_files():
        if path.suffix != ".parquet":
            continue
        frame = pl.read_parquet(path)
        assert not price_columns & set(frame.columns), path
        assert not any(isinstance(t, pl.Datetime) for t in frame.schema.values()), path
        assert frame.select("date", "index").is_duplicated().sum() == 0, path


def test_no_local_paths_in_published_text():
    for path in tracked_files():
        if path.suffix in {".json", ".md", ".py", ".yml", ".toml"} and path != Path(__file__):
            assert "Coding\\" not in path.read_text(encoding="utf-8"), path


def test_readme_and_report_match_the_results_files():
    results = load("results.json")
    assert readme_block(results) in (ROOT / "README.md").read_text(encoding="utf-8")
    report = (ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8")
    assert report == render_report(results, load("sensitivity_banknifty.json"))


def test_headline_wording_is_still_true():
    detectors = load("results.json")["registered"]["detectors"]
    for name in ("scorecard_intraday", "anomaly_intraday", "pu_A_05"):
        assert detectors[name]["permutation_p"] > 0.05
    assert detectors["baseline_abs_return_intraday"]["permutation_p"] < 0.05


def test_published_ranks_follow_from_the_committed_feature_table():
    settings = Settings(project_root=ROOT)
    labels = load_labels(settings)
    features = load_feature_table(settings, "BANKNIFTY").filter(
        pl.col("date").is_between(date(2023, 1, 1), date(2025, 3, 31)), pl.col("day_type") == "expiry"
    )
    scored = join_all_scores(features.sort("date"), labels, index="BANKNIFTY")
    published = load("results.json")["registered"]["detectors"]
    for name, column, group, _ in detector_columns():
        dates = label_dates_for(labels, "BANKNIFTY", group)
        ranks = scored.filter(pl.col("date").is_in(dates)).get_column(column.replace("_score", "_rank_pct"))
        assert ranks.mean() == pytest.approx(published[name]["mean_rank_pct"], abs=0.005), name


def test_the_frozen_plan_is_unchanged():
    assert sha256_text_crlf(ROOT / "docs" / "PREREGISTRATION.md") == load("preregistration_freeze.json")["sha256"]


def test_the_plan_hash_does_not_depend_on_line_endings(tmp_path):
    text = (ROOT / "docs" / "PREREGISTRATION.md").read_bytes().replace(b"\r\n", b"\n")
    (tmp_path / "lf.md").write_bytes(text)
    (tmp_path / "crlf.md").write_bytes(text.replace(b"\n", b"\r\n"))
    (tmp_path / "edited.md").write_bytes(text + b"x")
    frozen = load("preregistration_freeze.json")["sha256"]
    assert sha256_text_crlf(tmp_path / "lf.md") == sha256_text_crlf(tmp_path / "crlf.md") == frozen
    assert sha256_text_crlf(tmp_path / "edited.md") != frozen


def test_labels_match_the_counts_in_the_order():
    labels = pl.read_csv(ROOT / "data" / "labels" / "sebi_js_interim_order.csv", try_parse_dates=True)
    assert labels.is_duplicated().sum() == 0
    counts = {(r["index"], r["strategy"]): r["len"] for r in labels.group_by("index", "strategy").len().to_dicts()}
    assert counts == {("BANKNIFTY", "intraday"): 15, ("BANKNIFTY", "marking_close"): 3, ("NIFTY", "marking_close"): 3}
