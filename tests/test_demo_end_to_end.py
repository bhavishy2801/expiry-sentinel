"""The real pipeline on synthetic raw data with a known answer."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from expiry_sentinel.config import Settings
from expiry_sentinel.simulate.demo import run_demo


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    return run_demo(root, repo_root=Path.cwd(), workers=2), Settings(project_root=root)


def test_planted_reversals_are_recovered_and_the_naive_baseline_misses_them(demo):
    recovery = demo[0]["planted_day_recovery"]
    assert recovery["scorecard_intraday"]["mean_rank_pct"] > 0.75
    assert recovery["scorecard_intraday"]["permutation_p"] < 0.01
    assert recovery["baseline_abs_return_intraday"]["mean_rank_pct"] < 0.7


def test_demo_output_is_labeled_synthetic(demo):
    assert "SYNTHETIC" in demo[0]["data_source"]


def test_injection_uses_one_false_positive_rate_for_every_statistic(demo):
    rows = pl.read_json(demo[1].results_dir / "injection_banknifty.json").get_column("rows")[0].to_list()
    assert {r["statistic"] for r in rows} >= {"scorecard", "anomaly", "baseline_abs_return"}
    assert max(r["false_positive_rate"] for r in rows) <= 0.05
