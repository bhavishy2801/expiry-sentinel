"""One test per bug found in the version 1.0 audit (see docs/DEVIATIONS.md)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.metrics import label_metrics
from expiry_sentinel.evaluate.validity import (
    confound_residual_evaluation,
    cross_index_placebo,
    nonexpiry_placebo,
)
from expiry_sentinel.features.blocks import constrained_weight_estimate
from expiry_sentinel.features.controls import event_calendar
from expiry_sentinel.features.pipeline import regular_trading_days, weighted_day_return
from expiry_sentinel.ingest import bhavcopy
from expiry_sentinel.ingest.index_meta import members_on, union_members
from expiry_sentinel.ingest.local import load_minute_bars
from expiry_sentinel.simulate.inject import (
    InjectionSpec,
    daily_volatility,
    design_specs,
    inject_day,
    low_score_days,
    make_synthetic_day,
)

DAYS = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]


def test_market_return_survives_a_constituent_without_prices():
    first = np.array([100.0, np.nan, 50.0])
    last = np.array([110.0, np.nan, 50.0])
    assert weighted_day_return(first, last, np.array([0.5, 0.2, 0.3])) == pytest.approx(0.5 * np.log(1.1) / 0.8)
    assert weighted_day_return(first[1:2], last[1:2], np.array([1.0])) is None


def test_weights_are_exact_nonnegative_and_sum_to_one():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-3, (1500, 6))
    true = np.array([0.4, 0.3, 0.15, 0.1, 0.05, 0.0])
    result = constrained_weight_estimate(x, x @ true + rng.normal(0, 1e-5, 1500))
    assert result.weights == pytest.approx(true, abs=2e-3)
    assert result.weights.min() >= 0
    assert result.weights.sum() == pytest.approx(1.0)
    # First-order optimality on the simplex: active weights share one gradient, none could improve.
    y = x @ true
    result = constrained_weight_estimate(x, y + 0.3 * x[:, 5])
    gradient = x.T @ (x @ result.weights - y - 0.3 * x[:, 5])
    active = result.weights > 1e-9
    assert np.ptp(gradient[active]) < 1e-9
    assert (gradient[~active] >= gradient[active].mean() - 1e-9).all()


def test_short_special_sessions_are_not_trading_days():
    ist = ZoneInfo("Asia/Kolkata")

    def bars(day: date, hour: int, n: int) -> list[datetime]:
        return [datetime(day.year, day.month, day.day, hour, 15, tzinfo=ist) + timedelta(minutes=i) for i in range(n)]

    stamps = bars(date(2023, 11, 10), 9, 375) + bars(date(2023, 11, 12), 18, 60) + bars(date(2024, 3, 2), 9, 45)
    stamps += bars(date(2024, 3, 4), 9, 374)
    assert regular_trading_days(pl.DataFrame({"timestamp": stamps})) == [date(2023, 11, 10), date(2024, 3, 4)]


def test_placebo_percentile_is_half_when_everything_is_tied():
    result = nonexpiry_placebo(np.zeros(50), np.zeros(5))
    assert result["mean_labeled_percentile"] == pytest.approx(0.5)


def test_cross_index_placebo_is_unavailable_without_matching_dates():
    other = pl.DataFrame({"date": DAYS[30:], "s": np.arange(30.0)})
    result = cross_index_placebo(other, "s", DAYS[:30], DAYS[:3], n_permutations=10)
    assert result["available"] is False
    assert "0 of 3" in str(result["reason"])


def test_confound_check_reports_rows_it_cannot_use():
    rng = np.random.default_rng(1)
    n = len(DAYS)
    market = rng.normal(size=n).tolist()
    market[4] = float("nan")
    df = pl.DataFrame(
        {
            "date": DAYS,
            "score": rng.normal(size=n),
            "overnight_gap": rng.normal(size=n),
            "market_day_return": market,
            "index_intraday_range": rng.random(n),
            "india_vix_level": rng.normal(15, 1, n),
            "india_vix_change": rng.normal(size=n),
            "control_event_flags": ["rbi_policy" if i % 9 == 0 else "" for i in range(n)],
            "control_rebalance_day": [False] * n,
            "control_expiry_type": ["monthly" if i % 4 == 0 else "weekly" for i in range(n)],
            "control_days_since_expiry_rule_change": [None if i < 20 else i for i in range(n)],
        }
    )
    result = confound_residual_evaluation(df, "score", DAYS[10:14], n_permutations=10)
    assert result["n_used"] == n - 1
    assert result["dates_dropped_for_missing_controls"] == [DAYS[4].isoformat()]
    assert {"scheduled_event", "monthly_expiry", "log_days_since_rule_change"} <= set(result["controls"])
    assert result["controls_dropped_as_constant"] == ["rebalance_day"]
    # The high-low range is a baseline score, not a registered control. Regressing it on itself leaves
    # rounding noise, which once ranked differently on Windows and Linux.
    assert "index_intraday_range" not in result["controls"]
    itself = confound_residual_evaluation(
        df, "index_intraday_range", DAYS[10:14], n_permutations=10, extra_controls=["index_intraday_range"]
    )
    assert itself == {"available": False, "reason": "the controls reproduce this score exactly"}


def test_recall_does_not_depend_on_calendar_order_of_ties():
    scores = np.r_[np.zeros(50), np.ones(10)]
    early = label_metrics(DAYS, scores, DAYS[:5], n_permutations=0, n_bootstrap=0)
    late = label_metrics(DAYS, scores, DAYS[45:50], n_permutations=0, n_bootstrap=0)
    assert early.recall_at == late.recall_at
    assert early.recall_at["10"] == 0.0
    assert early.recall_at["20"] == pytest.approx(10 / 50)


def test_corrupt_data_raises_but_missing_data_is_empty(tmp_path):
    assert load_minute_bars(tmp_path, dataset="cash").height == 0
    (tmp_path / "cash").mkdir()
    (tmp_path / "cash" / "part.parquet").write_bytes(b"not parquet")
    with pytest.raises(pl.exceptions.PolarsError):
        load_minute_bars(tmp_path, dataset="cash")


def test_policy_dates_are_real_dates_not_one_calendar_repeated():
    policy = [d for d, names in event_calendar().items() if "rbi_policy" in names]
    by_year = {y: {(d.month, d.day) for d in policy if d.year == y} for y in (2023, 2024)}
    assert date(2023, 10, 6) in policy
    assert date(2024, 10, 9) in policy
    assert by_year[2023] != by_year[2024]


def test_membership_is_half_open_and_skips_placeholder_listings(tmp_path):
    folder = tmp_path / "data" / "cache" / "reference" / "pit_universe"
    folder.mkdir(parents=True)
    rows = "symbol_at_entry,current_symbol,company,start,end\nOLD,OLD,x,2020-01-01,2024-01-10\n"
    rows += "NEW,NEW,x,2024-01-10,\nDUMMYCO,DUMMYCO,x,2024-01-01,2024-01-20\n"
    for key in ("NIFTYBANK", "NIFTY50", "NIFTYNEXT50"):
        (folder / f"broad__intervals__{key}.csv").write_text(rows, encoding="utf-8")
    (folder / "symbol_map.csv").write_text("symbol,current_or_last_symbol,isin,first_traded,last_traded\n", encoding="utf-8")
    settings = Settings(project_root=tmp_path)
    assert [m.symbol for m in members_on("NIFTY50", date(2024, 1, 9), settings=settings)] == ["OLD"]
    assert [m.symbol for m in members_on("NIFTY50", date(2024, 1, 10), settings=settings)] == ["NEW"]
    both = union_members("NIFTY50", date(2024, 1, 1), date(2024, 1, 31), settings=settings)
    assert [m.symbol for m in both] == ["NEW", "OLD"]


def test_weekend_sessions_are_fetched_when_named(tmp_path, monkeypatch):
    asked: list[date] = []

    class Client:
        def __init__(self, settings: Settings) -> None:
            self.settings = settings

        def cache_path(self, day: date, segment: str):
            return tmp_path / "none"

        def read_csv(self, day: date, segment: str, refresh: bool = False):
            asked.append(day)
            raise bhavcopy.BhavcopyNotAvailable(str(day))

    monkeypatch.setattr(bhavcopy, "BhavcopyClient", Client)
    saturday = date(2025, 2, 1)
    bhavcopy.ingest_bhavcopies(
        date(2025, 1, 31), date(2025, 2, 3), settings=Settings(project_root=tmp_path), segments=("fo",), extra_days=[saturday]
    )
    assert sorted(asked) == [date(2025, 1, 31), saturday, date(2025, 2, 3)]


def test_injection_scales_quantity_by_the_window_and_leaves_the_original_alone():
    base = make_synthetic_day(DAYS[0], seed=5)
    close = base.index_close.copy()
    injected, log_impact = inject_day(base, InjectionSpec("B", 0.25))
    share = base.constituent_close[-60:] * base.constituent_volume[-60:]
    share = (share @ base.constituent_weights).sum() / (
        (base.constituent_close * base.constituent_volume) @ base.constituent_weights
    ).sum()
    assert log_impact[-1] == pytest.approx(0.8 * daily_volatility(close) * np.sqrt(0.25 * share))
    assert injected.settlement_value == pytest.approx(injected.index_close[-1])
    assert (base.index_close == close).all()


def test_low_score_selection_does_not_follow_the_calendar():
    scored = pl.DataFrame({"date": DAYS, "scorecard_A_score": np.zeros(60)})
    chosen = low_score_days(scored, "A", 30)
    assert chosen == low_score_days(scored, "A", 30)
    assert chosen != set(DAYS[:30])


def test_randomized_injections_vary_direction_and_split():
    specs = [s for d in DAYS for name, s in design_specs("A", d, low_score=False) if name == "randomized"]
    assert {s.direction for s in specs} == {-1, 1}
    assert len({s.split_minute for s in specs}) > 50


def test_worker_processes_are_spawned_on_every_platform():
    # Forking a process that has already started polars threads can deadlock on Linux.
    from expiry_sentinel.parallel import worker_pool

    with worker_pool(2) as pool:
        assert pool._mp_context.get_start_method() == "spawn"


def test_rebuild_check_ignores_float_noise_but_not_real_changes():
    from scripts.compare_rebuild import differences

    old = {"p": 0.09, "rows": [1, None, "x"]}
    assert differences(old, {"p": 0.09 + 1e-13, "rows": [1, None, "x"]})[0] == []
    assert len(differences(old, {"p": 0.091, "rows": [1, 2, "x", 3]})[0]) == 3
