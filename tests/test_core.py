from __future__ import annotations

import csv
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from expiry_sentinel.clean.bars import session_minutes
from expiry_sentinel.detect.scorecard import scorecard_scores
from expiry_sentinel.evaluate.metrics import label_metrics
from expiry_sentinel.features.blocks import add_baseline_zscores, find_changepoint, robust_z
from expiry_sentinel.features.strategy_a import compute_strategy_a_raw
from expiry_sentinel.features.strategy_b import compute_strategy_b_raw, strike_crossing_share
from expiry_sentinel.ingest.bhavcopy import normalize_cash_bhavcopy, normalize_fo_bhavcopy
from expiry_sentinel.simulate.inject import (
    InjectionSpec,
    inject_day,
    injection_feature_value,
    make_synthetic_day,
)


def test_labels_csv_shape_and_strategies():
    with open('data/labels/sebi_js_interim_order.csv', newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 21
    assert set(rows[0]) == {'date', 'index', 'strategy', 'source_table'}
    assert sum(r['index'] == 'BANKNIFTY' for r in rows) == 18
    assert sum(r['index'] == 'NIFTY' for r in rows) == 3
    assert sum(r['strategy'] == 'intraday' for r in rows) == 15
    assert sum(r['strategy'] == 'marking_close' for r in rows) == 6


def test_changepoint_finds_known_inverted_v():
    times = session_minutes(date(2024, 1, 2))
    cumulative = np.r_[np.linspace(0, 0.01, 150), np.linspace(0.01, -0.005, 225)]
    residual = np.diff(np.r_[0.0, cumulative])
    cp = find_changepoint(residual, times)
    assert cp.opposite_sign
    assert cp.time.hour == 11
    assert cp.time.minute == 44
    assert cp.pre_residual > 0
    assert cp.post_residual < 0


def test_robust_z_uses_only_trailing_rows():
    rows = []
    start = date(2024, 1, 1)
    for i in range(12):
        rows.append({'date': start + timedelta(days=i), 'day_type': 'expiry', 'x': 1.0 + i * 0.01})
    rows[-1]['x'] = 10.0
    out = add_baseline_zscores(rows, ['x'], baseline_window=20, min_periods=8)
    assert out[-1]['x_z'] is not None
    # Mutating a future row cannot change an earlier row's z-score.
    before = out[5]['x_z']
    rows[10]['x'] = 1e9
    out2 = add_baseline_zscores(rows, ['x'], baseline_window=20, min_periods=8)
    assert out2[5]['x_z'] == before


def test_strategy_a_injection_raises_reversal_feature():
    base = make_synthetic_day(date(2024, 1, 2), seed=1)
    injected = inject_day(base, InjectionSpec(strategy='A', q_fraction=0.2, direction=1))
    base_value = injection_feature_value(base, 'A')
    injected_value = injection_feature_value(injected, 'A')
    assert injected_value is not None
    assert base_value is not None
    assert injected_value > base_value
    row = compute_strategy_a_raw(injected)
    assert row['changepoint_opposite_sign'] is True


def test_strategy_b_injection_raises_close_feature():
    base = make_synthetic_day(date(2024, 1, 2), seed=2)
    base_row = compute_strategy_b_raw(base)
    direction = 1 if base_row['close_move_residual_60'] >= 0 else -1
    weak = inject_day(base, InjectionSpec(strategy='B', q_fraction=0.01, direction=direction))
    strong = inject_day(base, InjectionSpec(strategy='B', q_fraction=0.2, direction=direction))
    assert injection_feature_value(strong, 'B') > injection_feature_value(weak, 'B')
    row = compute_strategy_b_raw(strong)
    assert row['B3'] > compute_strategy_b_raw(weak)['B3']


def test_strike_crossing_share_directional():
    oi = {95.0: 10.0, 100.0: 100.0, 101.0: 40.0, 105.0: 30.0, 110.0: 1000.0}
    # 101 and 105 are crossed upward; 110 is outside the +/-5% near-ATM denominator.
    assert strike_crossing_share(100.0, 105.0, oi) == pytest.approx(70 / 180)
    assert strike_crossing_share(100.0, 100.0, oi) == 0.0


def test_feature_scale_invariance():
    day = make_synthetic_day(date(2024, 1, 2), seed=3)
    scaled = make_synthetic_day(date(2024, 1, 2), seed=3)
    scaled.constituent_close = scaled.constituent_close * 10.0
    # Turnover scales, so scale-dependent raw turnover magnitudes differ; return-based A1 must not.
    assert compute_strategy_a_raw(day)['A1'] == pytest.approx(compute_strategy_a_raw(scaled)['A1'])


def test_no_undeclared_next_day_leakage_in_same_day_features():
    day = make_synthetic_day(date(2024, 1, 2), seed=4)
    before_a = compute_strategy_a_raw(day)
    before_b = compute_strategy_b_raw(day)
    day.next_index_level_0930 = 1.0
    day.next_market_return_0930 = 99.0
    after_a = compute_strategy_a_raw(day)
    after_b = compute_strategy_b_raw(day)
    for key in ['A1', 'A2', 'A4', 'A5', 'A8']:
        assert after_a[key] == before_a[key]
    for key in ['B1_60', 'B1_30', 'B2', 'B3', 'B5', 'B7']:
        assert after_b[key] == before_b[key]
    assert after_b['B4'] != before_b['B4']  # B4 is the declared next-day exception.


def test_label_metrics_rank_high_scores():
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(10)]
    scores = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    result = label_metrics(dates, scores, [dates[-1], dates[-2]], n_permutations=100, n_bootstrap=100)
    assert result.mean_rank_pct == pytest.approx(0.9)
    assert result.recall_at['10'] == pytest.approx(1.0)
    assert result.n_labels == 2


def test_rank_percentile_chance_mean():
    from expiry_sentinel.detect.common import descending_rank_pct

    pct = descending_rank_pct(np.arange(101, dtype=float))
    assert float(np.nanmean(pct)) == pytest.approx(0.5)
    assert pct[-1] == pytest.approx(100.5 / 101.0)


def test_scorecard_counts_frozen_threshold_hits():
    df = pl.DataFrame({
        'date': [date(2024, 1, 1)],
        'index': ['SYNTH'],
        'A1_z': [2.1], 'A2_z': [0.0], 'A3_z': [2.5], 'A4_z': [None],
        'A5_z': [-3.0], 'A8_z': [2.01],
        'B1_60_z': [2.2], 'B1_30_z': [0.0], 'B2_z': [2.3], 'B3_z': [1.0],
        'B4_z': [None], 'B5_z': [2.4], 'B7_z': [0.0],
    })
    out = scorecard_scores(df)
    row = out.row(0, named=True)
    assert row['scorecard_A_score'] == 3
    assert row['scorecard_B_score'] == 3
    assert 'not attribution' in row['scorecard_A_reason']


def test_legacy_fo_and_cash_normalizers():
    fo = pl.DataFrame({
        'INSTRUMENT': ['OPTIDX'], 'SYMBOL': ['BANKNIFTY'], 'EXPIRY_DT': ['17-Jan-2024'],
        'STRIKE_PR': [46000.0], 'OPTION_TYP': ['PE'], 'OPEN': [1.0], 'HIGH': [2.0], 'LOW': [0.5],
        'CLOSE': [1.5], 'SETTLE_PR': [1.4], 'CONTRACTS': [100.0], 'VAL_INLAKH': [2.0],
        'OPEN_INT': [300.0], 'CHG_IN_OI': [5.0], 'TIMESTAMP': ['17-JAN-2024'], '_duplicated_0': [None],
    })
    out = normalize_fo_bhavcopy(fo)
    assert out.row(0, named=True)['expiry_date'] == date(2024, 1, 17)
    assert out.row(0, named=True)['traded_value'] == 200000.0
    cm = pl.DataFrame({
        'SYMBOL': ['HDFCBANK'], 'SERIES': ['EQ'], 'OPEN': [1.0], 'HIGH': [2.0], 'LOW': [0.5],
        'CLOSE': [1.5], 'LAST': [1.4], 'PREVCLOSE': [1.3], 'TOTTRDQTY': [100.0],
        'TOTTRDVAL': [150.0], 'TIMESTAMP': ['17-JAN-2024'], 'TOTALTRADES': [10.0], 'ISIN': ['X'],
    })
    cmout = normalize_cash_bhavcopy(cm)
    assert cmout.height == 1
    assert cmout.row(0, named=True)['trade_date'] == date(2024, 1, 17)


def test_robust_z_zero_mad_missing():
    assert robust_z(2.0, [1.0] * 10) is None


def test_price_scale_invariance_property():
    from hypothesis import given
    from hypothesis import strategies as st

    @given(scale=st.floats(min_value=0.01, max_value=1000.0, allow_nan=False, allow_infinity=False))
    def check(scale):
        day = make_synthetic_day(date(2024, 1, 2), seed=9)
        scaled = make_synthetic_day(date(2024, 1, 2), seed=9)
        scaled.constituent_close = scaled.constituent_close * scale
        assert compute_strategy_a_raw(day)['A1'] == pytest.approx(compute_strategy_a_raw(scaled)['A1'])

    check()
