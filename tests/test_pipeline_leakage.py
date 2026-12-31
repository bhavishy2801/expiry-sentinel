from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from expiry_sentinel.clean.bars import session_minutes
from expiry_sentinel.config import Settings
from expiry_sentinel.features import pipeline as pipeline_mod
from expiry_sentinel.features.pipeline import compute_feature_table
from expiry_sentinel.storage import write_parquet_partition


def _weekdays(start: date, n: int) -> list[date]:
    out = []
    day = start
    while len(out) < n:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _write_symbol(root, dataset: str, symbol: str, days, seed: int, price: float):
    rng = np.random.default_rng(seed)
    rows = []
    close = price
    for day in days:
        rets = rng.normal(0.0, 0.0003, len(session_minutes(day)))
        for ts, ret in zip(session_minutes(day), rets, strict=True):
            close *= float(np.exp(ret))
            rows.append({
                'timestamp': ts,
                'open': close,
                'high': close * 1.0002,
                'low': close * 0.9998,
                'close': close,
                'volume': 1000.0 + float(rng.random() * 100.0),
                'open_interest': 0.0,
                'instrument_key': symbol,
                'symbol': symbol,
            })
    by_month = {}
    for row in rows:
        by_month.setdefault((row['timestamp'].year, row['timestamp'].month), []).append(row)
    for (year, month), month_rows in by_month.items():
        write_parquet_partition(
            pl.DataFrame(month_rows), root / dataset,
            {'symbol': symbol, 'year': year, 'month': f'{month:02d}'},
        )


@pytest.fixture
def synthetic_pipeline_project(tmp_path, monkeypatch):
    settings = Settings(project_root=tmp_path)
    days = _weekdays(date(2024, 1, 1), 24)
    root = tmp_path / 'data' / 'raw' / 'upstox' / 'minute'
    for i, symbol in enumerate(['T0', 'T1', 'T2', 'M0', 'M1', 'M2', 'M3']):
        _write_symbol(root, 'cash', symbol, days, 100 + i, 100.0 + i * 10)
    for i, symbol in enumerate(['BANKNIFTY', 'NIFTY', 'INDIAVIX']):
        _write_symbol(root, 'index', symbol, days, 200 + i, 1000.0 + i * 100)

    def members(key: str):
        symbols = ['T0', 'T1', 'T2'] if key == 'NIFTYBANK' else ['M0', 'M1', 'M2', 'M3']
        return [SimpleNamespace(symbol=s, current_symbol=s) for s in symbols]

    monkeypatch.setattr(pipeline_mod, 'union_members', lambda key, start, end, settings=None: members(key))
    monkeypatch.setattr(pipeline_mod, 'members_on', lambda key, day, settings=None: members(key))
    return settings, days


def test_as_of_truncation_leaves_prior_day_features_unchanged(synthetic_pipeline_project):
    settings, days = synthetic_pipeline_project
    start, end = days[10], days[20]
    full = compute_feature_table(
        'BANKNIFTY', start, end, settings=settings, baseline_window=5, min_baseline_periods=1
    )
    truncated = compute_feature_table(
        'BANKNIFTY', start, end, settings=settings, baseline_window=5, min_baseline_periods=1,
        as_of=days[19],
    )
    assert full.height > 0
    assert truncated.height > 0
    compare_through = days[18]
    f = full.filter(pl.col('date') <= compare_through).sort('date')
    t = truncated.filter(pl.col('date') <= compare_through).sort('date')
    assert f.height == t.height
    excluded = {'B4', 'B4_z'}
    for column in f.columns:
        if column in excluded:
            continue
        assert f.get_column(column).to_list() == t.get_column(column).to_list(), column


def test_declared_next_day_b4_disappears_when_next_day_is_truncated(synthetic_pipeline_project):
    settings, days = synthetic_pipeline_project
    full = compute_feature_table(
        'BANKNIFTY', days[10], days[20], settings=settings, baseline_window=5, min_baseline_periods=1
    )
    truncated = compute_feature_table(
        'BANKNIFTY', days[10], days[20], settings=settings, baseline_window=5, min_baseline_periods=1,
        as_of=days[19],
    )
    day = days[18]
    assert full.filter(pl.col('date') == day).get_column('B4').to_list()[0] is not None
    assert truncated.filter(pl.col('date') == days[19]).get_column('B4').to_list()[0] is None


def test_date_chunks_and_start_date_do_not_change_features(synthetic_pipeline_project):
    """Weights once depended on which days had been processed before (a warm-started solver)."""
    settings, days = synthetic_pipeline_project
    index_root = settings.raw_dir / 'upstox' / 'minute'
    assert index_root.exists()
    whole = pipeline_mod._raw_rows('BANKNIFTY', days[10], days[20], settings, None, True, None)
    pieces = [
        row
        for a, b in pipeline_mod.date_chunks(days[10], days[20], 3)
        for row in pipeline_mod._raw_rows('BANKNIFTY', a, b, settings, None, True, None)
    ]
    assert whole == pieces


def test_future_days_cannot_change_past_rows(synthetic_pipeline_project):
    settings, days = synthetic_pipeline_project
    before = compute_feature_table('BANKNIFTY', days[10], days[16], settings=settings, min_baseline_periods=1)
    root = settings.raw_dir / 'upstox' / 'minute'
    for path in (root / 'cash').rglob('*.parquet'):
        frame = pl.read_parquet(path)
        future = pl.col('timestamp').dt.convert_time_zone('Asia/Kolkata').dt.date() > days[17]
        frame.with_columns(pl.when(future).then(pl.col('close') * 3).otherwise(pl.col('close')).alias('close')).write_parquet(path)
    after = compute_feature_table('BANKNIFTY', days[10], days[16], settings=settings, min_baseline_periods=1)
    assert before.equals(after, null_equal=True)
