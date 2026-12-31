from __future__ import annotations

import shutil
from datetime import date, timedelta

import numpy as np
import polars as pl

from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.run import evaluate_index, load_labels


def test_evaluate_index_end_to_end_on_synthetic_feature_table(tmp_path):
    (tmp_path / 'data' / 'labels').mkdir(parents=True)
    (tmp_path / 'docs').mkdir(parents=True)
    shutil.copy('data/labels/sebi_js_interim_order.csv', tmp_path / 'data' / 'labels' / 'sebi_js_interim_order.csv')
    shutil.copy('docs/PREREGISTRATION.md', tmp_path / 'docs' / 'PREREGISTRATION.md')
    settings = Settings(project_root=tmp_path)
    labels = load_labels(settings).filter(pl.col('index') == 'BANKNIFTY')
    label_dates = labels.filter(pl.col('strategy') == 'intraday').get_column('date').to_list()[:2]
    fillers = []
    day = date(2023, 1, 4)
    while len(fillers) < 18:
        if day not in label_dates:
            fillers.append(day)
        day += timedelta(days=7)
    dates = label_dates + fillers
    rng = np.random.default_rng(42)
    rows = []
    for i, day in enumerate(dates):
        row = {
            'date': day,
            'index': 'BANKNIFTY',
            'day_type': 'expiry',
            'index_day_return': float(rng.normal()),
            'total_constituent_turnover': float(rng.random()),
            'index_intraday_range': float(rng.random()),
            'overnight_gap': float(rng.normal(scale=0.001)),
            'market_day_return': float(rng.normal(scale=0.001)),
            'india_vix_level': 12.0 + float(rng.normal()),
            'control_event_flags': '',
            'control_rebalance_day': False,
            'control_expiry_type': 'weekly',
            'control_days_since_expiry_rule_change': None,
            'changepoint_time': '12:00:00',
            'india_vix_change': float(rng.normal(scale=0.1)),
        }
        for feature in ['A1', 'A2', 'A3', 'A4', 'A5', 'A8', 'B1_60', 'B1_30', 'B2', 'B3', 'B4', 'B5', 'B7']:
            shift = 2.5 if i < 2 and feature.startswith('A') else 0.0
            row[feature] = float(rng.normal())
            row[f'{feature}_z'] = float(rng.normal() + shift)
        rows.append(row)
    feature_dir = tmp_path / 'data' / 'features' / 'index=BANKNIFTY'
    feature_dir.mkdir(parents=True)
    pl.DataFrame(rows).write_parquet(feature_dir / 'features.parquet')

    payload = evaluate_index(
        'BANKNIFTY',
        settings=settings,
        freeze_check=True,
        n_permutations=50,
        n_bootstrap=50,
        n_refits=5,
    )
    assert (tmp_path / 'results' / 'evaluation_banknifty.json').exists()
    assert (tmp_path / 'results' / 'scores_banknifty.parquet').exists()
    assert payload['registered']['detectors']['scorecard_intraday']['n_labels'] == 2
    assert payload['registered']['detectors']['scorecard_intraday']['mean_rank_pct'] > 0.5
    placebo = payload['registered']['validity']['scorecard_intraday']['cross_index_placebo']
    assert placebo['available'] is False
