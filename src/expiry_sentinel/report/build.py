"""Generate the paper-style report exclusively from machine-produced artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from expiry_sentinel.config import Settings
from expiry_sentinel.report.figures import build_report_figures
from expiry_sentinel.storage import sha256_file

BANNER = (
    "> **Research limitation.** SEBI's order is an ex-parte interim order containing allegations, not "
    "final findings. This report describes public-data patterns **consistent with** alleged strategies. "
    "Public data cannot identify who traded; nothing here attributes unlabeled days to any party or "
    "provides investment advice.\n"
)


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _fmt(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    try:
        return f"{float(str(value)):.{digits}f}"
    except Exception:
        return str(value)


def _detector_table(payload: dict | None) -> str:
    if not payload:
        return "No frozen evaluation artifact is available yet. Run `sentinel evaluate --freeze-check`.\n"
    rows = [
        "| detector | labels | n | mean rank pct | median rank pct | R@10 | R@20 | R@30 | AUROC LB | perm p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in sorted(payload.get("detectors", {}).items()):
        recall = result.get("recall_at", {})
        rows.append(
            "| {name} | {group} | {n} | {mean} | {median} | {r10} | {r20} | {r30} | {auc} | {p} |".format(
                name=name,
                group=result.get("label_group", "—"),
                n=result.get("n_labels", "—"),
                mean=_fmt(result.get("mean_rank_pct")),
                median=_fmt(result.get("median_rank_pct")),
                r10=_fmt(recall.get("10")),
                r20=_fmt(recall.get("20")),
                r30=_fmt(recall.get("30")),
                auc=_fmt(result.get("auroc_unlabeled_negative_lower_bound")),
                p=_fmt(result.get("permutation_p"), 4),
            )
        )
    return "\n".join(rows) + "\n"


def _injection_section(settings: Settings) -> str:
    rows: list[str] = []
    for path in sorted(settings.results_dir.glob("injection_?_power.json")):
        payload = _load_json(path)
        if not payload:
            continue
        for row in payload.get("rows", []):
            rows.append(
                f"| {row.get('strategy')} | {_fmt(row.get('q_fraction'), 2)} | {row.get('valid', '—')} "
                f"| {_fmt(row.get('clean_threshold_q95'), 3)} | {_fmt(row.get('power'), 3)} |"
            )
    if not rows:
        return "No synthetic-injection artifact is available yet. Run `sentinel inject`.\n"
    return (
        "| strategy | Q/ADV | valid | clean q95 threshold | power |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(rows)
        + "\n"
    )


def _validity_table(payload: dict | None) -> str:
    if not payload or "validity" not in payload:
        return "No validity appendix is available yet." + chr(10)
    validity = payload.get("validity", {})
    rows = ["| check | available | headline |", "|---|---:|---|"]
    for name, value in sorted(validity.items()):
        if not isinstance(value, dict):
            rows.append(f"| {name} | — | {value} |")
            continue
        available = value.get("available", "nested")
        headline_parts = []
        for key in ("mean_labeled_percentile", "median_rank_pct", "p_value", "r_squared", "reason"):
            if key in value and value.get(key) is not None:
                headline_parts.append(f"{key}={_fmt(value.get(key), 4)}")
        if not headline_parts and "residual_label_metrics" in value and isinstance(value["residual_label_metrics"], dict):
            metric = value["residual_label_metrics"]
            headline_parts.append(f"residual median rank={_fmt(metric.get('median_rank_pct'))}")
        rows.append(f"| {name} | {available} | {'; '.join(headline_parts) or 'see JSON artifact'} |")
    return chr(10).join(rows) + chr(10)


def _sensitivity_section(settings: Settings) -> str:
    rows: list[str] = []
    for path in sorted(settings.results_dir.glob("sensitivity_banknifty_*.json")):
        payload = _load_json(path)
        if not payload:
            continue
        for row in payload.get("rows", []):
            if not isinstance(row, dict) or row.get("available") is False:
                continue
            intraday = row.get("intraday", {}) if isinstance(row.get("intraday"), dict) else {}
            close = row.get("marking_close", {}) if isinstance(row.get("marking_close"), dict) else {}
            label = row.get("variant") or f"window {row.get('baseline_window')} exclude={row.get('exclude_labeled_from_baseline')}"
            rows.append(
                f"| {path.name} | {label} | {_fmt(intraday.get('median_rank_pct'))} "
                f"| {_fmt(intraday.get('permutation_p'), 4)} | {_fmt(close.get('median_rank_pct'))} "
                f"| {_fmt(close.get('permutation_p'), 4)} |"
            )
    if not rows:
        return "No sensitivity artifact is available yet. Run `sentinel sensitivity`." + chr(10)
    header = (
        "| artifact | variant | intraday median rank | intraday p | close median rank | close p |" + chr(10)
        + "|---|---|---:|---:|---:|---:|" + chr(10)
    )
    return header + chr(10).join(rows) + chr(10)


def _qa_section(settings: Settings) -> str:
    payload = _load_json(settings.results_dir / "data_qa.json")
    if not payload:
        return "No `results/data_qa.json` artifact is available yet. Run `sentinel qa`." + chr(10)
    feature = payload.get("feature_table", {}) if isinstance(payload.get("feature_table"), dict) else {}
    cash = payload.get("cash_minute_bars", [])
    index_rows = payload.get("index_minute_bars", [])
    lines = [
        f"- Cash symbols reported: `{len(cash) if isinstance(cash, list) else 0}`",
        f"- Index series reported: `{len(index_rows) if isinstance(index_rows, list) else 0}`",
        f"- Feature rows: `{feature.get('rows', '—')}`",
        f"- Mean missing-minute share: `{_fmt(feature.get('mean_missing_share'), 4)}`",
        f"- Weight fallback share: `{_fmt(feature.get('weight_fallback_share'), 3)}`",
        f"- Beta fallback share: `{_fmt(feature.get('beta_fallback_share'), 3)}`",
    ]
    return chr(10).join(lines) + chr(10)


def build_report(settings: Settings) -> Path:
    """Render `docs/REPORT.md`; returns its path."""

    tier1 = _load_json(settings.results_dir / "tier1_banknifty.json")
    holdout = _load_json(settings.results_dir / "holdout_nifty_may2025.json")
    prereg_hash = sha256_file(settings.preregistration_path)
    generated = datetime.now(UTC).isoformat()
    metadata = tier1.get("metadata", {}) if tier1 else {}
    population = tier1.get("population", {}) if tier1 else {}
    stop_note = "Not yet evaluable because the frozen Tier-1 evaluation has not run."
    if tier1:
        primary = tier1.get("detectors", {}).get("scorecard_intraday", {})
        median = primary.get("median_rank_pct")
        pval = primary.get("permutation_p")
        if median is not None and pval is not None and median < 0.65 and pval > 0.10:
            stop_note = (
                "The pre-registered negative-result stop condition is met for the transparent scorecard: "
                "median label rank percentile is below 0.65 and permutation p is above 0.10."
            )
        else:
            stop_note = (
                "The pre-registered negative-result stop condition is not met for the transparent scorecard."
            )

    if holdout:
        metric = holdout.get("scorecard_marking_close", {}) if isinstance(holdout.get("scorecard_marking_close"), dict) else {}
        holdout_section = (
            f"Fixed scorecard only (no NIFTY/2025 fitting): labels found `{metric.get('n_labels', '—')}`, "
            f"mean rank percentile `{_fmt(metric.get('mean_rank_pct'))}`, median `{_fmt(metric.get('median_rank_pct'))}`, "
            f"permutation p `{_fmt(metric.get('permutation_p'), 4)}`. Rows and caveats are in "
            "`results/holdout_nifty_may2025.json`." + chr(10)
        )
    else:
        holdout_section = (
            "The out-of-index, out-of-time NIFTY holdout has not been scored yet. It must be scored once only "
            "after the primary BANKNIFTY evaluation." + chr(10)
        )

    figure_links = build_report_figures(settings, tier1)
    figure_section = chr(10).join("- " + x for x in figure_links) if figure_links else "No result figures are available yet."
    validity_table = _validity_table(tier1)
    sensitivity_summary = _sensitivity_section(settings)
    qa_summary = _qa_section(settings)

    content = f"""# Expiry Sentinel report

{BANNER}
Generated at: `{generated}`  
Pre-registration SHA-256: `{prereg_hash}`

## 1. Question and why it matters

Can a detector that sees only public one-minute prices/volumes and end-of-day derivatives data rank the
expiry days named in SEBI's 3 July 2025 interim order near the top of all expiry days? This is a narrow
question about market footprints. It is not a question about who traded, and a negative answer is valid.

## 2. What the order alleges

The interim order describes two alleged patterns: intraday index manipulation through a two-patch
support-then-reversal pattern, and extended marking the close through concentrated end-of-day trading.
The labels and page references are documented in `docs/METHODS.md`. The order remains an interim order;
all references here are allegations.

## 3. Data and limits

Tier 1 uses public Upstox one-minute candles for active cash/index instruments and public NSE cash/F&O
bhavcopy. Expiry dates are derived from contract expiry fields, never weekday rules. Known data limits:
corporate-action adjustment, estimated weights, missing minute bars, schema changes in July 2024, and the
absence of trader identity in public data. Tier-2 expired-contract features are optional and separately
reported.

## 4. Features and mechanism

The exact frozen feature definitions are in `docs/PREREGISTRATION.md`. Strategy A features measure
residual inverted-V/V movement, abnormal pre-changepoint turnover, heavyweight concentration, signed-flow
flips, market-unexplained support and expiry-option turnover. Strategy B features measure abnormal late
residual movement, late turnover share, directionality, next-day reversal, strike crossing and
quiet-then-loud turnover.

## 5. Detectors

The report compares a transparent rule scorecard, a positive-direction robust Mahalanobis anomaly score,
a small positive-unlabeled logistic model, and trivial baselines. No detector identifies a trader.

## 6. Results on BANKNIFTY

Population recorded in the artifact: `{json.dumps(population, sort_keys=True)}`

{_detector_table(tier1)}

Generated figure links:

{figure_section}

Stop-condition assessment: {stop_note}

## 7. Validity checks

The evaluation artifact records permutation tests, bootstrap intervals, AUROC as an unlabeled-negative
lower bound, and missing-label diagnostics. Machine-generated validity diagnostics:

{validity_table}

Sensitivity summary:

{sensitivity_summary}

Data QA summary:

{qa_summary}

## 8. Holdout on NIFTY

{holdout_section}

## 9. Injection power analysis

{_injection_section(settings)}

## 10. Regime study

Regime distribution comparisons are computed by `expiry_sentinel.evaluate.validity` when a full scored
sample exists. In this run the post-order minute-data ingestion was incomplete, so the 3 July 2025
regime comparison is unavailable rather than evidence either way.

## 11. What this does not show

- It does not prove or disprove the allegations.
- It does not identify who traded on any labeled or unlabeled day.
- It does not estimate recall for manipulation in general because labels are a biased high-profit subset.
- It is not a trading signal, compliance determination or investment advice.

{metadata.get('selection_bias_statement', 'Labels are a biased positive-unlabeled sample.')}

## 12. Reproduction

```bash
python -m pip install -e '.[dev]'
sentinel ingest --index BANKNIFTY --from 2022-01-01 --to 2026-11-30
sentinel features --index BANKNIFTY
sentinel evaluate --freeze-check
sentinel inject --strategy A --q 0.1 --n 200
sentinel report
```

Every numeric result table in this file is rendered from JSON/parquet artifacts by `sentinel report`.
"""
    path = settings.project_root / "docs" / "REPORT.md"
    path.write_text(content, encoding="utf-8", newline="\n")
    return path
