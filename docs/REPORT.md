# Expiry Sentinel report

> **Research limitation.** SEBI's order is an ex-parte interim order containing allegations, not final findings. This report describes public-data patterns **consistent with** alleged strategies. Public data cannot identify who traded; nothing here attributes unlabeled days to any party or provides investment advice.

Generated at: `2026-12-02T23:34:46.549568+00:00`  
Pre-registration SHA-256: `69fb8aa0ebb7b9b417b7f8c0c4df857236e023290278242b459b594f79efc303`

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

Population recorded in the artifact: `{"expiry_days": 103, "intraday_labels": 15, "marking_close_labels": 3}`

| detector | labels | n | mean rank pct | median rank pct | R@10 | R@20 | R@30 | AUROC LB | perm p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| anomaly_intraday | intraday | 15 | 0.518 | 0.451 | 0.133 | 0.133 | 0.400 | 0.522 | 0.3966 |
| anomaly_marking_close | marking_close | 3 | 0.422 | 0.568 | 0.000 | 0.000 | 0.000 | 0.420 | 0.6727 |
| baseline_abs_return_intraday | intraday | 15 | 0.724 | 0.782 | 0.133 | 0.400 | 0.600 | 0.762 | 0.0005 |
| baseline_abs_return_marking_close | marking_close | 3 | 0.264 | 0.170 | 0.000 | 0.000 | 0.000 | 0.257 | 0.9232 |
| baseline_random_intraday | intraday | 15 | 0.400 | 0.345 | 0.133 | 0.267 | 0.267 | 0.383 | 0.9241 |
| baseline_random_marking_close | marking_close | 3 | 0.280 | 0.189 | 0.000 | 0.000 | 0.000 | 0.273 | 0.9047 |
| baseline_range_intraday | intraday | 15 | 0.616 | 0.655 | 0.133 | 0.133 | 0.400 | 0.636 | 0.0457 |
| baseline_range_marking_close | marking_close | 3 | 0.286 | 0.277 | 0.000 | 0.000 | 0.000 | 0.280 | 0.8962 |
| baseline_turnover_intraday | intraday | 15 | 0.513 | 0.384 | 0.333 | 0.333 | 0.333 | 0.516 | 0.4363 |
| baseline_turnover_marking_close | marking_close | 3 | 0.409 | 0.426 | 0.000 | 0.000 | 0.000 | 0.406 | 0.7068 |
| pu_A_02 | intraday | 15 | 0.588 | 0.733 | 0.400 | 0.467 | 0.533 | 0.603 | 0.1088 |
| pu_A_05 | intraday | 15 | 0.588 | 0.733 | 0.400 | 0.467 | 0.533 | 0.603 | 0.1088 |
| pu_A_10 | intraday | 15 | 0.588 | 0.733 | 0.400 | 0.467 | 0.533 | 0.603 | 0.1088 |
| pu_B_02 | marking_close | 3 | 0.500 | 0.665 | 0.000 | 0.000 | 0.000 | 0.500 | 0.5043 |
| pu_B_05 | marking_close | 3 | 0.500 | 0.665 | 0.000 | 0.000 | 0.000 | 0.500 | 0.5043 |
| pu_B_10 | marking_close | 3 | 0.500 | 0.665 | 0.000 | 0.000 | 0.000 | 0.500 | 0.5043 |
| scorecard_intraday | intraday | 15 | 0.535 | 0.345 | 0.067 | 0.267 | 0.400 | 0.541 | 0.2589 |
| scorecard_marking_close | marking_close | 3 | 0.330 | 0.330 | 0.000 | 0.000 | 0.000 | 0.325 | 1.0000 |


Generated figure links:

- [scorecard_intraday_scores.html](../results/figures/scorecard_intraday_scores.html)
- [scorecard_close_scores.html](../results/figures/scorecard_close_scores.html)
- [detector mean rank summary](../results/figures/detector_mean_rank.html)
- [injection power curve](../results/figures/injection_power.html)

Stop-condition assessment: The pre-registered negative-result stop condition is met for the transparent scorecard: median label rank percentile is below 0.65 and permutation p is above 0.10.

## 7. Validity checks

The evaluation artifact records permutation tests, bootstrap intervals, AUROC as an unlabeled-negative
lower bound, and missing-label diagnostics. Machine-generated validity diagnostics:

| check | available | headline |
|---|---:|---|
| cross_index_same_date_placebo | nested | see JSON artifact |
| intraday_confound_residual | True | r_squared=0.1308 |
| intraday_nonexpiry_placebo | True | mean_labeled_percentile=0.7395 |
| marking_close_confound_residual | True | r_squared=0.0537 |
| marking_close_nonexpiry_placebo | True | mean_labeled_percentile=0.6748 |
| regime_2025_07_03 | nested | see JSON artifact |
| sensitivity_note | — | Baseline-window/changepoint sensitivity requires recomputing feature tables with alternative frozen settings; run the sensitivity CLI/workflow before interpreting the final report. |


Sensitivity summary:

| artifact | variant | intraday median rank | intraday p | close median rank | close p |
|---|---|---:|---:|---:|---:|
| sensitivity_banknifty_baselines.json | window 10 exclude=False | 0.282 | 0.3503 | 0.286 | 0.8116 |
| sensitivity_banknifty_baselines.json | window 10 exclude=True | 0.374 | 0.3228 | 0.350 | 1.0000 |
| sensitivity_banknifty_baselines.json | window 20 exclude=False | 0.345 | 0.2564 | 0.330 | 1.0000 |
| sensitivity_banknifty_baselines.json | window 20 exclude=True | 0.325 | 0.2359 | 0.325 | 1.0000 |
| sensitivity_banknifty_baselines.json | window 40 exclude=False | 0.777 | 0.1409 | 0.330 | 1.0000 |
| sensitivity_banknifty_baselines.json | window 40 exclude=True | 0.757 | 0.1064 | 0.316 | 1.0000 |


Data QA summary:

- Cash symbols reported: `121`
- Index series reported: `4`
- Feature rows: `698`
- Mean missing-minute share: `0.0021`
- Weight fallback share: `0.011`
- Beta fallback share: `0.011`


## 8. Holdout on NIFTY

Fixed scorecard only (no NIFTY/2025 fitting): labels found `3`, mean rank percentile `0.417`, median `0.250`, permutation p `1.0000`. Rows and caveats are in `results/holdout_nifty_may2025.json`.


## 9. Injection power analysis

| strategy | Q/ADV | valid | clean q95 threshold | power |
|---|---:|---:|---:|---:|
| A | 0.01 | 30 | 0.793 | 0.133 |
| A | 0.02 | 30 | 0.793 | 0.133 |
| A | 0.05 | 30 | 0.793 | 0.233 |
| A | 0.10 | 30 | 0.793 | 0.233 |
| A | 0.20 | 30 | 0.793 | 0.333 |
| A | 0.30 | 30 | 0.793 | 0.467 |
| B | 0.01 | 30 | 0.504 | 0.033 |
| B | 0.02 | 30 | 0.504 | 0.033 |
| B | 0.05 | 30 | 0.504 | 0.133 |
| B | 0.10 | 30 | 0.504 | 0.200 |
| B | 0.20 | 30 | 0.504 | 0.367 |
| B | 0.30 | 30 | 0.504 | 0.467 |


## 10. Regime study

Regime distribution comparisons are computed by `expiry_sentinel.evaluate.validity` when a full scored
sample exists. In this run the post-order minute-data ingestion was incomplete, so the 3 July 2025
regime comparison is unavailable rather than evidence either way.

## 11. What this does not show

- It does not prove or disprove the allegations.
- It does not identify who traded on any labeled or unlabeled day.
- It does not estimate recall for manipulation in general because labels are a biased high-profit subset.
- It is not a trading signal, compliance determination or investment advice.

Labels are a small, biased subset of one entity's most profitable expiry days. Unlabeled days are not confirmed clean, and recall for manipulation in general is unknown.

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
