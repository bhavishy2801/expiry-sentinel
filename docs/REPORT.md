# Expiry Sentinel report

> **Research limitation.** SEBI's order is an ex-parte interim order containing allegations, not final findings. This report describes public-data patterns **consistent with** alleged strategies. Public data cannot identify who traded; nothing here attributes unlabeled days to any party or provides investment advice.

Generated at: `2026-12-02T15:19:22.576196+00:00`  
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

Population recorded in the artifact: `{}`

No frozen evaluation artifact is available yet. Run `sentinel evaluate --freeze-check`.


Stop-condition assessment: Not yet evaluable because the frozen Tier-1 evaluation has not run.

## 7. Validity checks

The evaluation artifact records permutation tests, bootstrap intervals, AUROC as an unlabeled-negative
lower bound, and missing-label diagnostics. Machine-generated validity diagnostics:

No validity appendix is available yet.


Data QA summary:

No `results/data_qa.json` artifact is available yet. Run `sentinel qa`.


## 8. Holdout on NIFTY

The out-of-index, out-of-time NIFTY holdout has not been scored yet. It must be scored once only after the primary BANKNIFTY evaluation.


## 9. Injection power analysis

No synthetic-injection artifact is available yet. Run `sentinel inject`.


## 10. Regime study

Regime distribution comparisons are computed by `expiry_sentinel.evaluate.validity` when a full scored
sample exists. No hand-entered regime result is included here.

## 11. What this does not show

- It does not prove or disprove the allegations.
- It does not identify who traded on any labeled or unlabeled day.
- It does not estimate recall for manipulation in general because labels are a biased high-profit subset.
- It is not a trading signal, compliance determination or investment advice.

Labels are a biased positive-unlabeled sample.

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
