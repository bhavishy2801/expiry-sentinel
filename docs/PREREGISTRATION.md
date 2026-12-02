# Expiry Sentinel pre-registration

**Status:** frozen before the first evaluation run  
**Version:** 1.0  
**Date:** 2026-12-02  
**Scope:** public-data surveillance research; no trading signal or investment advice

This document is the analysis pre-registration. It is committed before the label file is loaded by
evaluation code. Every results file records the SHA-256 hash of this file. If this file changes after
the first frozen evaluation, `sentinel evaluate --freeze-check` must refuse to run until the change is
explicitly acknowledged as a new analysis version.

## 1. Scientific protocol

1. The order is an ex-parte interim order. All output uses the words **alleged** and **pattern
   consistent with**. No output attributes an unlabeled high-score day to any person or entity.
2. The tested hypothesis is narrow: the alleged activity, if it occurred, leaves a detectable
   footprint in public prices, volumes and end-of-day open interest.
3. Labels are positive-unlabeled and selected from one entity's most profitable days. Unlabeled
   expiry days are not confirmed clean. A negative result is valid and must not be tuned away.
4. There is no deep learning and no model with more than eight features.
5. The primary index and period are BANKNIFTY expiry days from 2023-01-01 through 2025-03-31.
   NIFTY May 2025 is an out-of-index, out-of-time holdout scored once at the end.
6. Non-expiry days are placebos. Every trading day may be ingested, but only expiry days enter the
   primary ranking population.

## 2. Time, bars and leakage rules

- Times are Asia/Kolkata bar-open times. The regular continuous session is represented by one-minute
  bars 09:15 through 15:29 inclusive; the 09:15 bar can include the opening auction print.
- Returns for minute `t` use close-to-close log returns. The first intraday close-to-close return is
  zero for intraday path construction. Overnight quantities are defined separately.
- Missing price bars are not fabricated. For return alignment, the last available same-day close may be
  carried forward for a maximum of three consecutive missing minutes; volume in missing bars is zero.
  A day with more than 10% missing constituent bar-minutes is flagged, not silently repaired.
- Features for day `D` may use information up to and including the close of `D`. The only exception is
  **B4**, which is explicitly allowed to use the next trading day through 09:30. Every implementation
  must pass an `as_of` truncation/leakage test.
- Baselines never use the current day or any future day.

## 3. Baseline robust z-scores

For a quantity `x` on day `D`, the baseline is the same quantity on the previous 20 trading days of
the same day type for the same index (expiry days for expiry-day features; non-expiry days for placebo
features), strictly before `D`.

```
z(x) = (x - median(baseline)) / (1.4826 * MAD(baseline))
```

At least eight baseline observations are required; otherwise the z-score is missing. If MAD is zero,
the implementation uses the median absolute non-zero deviation; if still zero, the z-score is missing.
The primary run does not remove labeled days from baselines because labels are not public information;
the sensitivity run repeats all outputs with labeled days excluded from baselines. Baseline-window
sensitivities are 10, 20 and 40 days.

## 4. Common definitions

Let `i` index constituents, `t` one-minute bars, `I` the target index, and `M` the market portfolio.

1. **Index weights.** Constituent weights are estimated point-in-time by constrained least squares of
   trailing 5-minute target-index returns on constituent returns over the previous 20 trading days,
   with weights non-negative and summing to one. If estimation fails or explains under 70% variance,
   equal weights over the point-in-time membership are used and a fallback flag is set. Estimated
   weights are validated against published factsheet top-10 weights where available.
2. **Market portfolio.** For BANKNIFTY, `M` is the estimated-weight portfolio of NIFTY 50 members
   excluding BANKNIFTY members. For NIFTY, `M` is the estimated-weight portfolio of NIFTY Next 50
   members. Returns are weighted averages of available constituent one-minute returns.
3. **Trailing beta.** `beta_D` is the slope of target-index 5-minute returns on market 5-minute returns
   over the previous 20 trading days. It is clamped to [0, 3]. If fewer than eight days are available,
   beta is one and a fallback flag is set.
4. **Residual return.** `e_t = r^I_t - beta_D r^M_t` in log-return units.
5. **Residual volatility.** `sigma_D = sqrt(sum_t e_t^2)` over the regular session. If zero, the row is
   invalid.
6. **Rupee turnover.** `turnover_i,t = volume_i,t * typical_price_i,t`, where the typical price is the
   bar close unless corporate-action metadata shows inconsistent adjustment, in which case the
   documented corporate-action adjustment is applied. Features use ratios and z-scores, so a constant
   price-scale adjustment does not affect them.
7. **Bulk signed flow.** Let `dp_i,t` be the close-to-close price change and `s_i` the standard
   deviation of non-zero same-day close-to-close price changes (with a minimum tick-scale floor). Bulk
   signed rupee flow is

   ```
   bvc_i,t = turnover_i,t * (2 * Phi(dp_i,t / s_i) - 1)
   flow_t = sum_i w_i,D * bvc_i,t
   ```

   where `Phi` is the standard normal distribution function and `w_i,D` is the target-index weight.
8. **Changepoint.** Let `E_c = sum_{t <= c} e_t` and `E_T` the full-day cumulative residual. Search
   bar-open times 10:30 through 13:30. Choose the changepoint maximizing
   `|E_c| + |E_T - E_c|` among candidates with `E_c * (E_T - E_c) < 0`. If no opposite-sign candidate
   exists, choose the maximum of `|E_c| + |E_T - E_c|` and set `changepoint_opposite_sign=false`.
   The split is data-driven; no patch time is hardcoded.

All detector-facing features are oriented so that larger positive values are more consistent with the
alleged pattern. Unless a feature is explicitly bounded or signed, the detector-facing value is the
baseline robust z-score of the raw quantity.

## 5. Strategy A feature definitions: alleged intraday reversal

Let `pre` be minutes through the changepoint and `post` be minutes after it. Let
`P = E_c` and `Q = E_T - E_c`.

| ID | Tier | Raw definition | Detector value |
|---|---:|---|---|
| A1 | 1 | `-P * Q / sigma_D^2`; positive when the post-changepoint residual reverses the pre-changepoint residual | robust z |
| A2 | 1 | weight-averaged constituent rupee turnover in `pre` divided by the day's weight-averaged constituent turnover | robust z |
| A3 | 1 | for each constituent, positive excess pre-turnover over the median same-window pre-turnover of baseline days; share of total positive excess in the top-three index-weight names; zero if no excess | robust z |
| A4 | 1 | `-F_pre * F_post / (G_pre * G_post)`, where `F` is bulk signed rupee flow and `G` is gross weight-averaged rupee turnover in the same window; positive when signed flow flips | robust z |
| A5 | 1 | `-sign(overnight_gap + first_15min_market_return) * P / sigma_D`; positive when the index residual moves against broad-market information in `pre` | robust z |
| A6 | 2 | mean put-call-parity implied forward minus index future in `pre`, plus sign-consistent mean reversion in `post` | robust z |
| A7 | 2 | pre-changepoint stock-futures-to-cash turnover ratio in constituents, relative to the same ratio baseline | robust z |
| A8 | 1 | expiry-day index-option notional turnover proxy divided by constituent cash plus index/stock futures turnover. The proxy is option units traded times index close; because a constant delta multiplier cancels in robust z-scores, it is a delta-equivalent proxy rather than a true delta measure | robust z |

Tier-1 strategy A uses exactly six detector features: A1, A2, A3, A4, A5 and A8.

## 6. Strategy B feature definitions: alleged extended marking the close

The last hour is 14:30 through 15:29 bar-open; the last half hour is 15:00 through 15:29 bar-open.
`settle` is the official closing index value when available, otherwise the 15:29 bar close.

| ID | Tier | Raw definition | Detector value |
|---|---:|---|---|
| B1_60 | 1 | `abs(sum e_t over last 60 minutes) / sigma_D` | robust z |
| B1_30 | 1 | `abs(sum e_t over last 30 minutes) / sigma_D` | robust z |
| B2 | 1 | weight-averaged constituent rupee turnover in the last 60 minutes divided by full-day turnover | robust z |
| B3 | 1 | `abs(sum e_t) / sum(abs(e_t))` over the last 60 minutes; zero if the denominator is zero | robust z |
| B4 | 1 | `-sign(R_close) * R_next / sigma_D`, where `R_close` is the residual return from 14:30 to close and `R_next` is the residual return from day `D` close to next trading day 09:30 | robust z |
| B5 | 1 | previous-end-of-day open interest at strikes strictly between the 14:30 index level and settlement value divided by total previous-end-of-day call-plus-put open interest within +/-5% of the 14:30 level; uses the direction of the close move | robust z |
| B6 | 2 | index-futures plus constituent stock-futures turnover share in the last 60 minutes, abnormality relative to baseline | robust z |
| B7 | 1 | last-60-minute turnover share divided by the 09:30-to-14:29 turnover share, where both shares are of full-day turnover | robust z |

Tier-1 strategy B uses exactly seven detector features: B1_60, B1_30, B2, B3, B4, B5 and B7.
B1_60 and B1_30 are separate features because the alleged pattern intensifies after 15:00.

## 7. Controls recorded, not detector features

The following are recorded for every day but are not score inputs:

- overnight index gap;
- broad-market day return;
- India VIX level and one-day change when available;
- scheduled event flags (GDP, RBI policy, Union budget, major constituent results) from a manually
  reviewed event calendar;
- index-rebalance indicator from point-in-time membership events;
- weekly/monthly expiry type derived strictly from bhavcopy contract expiry fields;
- days since the last expiry-rule change in a manually curated rule-change table.

## 8. Detectors

### 8.1 Rule scorecard

For each strategy, a pre-registered Tier-1 feature contributes one point when its robust z-score is
strictly greater than `+2.0`. Missing features contribute zero points and are counted in
`missing_feature_count`. There is no fitting. Tier-2 features are added only in the Tier-2 variant.

### 8.2 Unsupervised anomaly rank

Use only the detector-facing z-scores. Clip negative values at zero because large movement in the
non-predicted direction is not evidence for the directional footprint. Within each index and strategy,
fit scikit-learn `MinCovDet` with default support fraction to the non-missing rows, using median
imputation fitted on the same unlabeled ranking population. Score is the robust Mahalanobis distance
of the clipped feature vector. Labels are not used.

### 8.3 Positive-unlabeled classifier

Use at most eight features per strategy. Fit L2-regularized logistic regression (`C=1.0`,
`class_weight=None`) with labeled days as positive and all other expiry days as unlabeled negatives.
This naive conditional model is then prior-corrected in the standard PU manner for assumed true class
priors of 2%, 5% and 10%. Evaluate by leave-one-label-out: each labeled day is scored by a model that
did not train on it. Report all three priors and do not select one post hoc.

### 8.4 Trivial baselines

Report the same ranking metrics for: random scores (fixed seed 20260703), absolute daily index return,
total constituent turnover z-score, and intraday high-low range. If the research detectors do not beat
these baselines, the report must say so plainly.

## 9. Evaluation

### 9.1 Ranking population and metrics

The primary population is every BANKNIFTY index-option expiry day from 2023-01-01 through 2025-03-31
whose expiry status is derived from the F&O bhavcopy. Metrics are computed separately for the 15
alleged intraday days and the three alleged BANKNIFTY marking-close days, and pooled when explicitly
stated.

- Rank percentile: descending score rank divided so the highest score has percentile near 1.0 and
  chance expectation is 0.5. Ties use average ranks.
- Mean and median rank percentile of labeled days.
- Recall@10, recall@20 and recall@30: fraction of labeled days in the top-k ranked expiry days.
- AUROC treating unlabeled days as negative, explicitly described as a lower bound under PU labeling.
- Permutation p-value: 10,000 uniform shuffles of the same number of label dates among expiry days,
  comparing observed mean rank percentile. Seed 20260703.
- Bootstrap 95% percentile confidence intervals over labeled days with 10,000 resamples, seed 20260703.

### 9.2 Mandatory validity checks

1. **Holdout:** no fitting, thresholding or model selection on NIFTY or post-March-2025 data. Score
   the three May 2025 NIFTY days once, after the primary evaluation.
2. **Placebo:** repeat scoring on non-expiry days and on NIFTY for BANKNIFTY label dates. High ranks
   there indicate a broad-volatility detector rather than an expiry-specific footprint.
3. **Confounds:** regress detector scores on the section-7 controls using OLS with heteroskedasticity-
   robust covariance; re-rank residual scores and report whether labels remain high.
4. **Selection-bias statement:** every report must state that labels are a biased subset of one
   entity's profitable expiry days and recall for manipulation in general is unknown.
5. **Synthetic injection:** select low-score expiry days, inject artificial manipulation footprints
   using square-root impact `impact = Y * sigma * sqrt(Q / ADV)` with `Y=0.8` and partial impact decay
   of 50% per hour after trading stops. Sweep Q from 1%, 2%, 5%, 10%, 20% to 30% of window turnover.
   Report detection power versus Q. This power curve does not depend on labels.
6. **Freeze:** record this file's SHA-256 hash in every results artifact.
7. **Sensitivity:** baseline windows 10/20/40; changepoint search start/end +/-30 minutes; baselines
   including versus excluding labeled days.

### 9.3 Stop conditions

If the first frozen Tier-1 evaluation has median label rank percentile below 0.65 and permutation
p-value above 0.10, the negative result is written up before any Tier-2 work. If Tier-2 data cannot be
obtained, the final report completes at Tier 1 and says so prominently.

## 10. Output semantics

Daily output includes `score_A`, `score_B`, `rank_pct` per detector, the top contributing features and
a plain-language reason string. A high score means only: “public data on this day showed a stronger
than usual pattern consistent with the alleged footprint.” It does not mean manipulation occurred,
does not identify a trader, and is not a compliance or investment conclusion.
