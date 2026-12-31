# Deviations from the pre-registration

[PREREGISTRATION.md](PREREGISTRATION.md) is unchanged since it was committed. This file records how
it was used, where the work departed from it, and what was added later.

## How strong is the pre-registration?

Weaker than the word suggests. From the git history, in Indian time:

| When | Event |
|---|---|
| 2 Dec 2026, 18:06 | `c9e1ebe` commits the protocol **together with the label file** |
| 3 Dec 2026, 04:59 | First evaluation; the protocol's hash is frozen |
| 3 Dec 2026, 05:05 | `5e91e2e` changes the rank formula and the classifier's prior correction, after that first run |
| 3 Dec 2026, 05:16 | The public GitHub repository is created, about 17 minutes after the freeze |

- The labels are public dates from a July 2025 order. They were known when the features were designed,
  so the features may have been shaped by them.
- No independent party holds a timestamp from before the first run. The commit times are self-reported.
- The output of the 04:59 run was not kept. The effect of the 05:05 changes cannot be shown.

It is best described as a **frozen analysis plan**, not an independently registered study.

## Not done as registered

| Registered | What happened |
|---|---|
| Validate estimated index weights against factsheets | Not done |
| Use the official closing index value for settlement | The 15:29 bar close is used; no official series was collected |
| Event controls: GDP releases, major constituent results | Not collected. RBI policy and Union Budget dates are used |
| AUROC described as a lower bound | Reported as "AUROC vs unlabeled". The lower-bound argument needs labels chosen at random, and these were chosen for high profit |
| Score the May 2025 NIFTY days once | Done once in version 1.0. Version 1.1 re-scored them after bug fixes, so they are no longer untouched |
| Tier 2 features (A6, A7, B6) | Never run; the unused code is removed |

## Bugs fixed in version 1.1

Version 1.0 outputs are kept in [`results/v1/`](../results/v1/). Every fix has a test in
[`tests/`](../tests/). [CHANGES_SINCE_V1.md](CHANGES_SINCE_V1.md) shows
the headline metrics before and after.

| Bug in version 1.0 | Fix |
|---|---|
| Injection power used a cut-off set on the same 30 quiet days it was tested on, tested one feature rather than the detectors, and used 21% false positives over all days while reporting 5% | Full detector chain, one cut-off set on all expiry days |
| Injected quantity was treated as a share of daily volume when it was a share of the window | Converted with the window's share of turnover |
| Cross-index placebo reported "available" with no matching dates | Fails openly without matching dates; NIFTY data for 2022-24 downloaded so that it can run |
| Non-expiry placebo counted ties as wins, and most scores are zero | Mid-rank percentiles |
| Confound check silently used 68 of 103 days because one unpriced stock erased the market return | Unpriced stocks are dropped from the average; unused rows are listed |
| Most registered controls were left out of the confound regression | All collected controls enter |
| The confound regression also controlled for the day's high-low range, which is not a registered control and is itself one of the baselines. For that baseline the residuals were pure rounding noise, so its result was meaningless and differed between Windows and Linux. Version 1.1 first kept this error; the Linux CI run exposed it | Only registered controls enter. A score that the controls reproduce exactly is reported as unavailable |
| Weight estimates depended on which days had been processed before | Exact solver without a starting point |
| Short evening and test sessions were treated as the previous or next trading day | Only sessions with at least half their bars count |
| One approximate set of RBI dates was repeated for three years | Dates taken from the RBI schedules |
| Recall@k broke ties by calendar order | Expected value under random tie-breaking |
| Read errors were treated as "no data" | They now stop the run |
| The frozen hash covered Windows line endings, so a clean clone reported the plan as edited and stopped | The check hashes the same text with fixed line endings; the plan and recorded hash are unchanged |
| Changepoint sensitivity was registered but never run | Run |

## Added after the results were known (exploratory)

- Holm correction across the registered detectors and baselines.
- Circular-shift and label-window permutation tests, which respect the clustering of labels in time.
- Out-of-fold classifier scores for every day, with a permutation test that refits the model.
- Bootstrap interval for each detector's difference from the absolute-return baseline.
- Confound regression with the day's high-low range added, as in version 1.0. It is kept because removing
  that control strengthens the absolute-return baseline.
- Flagged-day counts with Benjamini-Hochberg correction.
- Injection with random direction and timing on every expiry day.
- Scorecard threshold sensitivity, and the comparison before and after 3 July 2025.
