# Methods notes

This file records primary-source interpretations used by the implementation. It is descriptive, not a
generated results file.

## SEBI interim order

Primary source: Securities and Exchange Board of India, *Interim Order in the matter of Index
manipulation by Jane Street Group*, order no. WTM/AN/MRD/MRD-SEC-3/31516/2025-26, 3 July 2025,
<https://www.sebi.gov.in/sebi_data/attachdocs/jul-2025/1751584518593.pdf>.

The order is an ex-parte interim order. It states prima facie allegations; it is not a final adjudicated
finding. This project therefore uses “alleged” everywhere.

### Label-table verification

Table 44 appears on pages 94–95 of the order. Direct extraction gives the following structure:

- row 1, 31/08/2023: “Intra-day Index Manipulation”;
- rows 2–4 inherit the merged intra-day cell;
- row 5, 04/10/2023: “Extended marking the close”;
- row 6, 18/10/2023: “Intra-day Index Manipulation”;
- rows 7–12 inherit the merged intra-day cell;
- row 13, 08/05/2024: “Extended marking the close”;
- rows 14–17 are grouped by the intra-day text and surrounding count;
- row 18, 10/07/2024: “Extended marking the close”;
- rows 19–21 are the three May 2025 NIFTY days.

The merged-cell ambiguities are resolved by internal counts in the order:

- paragraph 15.56 says the intraday strategy was used on 15 BANKNIFTY days;
- paragraph 16.35 says extended marking the close was used on three BANKNIFTY days;
- paragraphs 17.28–17.29 say the same extended-marking-the-close pattern was observed on three NIFTY
  option expiry days in May 2025.

Thus rows 16–17 are intraday and rows 19–21 are marking_close. The order states at paragraph 24 that
the three BANKNIFTY close dates are 4 October 2023, 8 May 2024 and 10 July 2024. The CSV in
`data/labels/sebi_js_interim_order.csv` follows that reading. Weekday labels are derived, not needed
for analysis.

### Selection bias in labels

Section 14 of the order explains that profit/loss mapping was used to select days for detailed review.
Paragraph 16.36 explicitly warns that the examination was limited to select high-profit expiry days and
that other days or strategies may merit investigation. Labels are therefore neither random nor a clean
negative/positive partition.

## Settlement-price rule

The project uses the rule in SEBI's master-circular chapter on exchange-traded derivatives:

- Clause 1.1.9, page 7 of the December 2024 chapter PDF: the settlement price is the closing price of
  the underlying index on expiry, and that closing price is based on the last-half-hour VWAP of the
  constituents of the underlying index.
- Clause 2.1.9, page 37: the settlement price for index options is the same as for index futures under
  clause 1.1.9.

Source: SEBI, *Chapter 5: Exchange Traded Derivatives* (master-circular extraction, December 2024),
<https://www.sebi.gov.in/sebi_data/commondocs/dec-2024/RE_Chapter%205%20-%20Exchange%20Traded%20Derivatives%20FINAL_1_p.pdf>.
The same formulation appears in earlier SEBI master circulars, so it applies to the 2023–2025 study
period. NSE Clearing circulars use equivalent wording. The implementation does **not** use the official
closing value. It uses the close of the 15:29 bar, because no official closing series was collected. Only
feature B5 depends on it.

## Point-in-time membership

Membership comes from the MIT-licensed `marketcalls/india-index-pit-universe` reconstruction, which is
itself built from official change announcements and archived official lists. It is not an official feed.
Intervals are half-open: a stock is a member from its start date up to, but not including, its end date.
Placeholder `DUMMY...` listings that NSE adds during demergers are skipped because they never trade.

For BANKNIFTY, two relevant verified changes
are Bank of Baroda replacing RBL Bank effective 31 March 2022 and Canara Bank replacing Bandhan Bank
effective 30 September 2024. In December 2025 the index expanded from 12 to 14 names with Union Bank
and Yes Bank added; this is outside the primary evaluation period but matters for later ingestion.

## Index weights

Daily weights are not public, so they are estimated: least squares of five-minute index returns on member
returns over the previous 20 trading days, with weights non-negative and summing to one. The problem is
solved exactly with non-negative least squares, so the answer does not depend on a starting point or on
which days were processed first. Estimates were not checked against published factsheet weights.

## Ranking statistics

- **Rank percentile.** 1 is the most suspicious day and 0.5 is chance. Ties share their average rank.
- **Permutation p-value.** One-sided: how often randomly chosen days rank at least as high on average.
- **Circular-shift p-value.** Slides the alleged days through time as a block, keeping their spacing.
- **Label-window p-value.** Compares the alleged days only with expiries between the first and the last.
- **Holm correction.** Covers the three detectors and three non-random baselines on both label groups.

## Positive-unlabeled learning

Days that SEBI did not name are not known to be clean, so they are unlabeled rather than negative.

- The usual theory assumes labels are a random sample of true positives. SEBI picked high-profit days, so
  that assumption fails and no estimate of true recall is possible.
- The assumed share of true positives (2%, 5%, 10%) only shifts every score by a constant. Rankings are
  identical, so it is not a sensitivity check.
- The registered version scores alleged days out of sample but other days in sample. The exploratory
  version scores every day out of fold, by day or by calendar month. Its p-value refits the model for each
  shuffled label set, because scores trained on the true labels cannot be tested with fixed scores.

## Synthetic injection

Extra trading of `q` times the window's turnover is added to a real day. Price impact is
`0.8 * daily volatility * sqrt(q * window share of the day's turnover)`, built up linearly while trading and
halving every 60 minutes afterwards. The day then goes through the full feature, baseline and detector
chain. Each score's cut-off is the lowest value that at most 5% of the un-injected expiry days reach.

The impact law is an assumption, not an estimate. The pattern is still a simplified version of the alleged
one, so detection rates are optimistic if real activity was less regular.
