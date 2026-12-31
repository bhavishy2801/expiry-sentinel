# Data sources, licences and pitfalls

## Sources

| Data | Source | Access | Use |
|---|---|---|---|
| 1-minute stock OHLCV | Upstox historical candle v3 | public, no token for active cash/index instruments | minute constituent bars |
| 1-minute index OHLC | Upstox historical candle v3 | public | minute index path |
| EOD cash bhavcopy | NSE archives | public | official EOD prices/turnover, QA |
| EOD F&O bhavcopy | NSE archives | public | expiry derivation, option OI, futures turnover |
| Index membership events | NSE press releases/circulars; optional MIT-licensed reconstruction | public | point-in-time membership |
| India VIX | Upstox index candle when available | public | control |

Upstox v3 minute candles are documented as available from January 2022 and limited to one month per
request for 1–15 minute intervals. Responses are cached verbatim before parsing. NSE changed bhavcopy
formats on 8 July 2024:

- legacy F&O: `https://archives.nseindia.com/content/historical/DERIVATIVES/YYYY/MON/foDDMONYYYYbhav.csv.zip`
- modern F&O UDiFF: `https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip`
- legacy cash: `https://archives.nseindia.com/content/historical/EQUITIES/YYYY/MON/cmDDMONYYYYbhav.csv.zip`
- modern cash UDiFF: `https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv.zip`

The fetcher tries both `archives.nseindia.com` and `nsearchives.nseindia.com` where appropriate.

## Licences and redistribution

[Upstox's API usage policy](https://upstox.com/developer/api-documentation/api-usage-policy) treats sharing or
showing its market data to third parties as redistribution and does not allow it. So:

- raw bars, caches, price paths and intraday turnover are never committed;
- the repository and dashboard carry only daily statistics computed from the data: feature values,
  z-scores, ranks and turnover totals. The only market level among them is the daily India VIX close,
  which is a control variable;
- version 1.0 did publish minute-level return paths in `data/deploy/`. They are no longer tracked, but they
  remain in the git history until it is rewritten.

This is a reading of the policy, not legal advice. NSE files are also subject to NSE's terms. The
membership reconstruction is MIT-licensed.

## Known pitfalls

1. **Adjusted prices.** Upstox historical prices can be corporate-action adjusted. HDFCBANK around
   2024-01-17 is approximately half its contemporaneous price because of a later 1:1 bonus. Returns are
   used wherever possible. Rupee turnover uses consistent price-volume scaling and EOD bhavcopy QA.
2. **Index membership.** Membership and weights are not constant. Factsheets publish limited weights.
   The project estimates weights from returns and does not validate them.
3. **Expiry weekdays.** Expiry dates are derived from contract expiry fields in bhavcopy. Weekday rules
   are not used because expiry weekdays changed, holidays shifted individual expiries, and BANKNIFTY
   weeklies were discontinued in November 2024.
4. **Timestamps.** Candle timestamps are bar-open Asia/Kolkata times. 09:15 includes opening-auction
   information. The last continuous-session bar is 15:29.
5. **Missing bars.** Low-liquidity stocks can have missing minute bars. Missing volume is zero; missing
   prices are not invented except bounded forward-fill for alignment, as documented in the pre-registration.
6. **Rate limits.** Upstox documents historical-candle limits of 50 requests/second, 500/minute and
   2,000/30 minutes. The client uses conservative serialized requests, caching and retry with backoff.
7. **Delisted stocks.** Upstox has no bars for some delisted or merged companies. HDFC Ltd, a large
   NIFTY 50 member until July 2023, is the important one. It is left out of the market average until then.
   `results/data_quality.json` lists every member without bars and the expiry days affected.
8. **Special sessions.** Diwali evening sessions and short disaster-recovery Saturdays are not treated as
   trading days. Full weekend sessions, such as Budget day on 1 February 2025, are.
9. **No identity in public data.** Prices and volumes cannot identify who traded. The output is a market
   pattern score only.
