# Data sources, licences and pitfalls

## Sources

| Data | Source | Access | Use |
|---|---|---|---|
| 1-minute stock OHLCV | Upstox historical candle v3 | public, no token for active cash/index instruments | minute constituent bars |
| 1-minute index OHLC | Upstox historical candle v3 | public | minute index path |
| Expired F&O minute candles | Upstox expired instruments | token plus paid plan; optional Tier 2 | A6, A7, B6 |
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

Downloaded market data are not committed. `data/raw`, `data/clean`, `data/features` and caches are
gitignored and rebuilt by scripts. Small labels and manually authored reference metadata are committed.
Market data remain subject to exchange/vendor terms. The optional point-in-time membership reconstruction
used by the ingestion adapter is MIT-licensed input; official NSE press releases remain the primary
evidence for changes.

## Known pitfalls

1. **Adjusted prices.** Upstox historical prices can be corporate-action adjusted. HDFCBANK around
   2024-01-17 is approximately half its contemporaneous price because of a later 1:1 bonus. Returns are
   used wherever possible. Rupee turnover uses consistent price-volume scaling and EOD bhavcopy QA.
2. **Index membership.** Membership and weights are not constant. Factsheets publish limited weights.
   The project estimates weights from returns and validates them where possible.
3. **Expiry weekdays.** Expiry dates are derived from contract expiry fields in bhavcopy. Weekday rules
   are not used because expiry weekdays changed, holidays shifted individual expiries, and BANKNIFTY
   weeklies were discontinued in November 2024.
4. **Timestamps.** Candle timestamps are bar-open Asia/Kolkata times. 09:15 includes opening-auction
   information. The last continuous-session bar is 15:29.
5. **Missing bars.** Low-liquidity stocks can have missing minute bars. Missing volume is zero; missing
   prices are not invented except bounded forward-fill for alignment, as documented in the pre-registration.
6. **Rate limits.** Upstox documents historical-candle limits of 50 requests/second, 500/minute and
   2,000/30 minutes. The client uses conservative serialized requests, caching and retry with backoff.
7. **Delisted cash constituents.** Upstox active-cash historical candles do not reliably cover
   delisted or merged equities. For example HDFC Ltd (merged into HDFC Bank in July 2023) returned
   HTTP 400 in a January 2023 probe. Consequently, early-2023 broad-market residuals can omit delisted
   heavyweight constituents; QA reports missing series and this limitation is part of the Tier-1 result.
8. **No identity in public data.** Prices and volumes cannot identify who traded. The output is a market
   pattern score only.

## Tiering

- **Tier 1:** free/public data, no authentication.
- **Tier 2:** expired futures/options candles via `UPSTOX_TOKEN` and a paid Upstox plan.
- **Tier 3:** optional licensed tick data. No Tier-3 implementation is assumed.

Feature code declares the minimum tier. Evaluation output is separated by tier so the incremental value
of paid data is measurable.
