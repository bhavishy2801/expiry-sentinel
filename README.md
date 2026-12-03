# Expiry Sentinel

Expiry Sentinel is an open-source surveillance-research system. It scans Indian index-option
expiry days and ranks them by how strongly public market data shows a pattern **consistent with**
the two strategies alleged in SEBI's ex-parte interim order concerning the Jane Street Group dated
3 July 2025: alleged intra-day index manipulation and alleged extended marking the close.

> **Important limitation.** The SEBI order is an interim order containing allegations, not final
> findings. This project analyzes public prices, volumes and open interest only. Public data cannot
> identify who traded. Scores for unlabeled days are pattern scores, not accusations, and must never
> be presented as evidence that any person or firm acted improperly. This project is not investment
> advice and produces no trading signals.

The primary question is deliberately narrow: if the activity alleged in the order occurred, does it
leave a measurable footprint in public one-minute and end-of-day data? A negative answer is a valid
result.

Tier-1 coverage is intentionally honest: active cash/index candles are public, but delisted cash
constituents can be unavailable and expired F&O minute candles require paid Tier-2 access. If Tier-2
access is absent, results are Tier-1-only and say so.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# POSIX: source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest
```

Full data reconstruction requires network access and many hours of cached API requests:

```bash
sentinel ingest --index BANKNIFTY --from 2022-01-01 --to 2026-11-30
sentinel features --index BANKNIFTY
sentinel score --index BANKNIFTY --detector scorecard
sentinel evaluate --freeze-check
sentinel report
```

`make` targets are conveniences; the Typer CLI is the canonical interface.

To launch the dashboard:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

Then open http://127.0.0.1:8501/. Do not run the app with plain `python app/streamlit_app.py`; that
executes the script without starting Streamlit's web server.

## Render deployment

This repository includes a `render.yaml` blueprint, pinned `requirements.txt`, `.python-version`,
and the small derived artifacts needed for a read-only dashboard deployment. Raw minute data is not
committed. `data/deploy/` contains compact cumulative-return paths and normalized constituent-turnover
shares used by the day-forensics charts; regenerate it locally with:

```bash
python scripts/export_dashboard_assets.py
```

Manual Render settings are:

| Field | Value |
|---|---|
| Service type | Web Service |
| Repository | `bhavishy2801/expiry-sentinel` |
| Branch | `master` |
| Root directory | leave blank |
| Runtime | Python |
| Instance type | Free (or higher) |
| Build command | `pip install --upgrade pip && pip install -r requirements.txt` |
| Start command | `streamlit run app/streamlit_app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true` |
| Health check path | `/healthz` |
| `PYTHON_VERSION` | `3.14.7` |
| `STREAMLIT_BROWSER_GATHER_USAGE_STATS` | `false` |

No persistent disk or secrets are required for the read-only deployment. Free Render instances sleep
when idle, so the first request after inactivity can be slow. Before publishing derived market-data
artifacts, confirm that redistribution is permitted by the applicable data-provider terms.

## Repository guide

- `docs/PREREGISTRATION.md` — frozen feature, threshold and evaluation protocol.
- `docs/DATA.md` — data sources, licences and known pitfalls.
- `docs/METHODS.md` — methodology notes and primary-source citations.
- `docs/REPORT.md` — generated report; do not edit by hand.
- `data/labels/sebi_js_interim_order.csv` — 21 alleged-pattern dates from Table 44 of the order.
- `src/expiry_sentinel/` — ingestion, features, detectors, evaluation and report code.
- `app/streamlit_app.py` — dashboard.

## Ground rules

1. Say **alleged** and **pattern consistent with**. Never attribute unlabeled high-score days.
2. Treat labels as positive-unlabeled, tiny and selected with bias.
3. Thresholds are pre-registered before evaluation; evaluation records the preregistration hash.
4. No investment advice or trading signals.
5. Do not commit tokens or raw downloaded vendor data. Small derived deployment artifacts may be
   committed only after confirming the applicable data-provider terms.

## Licence

MIT. Market-data terms remain with their respective providers; see `docs/DATA.md`.
