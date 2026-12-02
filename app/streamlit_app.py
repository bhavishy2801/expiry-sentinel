"""Interactive research dashboard for Expiry Sentinel."""

from __future__ import annotations

import html
import json
import math
from datetime import date, time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FEATURES = ROOT / "data" / "features"
RAW_MINUTE = ROOT / "data" / "raw" / "upstox" / "minute"
DOCS = ROOT / "docs"

BANNER = (
    "SEBI's order is an ex-parte interim order containing allegations, not final findings. "
    "This dashboard shows public-data patterns consistent with alleged strategies. Public data "
    "cannot identify who traded. High scores are not accusations, compliance conclusions, trading "
    "signals or investment advice."
)

COLORS = {
    "bg": "#070b14",
    "panel": "rgba(15, 23, 42, 0.72)",
    "panel2": "rgba(30, 41, 59, 0.58)",
    "border": "rgba(148, 163, 184, 0.18)",
    "text": "#e5edf8",
    "muted": "#8ea0b8",
    "cyan": "#22d3ee",
    "blue": "#60a5fa",
    "violet": "#a78bfa",
    "green": "#34d399",
    "amber": "#fbbf24",
    "red": "#fb7185",
    "orange": "#fb923c",
}

PLOTLY_COLORWAY = [
    COLORS["cyan"],
    COLORS["violet"],
    COLORS["green"],
    COLORS["amber"],
    COLORS["red"],
    COLORS["blue"],
    COLORS["orange"],
]

st.set_page_config(
    page_title="Expiry Sentinel",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        :root {{
            color-scheme: dark;
        }}
        html, body, [data-testid="stAppViewContainer"] {{
            background:
                radial-gradient(circle at 18% 0%, rgba(34, 211, 238, 0.12), transparent 32rem),
                radial-gradient(circle at 85% 8%, rgba(167, 139, 250, 0.12), transparent 34rem),
                linear-gradient(180deg, #070b14 0%, #0b1020 48%, #070b14 100%);
            color: {COLORS['text']};
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        .block-container {{
            max-width: 1540px;
            padding: 1.35rem 2.2rem 4rem;
        }}
        .hero {{
            position: relative;
            overflow: hidden;
            padding: 1.5rem 1.65rem 1.35rem;
            border: 1px solid {COLORS['border']};
            border-radius: 28px;
            background: linear-gradient(135deg, rgba(15,23,42,.88), rgba(15,23,42,.52));
            box-shadow: 0 24px 80px rgba(0,0,0,.34), inset 0 1px 0 rgba(255,255,255,.04);
            margin-bottom: 1rem;
        }}
        .hero:before {{
            content: "";
            position: absolute;
            inset: -2px;
            background: linear-gradient(110deg, transparent, rgba(34,211,238,.10), transparent 58%);
            pointer-events: none;
        }}
        .eyebrow {{
            color: {COLORS['cyan']};
            font-size: .76rem;
            letter-spacing: .18em;
            text-transform: uppercase;
            font-weight: 800;
            margin-bottom: .35rem;
        }}
        .hero h1 {{
            margin: 0;
            font-size: clamp(2.1rem, 4.4vw, 4.5rem);
            line-height: .96;
            letter-spacing: -.055em;
            font-weight: 850;
        }}
        .hero .gradient-text {{
            background: linear-gradient(90deg, #e0f2fe, {COLORS['cyan']} 45%, {COLORS['violet']});
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }}
        .hero-sub {{
            color: {COLORS['muted']};
            max-width: 1020px;
            margin-top: .75rem;
            font-size: 1rem;
            line-height: 1.55;
        }}
        .chip-row {{ display: flex; flex-wrap: wrap; gap: .5rem; margin-top: 1rem; }}
        .chip {{
            display: inline-flex;
            align-items: center;
            gap: .38rem;
            border: 1px solid {COLORS['border']};
            border-radius: 999px;
            padding: .34rem .68rem;
            color: #cbd5e1;
            background: rgba(15,23,42,.55);
            font-size: .78rem;
            font-weight: 650;
        }}
        .dot {{ width: .48rem; height: .48rem; border-radius: 99px; display: inline-block; }}
        .warning-strip {{
            border: 1px solid rgba(251,191,36,.28);
            background: linear-gradient(90deg, rgba(251,191,36,.12), rgba(251,146,60,.055));
            color: #fde68a;
            border-radius: 18px;
            padding: .82rem 1rem;
            margin: .8rem 0 1.1rem;
            font-size: .88rem;
            line-height: 1.45;
        }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(6, minmax(0,1fr)); gap: .78rem; margin: .9rem 0 1rem; }}
        .metric-card {{
            position: relative;
            min-height: 118px;
            padding: 1rem .95rem .9rem;
            border: 1px solid {COLORS['border']};
            border-radius: 22px;
            background: linear-gradient(180deg, rgba(30,41,59,.64), rgba(15,23,42,.54));
            box-shadow: inset 0 1px 0 rgba(255,255,255,.035), 0 16px 42px rgba(0,0,0,.20);
        }}
        .metric-card:after {{
            content:"";
            position:absolute;
            top:0; left:1rem; right:1rem;
            height:2px;
            border-radius:99px;
            background:linear-gradient(90deg, transparent, var(--accent, {COLORS['cyan']}), transparent);
            opacity:.8;
        }}
        .metric-label {{ color:{COLORS['muted']}; font-size:.73rem; text-transform:uppercase; letter-spacing:.11em; font-weight:800; }}
        .metric-value {{ font-family:"JetBrains Mono", monospace; font-size:1.65rem; font-weight:800; margin-top:.45rem; letter-spacing:-.04em; }}
        .metric-note {{ color:{COLORS['muted']}; font-size:.76rem; margin-top:.35rem; line-height:1.35; }}
        .panel {{
            border: 1px solid {COLORS['border']};
            border-radius: 24px;
            padding: 1rem 1rem .65rem;
            background: {COLORS['panel']};
            box-shadow: 0 18px 55px rgba(0,0,0,.22), inset 0 1px 0 rgba(255,255,255,.035);
            margin-bottom: 1rem;
        }}
        .panel-title {{
            font-size: .9rem;
            text-transform: uppercase;
            letter-spacing: .12em;
            color: #cbd5e1;
            font-weight: 800;
            margin-bottom: .25rem;
        }}
        .panel-sub {{ color: {COLORS['muted']}; font-size: .84rem; margin-bottom: .65rem; line-height:1.45; }}
        .verdict {{
            border: 1px solid rgba(251,113,133,.28);
            background: linear-gradient(135deg, rgba(251,113,133,.14), rgba(167,139,250,.07));
            border-radius: 24px;
            padding: 1.05rem 1.15rem;
            margin-bottom: 1rem;
        }}
        .verdict strong {{ color: #fecdd3; }}
        .verdict p {{ color:#cbd5e1; margin:.4rem 0 0; line-height:1.55; }}
        .small-note {{ color:{COLORS['muted']}; font-size:.8rem; line-height:1.5; }}
        .reason-box {{
            border-left: 3px solid {COLORS['cyan']};
            background: rgba(34,211,238,.07);
            border-radius: 14px;
            padding:.8rem .9rem;
            color:#dbeafe;
            line-height:1.5;
            margin:.6rem 0 .8rem;
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: .45rem;
            padding: .35rem;
            border: 1px solid {COLORS['border']};
            border-radius: 999px;
            background: rgba(15,23,42,.62);
            margin-bottom: 1rem;
            position: sticky;
            top: .45rem;
            z-index: 40;
            backdrop-filter: blur(18px);
            box-shadow: 0 14px 34px rgba(0,0,0,.24);
        }}
        .stTabs [data-baseweb="tab"] {{
            height: 42px;
            border-radius: 999px;
            color: {COLORS['muted']};
            font-weight: 750;
            padding: 0 1.05rem;
        }}
        .stTabs [aria-selected="true"] {{
            background: linear-gradient(90deg, rgba(34,211,238,.18), rgba(167,139,250,.16)) !important;
            color: white !important;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {COLORS['border']};
            border-radius: 18px;
            overflow: hidden;
        }}
        div[data-testid="stSelectbox"] label, div[data-testid="stRadio"] label, div[data-testid="stSlider"] label {{
            color: #cbd5e1 !important;
            font-weight: 700;
        }}
        hr {{ border-color: {COLORS['border']}; }}
        ::-webkit-scrollbar {{ width: 10px; height: 10px; }}
        ::-webkit-scrollbar-track {{ background: #0b1020; }}
        ::-webkit-scrollbar-thumb {{ background: #263247; border-radius: 99px; }}
        @media (max-width: 1100px) {{ .metric-grid {{ grid-template-columns: repeat(3, 1fr); }} }}
        @media (max-width: 680px) {{ .metric-grid {{ grid-template-columns: repeat(2, 1fr); }} .block-container {{ padding-left: 1rem; padding-right:1rem; }} }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def esc(value: object) -> str:
    return html.escape(str(value))


def fmt(value: object, digits: int = 3, fallback: str = "—") -> str:
    if value is None:
        return fallback
    try:
        x = float(value)  # type: ignore[arg-type]
    except Exception:
        return str(value)
    if not math.isfinite(x):
        return fallback
    return f"{x:.{digits}f}"


def fmt_int(value: object) -> str:
    try:
        return f"{int(value):,}"
    except Exception:
        return "—"


def metric_card(label: str, value: str, note: str = "", accent: str | None = None) -> str:
    color = accent or COLORS["cyan"]
    return (
        f'<div class="metric-card" style="--accent:{color}">'
        f'<div class="metric-label">{esc(label)}</div>'
        f'<div class="metric-value">{esc(value)}</div>'
        f'<div class="metric-note">{esc(note)}</div>'
        f"</div>"
    )


def metric_grid(cards: list[str]) -> None:
    st.markdown('<div class="metric-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def panel_start(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="panel"><div class="panel-title">{esc(title)}</div>'
        f'<div class="panel-sub">{esc(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def panel_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def plot(fig: go.Figure, height: int = 430, *, alt: str) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "responsive": True}, alt=alt)


def style_fig(fig: go.Figure, *, height: int = 430, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.24)",
        font={"family": "Inter", "color": "#cbd5e1"},
        colorway=PLOTLY_COLORWAY,
        margin={"l": 48, "r": 28, "t": 54, "b": 44},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "right",
            "x": 1,
            "bgcolor": "rgba(0,0,0,0)",
        }
        if legend
        else {"visible": False},
        hoverlabel={"bgcolor": "#0f172a", "bordercolor": "#334155", "font": {"color": "#e2e8f0"}},
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.14)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.14)")
    return fig


@st.cache_data(show_spinner=False, max_entries=16)
def read_json_cached(path: str) -> dict[str, Any] | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False, max_entries=1)
def load_labels() -> pl.DataFrame:
    path = ROOT / "data" / "labels" / "sebi_js_interim_order.csv"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_csv(path).with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))


@st.cache_data(show_spinner=False, max_entries=2)
def load_scored() -> pl.DataFrame:
    path = RESULTS / "tier1_banknifty_scored.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(path)


@st.cache_data(show_spinner=False, max_entries=4)
def load_features(index: str) -> pl.DataFrame:
    path = FEATURES / f"index={index.upper()}" / "features.parquet"
    if not path.exists():
        return pl.DataFrame()
    return pl.read_parquet(path)


@st.cache_data(show_spinner=False, max_entries=80)
def load_day_index_paths(index: str, day_iso: str, beta: float) -> pd.DataFrame:
    """Load one-day index/market minute bars and compute normalized/residual paths."""

    from expiry_sentinel.config import index_config
    from expiry_sentinel.ingest.local import load_minute_bars

    day = date.fromisoformat(day_iso)
    cfg = index_config(index)
    frame = load_minute_bars(
        RAW_MINUTE,
        dataset="index",
        symbols={cfg.index, cfg.market_index},
        start=day,
        end=day,
    )
    if frame.height == 0:
        return pd.DataFrame()
    pdf = frame.select(["timestamp", "symbol", "close"]).to_pandas()
    wide = pdf.pivot_table(index="timestamp", columns="symbol", values="close", aggfunc="last").sort_index()
    if cfg.index not in wide.columns or cfg.market_index not in wide.columns:
        return pd.DataFrame()
    wide = wide[[cfg.index, cfg.market_index]].dropna()
    if wide.empty:
        return pd.DataFrame()
    rets = np.log(wide / wide.shift(1))
    out = pd.DataFrame(index=wide.index)
    out["index_cumret"] = rets[cfg.index].fillna(0.0).cumsum()
    out["market_cumret"] = rets[cfg.market_index].fillna(0.0).cumsum()
    out["residual_cumret"] = (rets[cfg.index].fillna(0.0) - float(beta) * rets[cfg.market_index].fillna(0.0)).cumsum()
    out["index_level"] = wide[cfg.index]
    out["market_level"] = wide[cfg.market_index]
    return out.reset_index().rename(columns={"timestamp": "time"})


@st.cache_data(show_spinner=False, max_entries=32)
def load_constituent_turnover_heatmap(index: str, day_iso: str, symbols: tuple[str, ...]) -> pd.DataFrame:
    """Return row-normalized 15-minute constituent turnover shares for a single day."""

    from expiry_sentinel.ingest.local import load_minute_bars

    day = date.fromisoformat(day_iso)
    frame = load_minute_bars(RAW_MINUTE, dataset="cash", symbols=set(symbols), start=day, end=day)
    if frame.height == 0:
        return pd.DataFrame()
    pdf = frame.select(["timestamp", "symbol", "close", "volume"]).to_pandas()
    if pdf.empty:
        return pd.DataFrame()
    pdf["turnover"] = pdf["close"].astype(float) * pdf["volume"].astype(float)
    pdf["bucket"] = pdf["timestamp"].dt.floor("15min").dt.strftime("%H:%M")
    grouped = pdf.groupby(["symbol", "bucket"], as_index=False)["turnover"].sum()
    pivot = grouped.pivot(index="symbol", columns="bucket", values="turnover").fillna(0.0)
    totals = pivot.sum(axis=1).replace(0.0, np.nan)
    shares = pivot.div(totals, axis=0).fillna(0.0)
    ordered_cols = sorted(shares.columns)
    return shares[ordered_cols]


def labels_pandas() -> pd.DataFrame:
    labels = load_labels()
    if labels.height == 0:
        return pd.DataFrame(columns=["date", "index", "strategy"])
    return labels.to_pandas()


def scored_pandas() -> pd.DataFrame:
    scored = load_scored()
    if scored.height == 0:
        return pd.DataFrame()
    pdf = scored.to_pandas()
    labels = labels_pandas()
    if not labels.empty:
        pdf = pdf.merge(labels[["date", "index", "strategy"]], on=["date", "index"], how="left")
    else:
        pdf["strategy"] = np.nan
    pdf["label_status"] = pdf["strategy"].fillna("unlabeled")
    return pdf


def detector_sort_key(name: str) -> tuple[int, str]:
    order = {
        "scorecard_intraday": 0,
        "anomaly_intraday": 1,
        "pu_A_02": 2,
        "pu_A_05": 3,
        "pu_A_10": 4,
        "scorecard_marking_close": 5,
        "anomaly_marking_close": 6,
        "pu_B_02": 7,
        "pu_B_05": 8,
        "pu_B_10": 9,
    }
    return (order.get(name, 20), name)


def detector_rows(payload: dict[str, Any] | None) -> pd.DataFrame:
    if not payload:
        return pd.DataFrame()
    rows = []
    for name, result in sorted(payload.get("detectors", {}).items(), key=lambda kv: detector_sort_key(kv[0])):
        recall = result.get("recall_at", {}) if isinstance(result, dict) else {}
        rows.append(
            {
                "detector": name,
                "group": result.get("label_group", "—"),
                "n": result.get("n_labels"),
                "mean rank": result.get("mean_rank_pct"),
                "median rank": result.get("median_rank_pct"),
                "R@10": recall.get("10"),
                "R@20": recall.get("20"),
                "R@30": recall.get("30"),
                "AUROC LB": result.get("auroc_unlabeled_negative_lower_bound"),
                "perm p": result.get("permutation_p"),
                "score_column": result.get("score_column"),
            }
        )
    return pd.DataFrame(rows)


def feature_z_frame(row: pd.Series, strategy: str) -> pd.DataFrame:
    prefixes = ("A",) if strategy == "A" else ("B",) if strategy == "B" else ("A", "B")
    rows = []
    for col in row.index:
        if col.endswith("_z") and col[0] in prefixes:
            value = row.get(col)
            if value is not None and np.isfinite(value):
                rows.append({"feature": col[:-2], "z": float(value)})
    return pd.DataFrame(rows).sort_values("z")


def score_column_options() -> dict[str, str]:
    return {
        "Scorecard · intraday": "scorecard_A_score",
        "Scorecard · close": "scorecard_B_score",
        "Anomaly · intraday": "anomaly_A_score",
        "Anomaly · close": "anomaly_B_score",
        "PU 5% · intraday": "pu_A_05_score",
        "PU 5% · close": "pu_B_05_score",
        "Baseline · abs return": "baseline_abs_return_score",
        "Baseline · turnover": "baseline_turnover_score",
    }


def hero() -> None:
    eval_payload = read_json_cached(str(RESULTS / "tier1_banknifty.json"))
    freeze = read_json_cached(str(RESULTS / "preregistration_freeze.json")) or {}
    generated = (eval_payload or {}).get("metadata", {}).get("generated_at", "—")
    hash_short = str(freeze.get("sha256", "unfrozen"))[:12]
    st.markdown(
        f"""
        <div class="hero">
          <div class="eyebrow">Public-market surveillance research</div>
          <h1>Expiry <span class="gradient-text">Sentinel</span></h1>
          <div class="hero-sub">
            Forensic visualization of whether expiry-day patterns alleged in SEBI's interim order leave measurable
            footprints in public minute-level prices, volumes and derivatives data. The interface is deliberately
            non-attributive: it ranks market patterns, never traders.
          </div>
          <div class="chip-row">
            <span class="chip"><span class="dot" style="background:{COLORS['green']}"></span>Tier-1 real data</span>
            <span class="chip"><span class="dot" style="background:{COLORS['cyan']}"></span>103 primary expiry days</span>
            <span class="chip"><span class="dot" style="background:{COLORS['violet']}"></span>Freeze {esc(hash_short)}</span>
            <span class="chip"><span class="dot" style="background:{COLORS['amber']}"></span>Generated {esc(str(generated)[:19])}</span>
          </div>
        </div>
        <div class="warning-strip"><strong>Research limitation:</strong> {esc(BANNER)}</div>
        """,
        unsafe_allow_html=True,
    )


def overview_tab(eval_payload: dict[str, Any] | None, holdout: dict[str, Any] | None, qa: dict[str, Any] | None) -> None:
    primary = (eval_payload or {}).get("detectors", {}).get("scorecard_intraday", {})
    close = (eval_payload or {}).get("detectors", {}).get("scorecard_marking_close", {})
    feature_qa = (qa or {}).get("feature_table", {}) if isinstance((qa or {}).get("feature_table"), dict) else {}
    holdout_metric = (holdout or {}).get("scorecard_marking_close", {}) if holdout else {}
    metric_grid(
        [
            metric_card("Median label rank", fmt(primary.get("median_rank_pct")), "chance ≈ 0.500", COLORS["red"]),
            metric_card("Permutation p", fmt(primary.get("permutation_p"), 4), "10,000 shuffles", COLORS["amber"]),
            metric_card("Expiry population", fmt_int((eval_payload or {}).get("population", {}).get("expiry_days")), "BANKNIFTY primary window", COLORS["cyan"]),
            metric_card("Close-pattern median", fmt(close.get("median_rank_pct")), "3 BANKNIFTY labels", COLORS["violet"]),
            metric_card("Holdout median", fmt(holdout_metric.get("median_rank_pct")), "NIFTY May 2025", COLORS["green"]),
            metric_card("Missing minutes", fmt(100.0 * float(feature_qa.get("mean_missing_share", 0.0)), 2) + "%", "feature-table mean", COLORS["blue"]),
        ]
    )

    st.markdown(
        """
        <div class="verdict">
          <strong>Headline: negative to mixed.</strong>
          <p>The transparent Strategy-A scorecard did not rank the labeled intraday days near the top of expiry days
          (median rank percentile 0.345, permutation p 0.259). The trivial absolute-return baseline performed much
          better, which means the labels are strongly associated with volatile days but does not validate the more
          specific alleged manipulation footprint. This is not evidence for or against the underlying allegations;
          it is a statement about what this public-data detector can measure.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    detectors = detector_rows(eval_payload)
    with left:
        panel_start("Detector leaderboard", "Mean rank percentile of labeled days; dashed lines mark chance and the pre-registered 0.65 stop threshold.")
        if not detectors.empty:
            show = detectors[detectors["detector"].str.contains("scorecard|anomaly|pu_", regex=True)].copy()
            fig = px.bar(
                show.sort_values("mean rank"),
                x="mean rank",
                y="detector",
                orientation="h",
                color="group",
                color_discrete_map={"intraday": COLORS["cyan"], "marking_close": COLORS["violet"]},
                hover_data=["median rank", "perm p", "AUROC LB"],
            )
            fig.add_vline(x=0.5, line_dash="dot", line_color="#94a3b8", annotation_text="chance")
            fig.add_vline(x=0.65, line_dash="dash", line_color=COLORS["amber"], annotation_text="stop threshold")
            style_fig(fig, height=500)
            plot(fig, 500, alt="Transparent and model-based detectors mostly fail to rank labeled days above chance.")
        else:
            st.info("No evaluation artifact found.")
        panel_end()

    with right:
        panel_start("Recall frontier", "Recall among labeled days at top-k expiry-day ranks.")
        if not detectors.empty:
            focus = detectors[detectors["detector"].isin([
                "scorecard_intraday",
                "anomaly_intraday",
                "pu_A_05",
                "baseline_abs_return_intraday",
                "baseline_turnover_intraday",
            ])]
            long = []
            for _, r in focus.iterrows():
                for k in (10, 20, 30):
                    long.append({"detector": r["detector"], "k": k, "recall": r[f"R@{k}"]})
            fig = px.line(pd.DataFrame(long), x="k", y="recall", color="detector", markers=True)
            fig.update_xaxes(type="category", title="top-k expiry days")
            fig.update_yaxes(range=[0, 1.02], title="recall")
            style_fig(fig, height=500)
            plot(fig, 500, alt="Recall remains incomplete even at the top thirty expiry-day ranks.")
        panel_end()

    panel_start("Primary population map", "Every primary expiry day. Labeled days are colored by their SEBI-order strategy; unlabeled days are not confirmed clean.")
    scored = scored_pandas()
    if not scored.empty:
        fig = px.scatter(
            scored,
            x="date",
            y="scorecard_A_rank_pct",
            color="label_status",
            symbol="label_status",
            color_discrete_map={"intraday": COLORS["cyan"], "marking_close": COLORS["violet"], "unlabeled": "rgba(148,163,184,.58)"},
            hover_data=["scorecard_A_score", "scorecard_A_top_features", "index_day_return", "india_vix_level"],
            opacity=0.88,
        )
        fig.update_traces(marker={"size": 10, "line": {"width": 0.7, "color": "rgba(255,255,255,.35)"}})
        fig.update_yaxes(title="Strategy-A scorecard rank percentile", range=[0, 1.03])
        style_fig(fig, height=470)
        plot(fig, 470, alt="Labeled days are dispersed through the scorecard rank distribution rather than clustered near one.")
    panel_end()


def expiry_tab() -> None:
    scored = scored_pandas()
    if scored.empty:
        st.info("No scored feature population found.")
        return

    controls = st.columns([1.15, 0.8, 1.1])
    options = score_column_options()
    with controls[0]:
        selected_label = st.selectbox("Detector / score", list(options), index=0, key="intel_score")
    score_col = options[selected_label]
    with controls[1]:
        strategy = st.radio("Feature family", ["A", "B"], horizontal=True, key="intel_family", format_func=lambda x: "Strategy A" if x == "A" else "Strategy B")
    with controls[2]:
        top_n = st.slider("Heatmap rows", min_value=10, max_value=60, value=30, step=5, key="intel_heatmap_rows")

    zcols = [c for c in scored.columns if c.endswith("_z") and c.startswith(strategy)]
    rank_col = score_col.replace("_score", "_rank_pct")
    if rank_col not in scored.columns:
        rank_col = score_col

    panel_start("Score surface", "Labeled and unlabeled expiry days. High score is a pattern flag only; it is never attribution.")
    fig = px.scatter(
        scored,
        x="date",
        y=score_col,
        color="label_status",
        symbol="label_status",
        size=rank_col if rank_col in scored.columns else None,
        color_discrete_map={"intraday": COLORS["cyan"], "marking_close": COLORS["violet"], "unlabeled": "rgba(148,163,184,.52)"},
        hover_data=["date", score_col, rank_col, "control_expiry_type", "index_day_return"],
    )
    fig.update_yaxes(title=selected_label)
    style_fig(fig, height=480)
    plot(fig, 480, alt="Expiry-day scores over time with labeled days highlighted among unlabeled days.")
    panel_end()

    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        panel_start("Feature fingerprint heatmap", f"Top {top_n} rows by the selected score; values are robust z-scores.")
        work = scored.dropna(subset=[score_col]).sort_values(score_col, ascending=False).head(top_n).copy()
        if zcols and not work.empty:
            heat = work.set_index(work["date"].astype(str))[zcols].astype(float)
            heat.columns = [c[:-2] for c in heat.columns]
            fig = px.imshow(
                heat,
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-4,
                zmax=4,
                labels={"color": "z"},
            )
            style_fig(fig, height=max(430, 22 * len(heat)), legend=False)
            plot(fig, max(430, 22 * len(heat)), alt="High-scoring days show heterogeneous feature fingerprints rather than one uniform pattern.")
        panel_end()

    with right:
        panel_start("Distribution separation", "Labeled versus unlabeled score distributions; unlabeled does not mean clean.")
        fig = px.histogram(
            scored.dropna(subset=[score_col]),
            x=score_col,
            color="label_status",
            nbins=30,
            marginal="box",
            barmode="overlay",
            opacity=0.68,
            color_discrete_map={"intraday": COLORS["cyan"], "marking_close": COLORS["violet"], "unlabeled": "#64748b"},
        )
        style_fig(fig, height=430)
        plot(fig, 430, alt="Labeled and unlabeled expiry-day score distributions overlap substantially.")
        panel_end()

    panel_start("Highest-scoring unlabeled expiry days", "Presented strictly as high-score public-data patterns, without attribution.")
    table_cols = [
        "date",
        score_col,
        rank_col,
        "scorecard_A_top_features" if strategy == "A" else "scorecard_B_top_features",
        "index_day_return",
        "india_vix_level",
        "control_expiry_type",
    ]
    table_cols = [c for c in table_cols if c in scored.columns]
    unlabeled = scored[scored["label_status"].eq("unlabeled")].sort_values(score_col, ascending=False).head(20)
    st.dataframe(unlabeled[table_cols], width="stretch", hide_index=True, alt="Highest-scoring unlabeled expiry days without any attribution")
    panel_end()


def parse_changepoint(value: object) -> time:
    try:
        return time.fromisoformat(str(value))
    except Exception:
        return time(11, 45)


def intraday_chart(paths: pd.DataFrame, changepoint_value: object, beta: float) -> go.Figure:
    fig = go.Figure()
    x = pd.to_datetime(paths["time"])
    fig.add_trace(
        go.Scatter(
            x=x,
            y=paths["residual_cumret"] * 100,
            name="market-adjusted residual",
            line={"color": COLORS["cyan"], "width": 3},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=paths["index_cumret"] * 100,
            name="index cumulative return",
            line={"color": COLORS["violet"], "width": 1.8},
            opacity=0.82,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=paths["market_cumret"] * 100,
            name="market cumulative return",
            line={"color": "#94a3b8", "width": 1.5, "dash": "dot"},
            opacity=0.78,
        )
    )
    cp = parse_changepoint(changepoint_value)
    if len(x):
        cp_ts = x.iloc[0].replace(hour=cp.hour, minute=cp.minute, second=0, microsecond=0)
        fig.add_vline(x=cp_ts, line_color=COLORS["amber"], line_width=2, line_dash="dash", annotation_text="changepoint")
        close_start = x.iloc[0].replace(hour=14, minute=30, second=0, microsecond=0)
        close_end = x.iloc[0].replace(hour=15, minute=30, second=0, microsecond=0)
        fig.add_vrect(x0=close_start, x1=close_end, fillcolor=COLORS["red"], opacity=0.07, line_width=0, annotation_text="close window")
    fig.update_yaxes(title=f"cumulative log return / residual, % (β={beta:.2f})")
    return style_fig(fig, height=480)


def day_tab() -> None:
    bank_scored = scored_pandas()
    bank = bank_scored.copy() if not bank_scored.empty else load_features("BANKNIFTY").to_pandas()
    nifty = load_features("NIFTY").to_pandas()
    datasets = {"BANKNIFTY": bank, "NIFTY": nifty}
    controls = st.columns([0.75, 1.2, 0.8])
    with controls[0]:
        index = st.selectbox("Index", list(datasets), index=0, key="day_index")
    df = datasets[index].copy()
    if df.empty:
        st.info(f"No feature table for {index}.")
        return
    df["_day"] = pd.to_datetime(df["date"]).dt.date
    dates = sorted(df["_day"].unique())
    default_day = date(2024, 1, 17) if index == "BANKNIFTY" and date(2024, 1, 17) in set(dates) else dates[-1]
    default_pos = list(dates).index(default_day)
    with controls[1]:
        day = st.selectbox("Trading day", dates, index=default_pos, key="day_date", format_func=lambda d: pd.Timestamp(d).strftime("%d %b %Y · %a"))
    with controls[2]:
        forensic_mode = st.radio("Focus", ["A", "B", "All"], horizontal=True, key="day_focus")

    row = df.loc[df["_day"].eq(day)].iloc[0]
    a_score = row.get("scorecard_A_score", np.nan)
    b_score = row.get("scorecard_B_score", np.nan)
    metric_grid(
        [
            metric_card("Strategy-A score", fmt(a_score, 0), row.get("scorecard_A_top_features", "transparent rule hits") or "transparent rule hits", COLORS["cyan"]),
            metric_card("Strategy-B score", fmt(b_score, 0), row.get("scorecard_B_top_features", "transparent rule hits") or "transparent rule hits", COLORS["violet"]),
            metric_card("Changepoint", str(row.get("changepoint_time", "—"))[:5], "data-detected split", COLORS["amber"]),
            metric_card("Missing minutes", fmt(100.0 * float(row.get("missing_share", 0.0) or 0.0), 2) + "%", f"{fmt_int(row.get('missing_bars', 0))} bars", COLORS["green"]),
            metric_card("Beta", fmt(row.get("beta"), 2), "market adjustment", COLORS["blue"]),
            metric_card("VIX", fmt(row.get("india_vix_level"), 2), fmt(row.get("india_vix_change"), 2) + " Δ", COLORS["red"]),
        ]
    )

    reason = row.get("scorecard_A_reason") if forensic_mode == "A" else row.get("scorecard_B_reason") if forensic_mode == "B" else row.get("scorecard_A_reason")
    if isinstance(reason, str) and reason:
        st.markdown(f'<div class="reason-box">{esc(reason)}</div>', unsafe_allow_html=True)

    left, right = st.columns([1.18, 0.82], gap="large")
    with left:
        panel_start("Intraday path", "Index, broad-market path, and beta-adjusted residual. The amber line is the data-detected changepoint; red shading marks 14:30-15:30.")
        beta = float(row.get("beta", 1.0) if np.isfinite(row.get("beta", np.nan)) else 1.0)
        paths = load_day_index_paths(index, pd.Timestamp(day).date().isoformat(), beta)
        if not paths.empty:
            fig = intraday_chart(paths, row.get("changepoint_time"), beta)
            plot(fig, 480, alt="Beta-adjusted residual path with the data-detected changepoint and late close window.")
        else:
            st.info("Minute index bars are unavailable for this date.")
        panel_end()

    with right:
        panel_start("Feature z-score fingerprint", "Thresholds at ±2 are the frozen transparent-scorecard cutoffs.")
        zdf = feature_z_frame(row, forensic_mode)
        if not zdf.empty:
            zdf["direction"] = np.where(zdf["z"] >= 0, "positive", "negative")
            fig = px.bar(
                zdf,
                x="z",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={"positive": COLORS["cyan"], "negative": COLORS["violet"]},
            )
            fig.add_vline(x=2, line_dash="dash", line_color=COLORS["amber"])
            fig.add_vline(x=-2, line_dash="dash", line_color=COLORS["amber"])
            style_fig(fig, height=480, legend=False)
            plot(fig, 480, alt="Feature z-scores compared against the frozen plus-or-minus-two thresholds.")
        else:
            st.info("No finite z-scores for this row.")
        panel_end()

    left2, right2 = st.columns([1.05, 0.95], gap="large")
    with left2:
        panel_start("Constituent turnover heatmap", "Each row is normalized within that constituent, highlighting when during the session turnover concentrated.")
        symbols = row.get("constituent_symbols")
        if isinstance(symbols, np.ndarray):
            symbols = symbols.tolist()
        if isinstance(symbols, (list, tuple)) and symbols:
            heat = load_constituent_turnover_heatmap(index, pd.Timestamp(day).date().isoformat(), tuple(str(x) for x in symbols))
            if not heat.empty:
                top_symbols = list(symbols)
                heat = heat.reindex([s for s in top_symbols if s in heat.index])
                fig = px.imshow(
                    heat,
                    aspect="auto",
                    color_continuous_scale="turbo",
                    labels={"color": "share of symbol day turnover"},
                )
                style_fig(fig, height=max(420, 22 * len(heat)), legend=False)
                plot(fig, max(420, 22 * len(heat)), alt="Fifteen-minute constituent turnover concentration across the trading session.")
            else:
                st.info("Constituent minute bars unavailable for this date.")
        panel_end()

    with right2:
        panel_start("Pre-changepoint constituent footprint", "Stored point-in-time per-symbol pre-turnover and estimated weights.")
        turnovers = row.get("pre_turnover_by_symbol")
        weights = row.get("constituent_weights")
        if isinstance(turnovers, np.ndarray):
            turnovers = turnovers.tolist()
        if isinstance(weights, np.ndarray):
            weights = weights.tolist()
        if isinstance(symbols, (list, tuple)) and isinstance(turnovers, (list, tuple)) and len(symbols) == len(turnovers):
            fp = pd.DataFrame(
                {
                    "symbol": list(symbols),
                    "pre-turnover ₹bn": np.asarray(turnovers, dtype=float) / 1e9,
                    "estimated weight": np.asarray(weights, dtype=float) if isinstance(weights, (list, tuple)) and len(weights) == len(turnovers) else np.nan,
                }
            ).sort_values("pre-turnover ₹bn", ascending=True)
            fig = px.bar(
                fp,
                x="pre-turnover ₹bn",
                y="symbol",
                orientation="h",
                color="estimated weight",
                color_continuous_scale="viridis",
            )
            style_fig(fig, height=max(420, 22 * len(fp)), legend=False)
            plot(fig, max(420, 22 * len(fp)), alt="Pre-changepoint turnover is concentrated in the heaviest index constituents.")
        panel_end()

    panel_start("Raw row audit", "Exact feature/control values used for this day.")
    audit_cols = [
        "date",
        "day_type",
        "control_expiry_type",
        "index_day_return",
        "market_day_return",
        "overnight_gap",
        "index_intraday_range",
        "level_1430",
        "settlement_value",
        "total_constituent_turnover",
        "residual_volatility",
        "weight_fallback",
        "beta_fallback",
    ]
    audit = row[[c for c in audit_cols if c in row.index]].to_frame("value").reset_index().rename(columns={"index": "field"})
    audit["value"] = audit["value"].map(lambda x: "" if x is None else str(x))
    st.dataframe(audit, width="stretch", hide_index=True, alt="Exact feature and control values for the selected trading day")
    panel_end()


def evaluation_tab(eval_payload: dict[str, Any] | None) -> None:
    detectors = detector_rows(eval_payload)
    if detectors.empty:
        st.info("No frozen evaluation artifact found.")
        return

    panel_start("Frozen evaluation matrix", "All fitted/fixed detectors and trivial baselines. AUROC is a lower bound because unlabeled days are not confirmed negatives.")
    display = detectors.drop(columns=["score_column"]).copy()
    for col in ["mean rank", "median rank", "R@10", "R@20", "R@30", "AUROC LB", "perm p"]:
        display[col] = display[col].map(lambda x, col=col: fmt(x, 4 if col == "perm p" else 3))
    st.dataframe(display, width="stretch", hide_index=True, alt="Frozen detector evaluation metrics including rank, recall, AUROC lower bound, and permutation significance")
    panel_end()

    left, right = st.columns([1.1, 0.9], gap="large")
    with left:
        panel_start("Label rank distribution", "Each point is one labeled day under the selected detector.")
        choices = detectors["detector"].tolist()
        default_idx = choices.index("scorecard_intraday") if "scorecard_intraday" in choices else 0
        det = st.selectbox("Detector", choices, index=default_idx, key="eval_detector")
        scored = scored_pandas()
        row = detectors.loc[detectors["detector"].eq(det)].iloc[0]
        score_col = row["score_column"]
        group = row["group"]
        label_names = {"intraday": "intraday", "marking_close": "marking_close"}
        label_strategy = label_names.get(group, "intraday")
        subset = scored[scored["strategy"].eq(label_strategy)].copy()
        rank_col = str(score_col).replace("_score", "_rank_pct")
        if rank_col in subset.columns and not subset.empty:
            subset["date_label"] = subset["date"].astype(str)
            fig = px.scatter(
                subset.sort_values(rank_col),
                x=rank_col,
                y="date_label",
                color=rank_col,
                color_continuous_scale="turbo",
                hover_data=[score_col],
            )
            fig.update_traces(marker={"size": 12, "line": {"width": 0.8, "color": "rgba(255,255,255,.45)"}})
            fig.add_vline(x=0.5, line_dash="dot", line_color="#94a3b8")
            fig.add_vline(x=0.65, line_dash="dash", line_color=COLORS["amber"])
            fig.update_xaxes(title="rank percentile within expiry population", range=[0, 1.02])
            style_fig(fig, height=max(420, 28 * len(subset)), legend=False)
            plot(fig, max(420, 28 * len(subset)), alt="Individual labeled-day rank percentiles under the selected detector.")
        else:
            st.info("Rank column unavailable for this detector.")
        panel_end()

    with right:
        panel_start("Injection power", "Real low-score expiry days injected with the square-root impact model; feature-level detection power, not attribution.")
        inj_rows = []
        for strategy in ("A", "B"):
            payload = read_json_cached(str(RESULTS / f"injection_{strategy}_power.json")) or {}
            for r in payload.get("rows", []):
                inj_rows.append({"strategy": strategy, "Q/ADV": r.get("q_fraction"), "power": r.get("power"), "n": r.get("n")})
        if inj_rows:
            inj = pd.DataFrame(inj_rows)
            fig = px.line(inj, x="Q/ADV", y="power", color="strategy", markers=True)
            fig.update_xaxes(type="category")
            fig.update_yaxes(range=[0, 1.02])
            style_fig(fig, height=360)
            plot(fig, 360, alt="Detection power rises only gradually as injected participation increases.")
        panel_end()

        panel_start("Baseline sensitivity", "Median rank / permutation p across baseline-window and labeled-exclusion variants.")
        sens = read_json_cached(str(RESULTS / "sensitivity_banknifty_baselines.json")) or {}
        rows = []
        for r in sens.get("rows", []):
            intra = r.get("intraday", {}) if isinstance(r.get("intraday"), dict) else {}
            close = r.get("marking_close", {}) if isinstance(r.get("marking_close"), dict) else {}
            rows.append(
                {
                    "window": r.get("baseline_window"),
                    "exclude labels": r.get("exclude_labeled_from_baseline"),
                    "A median": intra.get("median_rank_pct"),
                    "A p": intra.get("permutation_p"),
                    "B median": close.get("median_rank_pct"),
                    "B p": close.get("permutation_p"),
                }
            )
        if rows:
            sdf = pd.DataFrame(rows)
            for col in ["A median", "A p", "B median", "B p"]:
                sdf[col] = sdf[col].map(lambda x, col=col: fmt(x, 4 if col.endswith(" p") else 3))
            st.dataframe(sdf, width="stretch", hide_index=True, alt="Sensitivity of detector ranks to baseline window and exclusion of labeled days")
        panel_end()

    panel_start("Validity diagnostics", "Machine-generated placebo/confound diagnostics from the frozen evaluation artifact.")
    validity = (eval_payload or {}).get("validity", {})
    rows = []
    for name, value in sorted(validity.items()):
        if isinstance(value, dict):
            rows.append(
                {
                    "check": name,
                    "available": str(value.get("available", "nested")),
                    "headline": json.dumps(value, default=str)[:260] + ("…" if len(json.dumps(value, default=str)) > 260 else ""),
                }
            )
        else:
            rows.append({"check": name, "available": "note", "headline": str(value)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, alt="Machine-generated placebo and confound validity diagnostics")
    panel_end()


def qa_tab(qa: dict[str, Any] | None) -> None:
    if not qa:
        st.info("No data_qa.json artifact found.")
        return
    feature = qa.get("feature_table", {}) if isinstance(qa.get("feature_table"), dict) else {}
    metric_grid(
        [
            metric_card("Feature rows", fmt_int(feature.get("rows")), "BANKNIFTY full stored table", COLORS["cyan"]),
            metric_card("Expiry rows", fmt_int(feature.get("expiry_rows")), "all stored expiry rows", COLORS["violet"]),
            metric_card("Mean missing", fmt(100.0 * float(feature.get("mean_missing_share", 0.0)), 2) + "%", "minute slots", COLORS["green"]),
            metric_card("Weight fallback", fmt(100.0 * float(feature.get("weight_fallback_share", 0.0)), 2) + "%", "rows", COLORS["amber"]),
            metric_card("Beta fallback", fmt(100.0 * float(feature.get("beta_fallback_share", 0.0)), 2) + "%", "rows", COLORS["orange"]),
            metric_card("QA symbols", fmt_int(len(qa.get("cash_minute_bars", []))), "cash minute series", COLORS["blue"]),
        ]
    )

    left, right = st.columns([1.1, 0.9], gap="large")
    cash = pd.DataFrame(qa.get("cash_minute_bars", []))
    with left:
        panel_start("Coverage distribution", "Missing one-minute rows by cash symbol. Some post-May-2025 files are partial because regime ingestion was stopped.")
        if not cash.empty:
            cash["missing_pct"] = cash["missing_share"].astype(float) * 100
            fig = px.histogram(cash, x="missing_pct", nbins=30, marginal="box", color_discrete_sequence=[COLORS["cyan"]])
            fig.update_xaxes(title="missing minute share, %")
            style_fig(fig, height=400)
            plot(fig, 400, alt="Most cash symbols have low missing-minute shares, with a small imperfect tail.")
        panel_end()

    with right:
        panel_start("Z-score completeness", "Share of feature rows with finite z-scores. B5 is sparse because prior-day strike OI is not always available.")
        zcomp = feature.get("z_completeness", {}) if isinstance(feature.get("z_completeness"), dict) else {}
        if zcomp:
            zdf = pd.DataFrame({"feature": list(zcomp), "completeness": [float(v) for v in zcomp.values()]}).sort_values("completeness")
            fig = px.bar(zdf, x="completeness", y="feature", orientation="h", color="completeness", color_continuous_scale="viridis")
            fig.update_xaxes(range=[0, 1.02])
            style_fig(fig, height=430, legend=False)
            plot(fig, 430, alt="Most feature z-scores are complete, while strike-crossing coverage is much sparser.")
        panel_end()

    panel_start("Lowest-coverage series", "Raw minute-bar QA table sorted by missing share.")
    if not cash.empty:
        cols = ["symbol", "first_date", "last_date", "trading_days", "rows", "missing_share", "zero_volume_rows", "duplicate_symbol_timestamp_rows"]
        show = cash.sort_values("missing_share", ascending=False).head(25)[[c for c in cols if c in cash.columns]].copy()
        if "missing_share" in show:
            show["missing_share"] = show["missing_share"].map(lambda x: fmt(100 * float(x), 3) + "%")
        st.dataframe(show, width="stretch", hide_index=True, alt="Raw minute-bar series with the weakest coverage")
    notes = qa.get("notes", [])
    if notes:
        st.markdown('<div class="small-note">' + "<br/>".join("• " + esc(x) for x in notes) + "</div>", unsafe_allow_html=True)
    panel_end()


def methods_tab(holdout: dict[str, Any] | None) -> None:
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        panel_start("One-time holdout", "NIFTY May 2025 was scored once after the primary BANKNIFTY evaluation using only the fixed transparent scorecard.")
        if holdout:
            rows = pd.DataFrame(holdout.get("rows", []))
            if not rows.empty:
                st.dataframe(rows, width="stretch", hide_index=True, alt="One-time NIFTY holdout scores and non-attributive explanations")
            metric = holdout.get("scorecard_marking_close", {})
            st.markdown(
                f'<div class="reason-box">Mean rank percentile <strong>{esc(fmt(metric.get("mean_rank_pct")))}</strong>; '
                f'median <strong>{esc(fmt(metric.get("median_rank_pct")))}</strong>; permutation p '
                f'<strong>{esc(fmt(metric.get("permutation_p"), 4))}</strong>. The result is weak/mixed.</div>',
                unsafe_allow_html=True,
            )
        panel_end()

        panel_start("Methodological guardrails", "The evaluation is positive-unlabeled, small-sample and non-attributive by design.")
        st.markdown(
            """
            - Labels are allegations from an ex-parte interim order, not final findings.
            - Labels are a biased subset of one entity's profitable expiry days.
            - Unlabeled days are not confirmed clean, so precision and ordinary recall for manipulation in general are unknown.
            - Feature thresholds were frozen in `docs/PREREGISTRATION.md` before evaluation.
            - Tier-1 public data cannot identify trader identity.
            - A negative detector result is scientifically meaningful and is not evidence that alleged conduct did or did not occur.
            """
        )
        panel_end()

    with right:
        panel_start("Documentation", "Primary project documents generated or reviewed in this repository.")
        for title, path in (
            ("Paper-style generated report", DOCS / "REPORT.md"),
            ("Pre-registration", DOCS / "PREREGISTRATION.md"),
            ("Methods and source verification", DOCS / "METHODS.md"),
            ("Data sources and gotchas", DOCS / "DATA.md"),
        ):
            if path.exists():
                with st.expander(f"{title} · {path.name}", expanded=False):
                    text = path.read_text(encoding="utf-8")
                    st.markdown(text[:18000] + ("\n\n…" if len(text) > 18000 else ""))
            else:
                st.caption(f"Missing {path}")
        panel_end()

        panel_start("Reproduce locally", "Core commands; large public-data downloads are rebuilt rather than committed.")
        st.code(
            "python -m pip install -e '.[dev]'\n"
            "sentinel features --index BANKNIFTY\n"
            "sentinel evaluate --freeze-check\n"
            "sentinel sensitivity --index BANKNIFTY --no-changepoint\n"
            "sentinel report\n"
            "streamlit run app/streamlit_app.py",
            language="bash",
        )
        panel_end()


def main() -> None:
    inject_css()
    hero()
    eval_payload = read_json_cached(str(RESULTS / "tier1_banknifty.json"))
    holdout = read_json_cached(str(RESULTS / "holdout_nifty_may2025.json"))
    qa = read_json_cached(str(RESULTS / "data_qa.json"))

    tabs = st.tabs(
        ["Overview", "Intelligence", "Day forensics", "Evaluation", "Data quality", "Methods"],
        on_change="rerun",
    )
    if tabs[0].open:
        with tabs[0]:
            overview_tab(eval_payload, holdout, qa)
    if tabs[1].open:
        with tabs[1]:
            expiry_tab()
    if tabs[2].open:
        with tabs[2]:
            day_tab()
    if tabs[3].open:
        with tabs[3]:
            evaluation_tab(eval_payload)
    if tabs[4].open:
        with tabs[4]:
            qa_tab(qa)
    if tabs[5].open:
        with tabs[5]:
            methods_tab(holdout)

    st.markdown(
        '<div class="small-note" style="margin-top:1.5rem;text-align:center">'
        "Expiry Sentinel · non-attributive public-data surveillance research · no trading signals or investment advice"
        "</div>",
        unsafe_allow_html=True,
    )


main()
