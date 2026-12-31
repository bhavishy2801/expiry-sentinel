"""Read-only dashboard. Every number shown is read from the files in `results/`."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from expiry_sentinel.report.build import (
    CLOSE_NAMES,
    LIMITATION,
    NAMES,
    injection_row,
    interval,
    main_finding,
    stop_condition,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPO = "https://github.com/bhavishy2801/expiry-sentinel"
ORDER = "https://www.sebi.gov.in/sebi_data/attachdocs/jul-2025/1751584518593.pdf"
# Steps chosen for the dark panel colour and checked for colour-blind separation.
BLUE, ORANGE, AQUA = "#338ced", "#e76624", "#00a888"
TEXT, MUTED, GRID, PANEL = "#F0F3F4", "#AAB4BE", "#2B333C", "#11161B"
STATISTIC_NAMES = {
    "scorecard": "Rule scorecard",
    "anomaly": "Robust anomaly distance",
    "single_feature_A1": "Single reversal feature",
    "single_feature_B1_60": "Single closing-move feature",
    "baseline_abs_return": "Absolute daily return",
    "baseline_range": "High-low range",
}
FEATURES = {
    "A1": "Residual reversal", "A2": "Early turnover share", "A3": "Turnover in largest members",
    "A4": "Signed-flow flip", "A5": "Move against the market", "A8": "Option turnover ratio",
    "B1_60": "Last-hour move", "B1_30": "Last-half-hour move", "B2": "Last-hour turnover share",
    "B3": "One-way close", "B4": "Next-morning reversal", "B5": "Strikes crossed", "B7": "Late vs midday turnover",
}  # fmt: skip

st.set_page_config(
    page_title="Expiry Sentinel",
    page_icon=str(ROOT / "app" / "assets" / "favicon.png"),
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_days() -> pl.DataFrame:
    """Scored expiry days with SEBI's labels attached."""

    labels = pl.read_csv(ROOT / "data" / "labels" / "sebi_js_interim_order.csv", try_parse_dates=True)
    names = {"intraday": "Alleged intraday", "marking_close": "Alleged close"}
    return (
        pl.read_parquet(RESULTS / "scores_banknifty.parquet")
        .join(labels.select("date", "index", "strategy"), on=["date", "index"], how="left")
        .with_columns(pl.col("strategy").replace_strict(names, default="Not named").alias("status"))
        .sort("date")
    )


def heading(title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="panel-title">{html.escape(title)}</div><div class="section-note">{html.escape(note)}</div>',
        unsafe_allow_html=True,
    )


def cards(items: list[tuple[str, str, str]]) -> None:
    body = "".join(
        f'<div class="metric-card"><div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div><div class="metric-note">{html.escape(note)}</div></div>'
        for label, value, note in items
    )
    st.markdown(f'<div class="metric-grid">{body}</div>', unsafe_allow_html=True)


def show(fig: go.Figure, *, height: int, alt: str, legend: bool = True) -> None:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PANEL,
        font={"family": "Inter", "color": TEXT},
        margin={"l": 10, "r": 20, "t": 44, "b": 48},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "#1E252D", "bordercolor": GRID, "font": {"color": TEXT}},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, alt=alt)


def ranking_rows(results: dict[str, Any], names: dict[str, str]) -> list[dict[str, Any]]:
    adjusted = results["exploratory"]["holm_adjusted_p"]
    return [
        {
            "Score": label,
            "Mean rank percentile": round(block["mean_rank_pct"], 3),
            "95% interval": interval(block["bootstrap_ci95_mean_rank_pct"]),
            "p-value": round(block["permutation_p"], 4),
            "Holm-adjusted p": round(adjusted[key], 4),
            "Recall in top 20": f"{block['recall_at']['20']:.0%}",
        }
        for key, label in names.items()
        for block in [results["registered"]["detectors"][key]]
    ]


def ranking_chart(results: dict[str, Any], names: dict[str, str]) -> None:
    fig = go.Figure()
    for baseline, color, legend in ((False, BLUE, "Registered detector"), (True, ORANGE, "Simple baseline")):
        rows = [
            (label, results["registered"]["detectors"][key])
            for key, label in names.items()
            if key.startswith("baseline") == baseline
        ]
        means = [b["mean_rank_pct"] for _, b in rows]
        intervals = [b["bootstrap_ci95_mean_rank_pct"] for _, b in rows]
        fig.add_trace(
            go.Scatter(
                x=means,
                y=[label for label, _ in rows],
                mode="markers",
                name=legend,
                marker={"color": color, "size": 13, "line": {"color": PANEL, "width": 2}},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": [hi - m for m, (_, hi) in zip(means, intervals, strict=True)],
                    "arrayminus": [m - lo for m, (lo, _) in zip(means, intervals, strict=True)],
                    "color": color,
                    "thickness": 2,
                },
                customdata=[(interval(i), b["permutation_p"]) for i, (_, b) in zip(intervals, rows, strict=True)],
                hovertemplate="%{y}<br>mean rank %{x:.3f}<br>95% interval %{customdata[0]}<br>p = %{customdata[1]:.4f}<extra></extra>",
            )
        )
    fig.add_vline(x=0.5, line={"color": MUTED, "width": 1.5, "dash": "dash"}, annotation_text="chance = 0.5")
    fig.update_xaxes(range=[0, 1], title="Mean rank percentile of the alleged days (1 = most suspicious)")
    fig.update_yaxes(categoryorder="array", categoryarray=list(names.values())[::-1])
    show(fig, height=420, alt="Mean rank percentile with 95% intervals for each score, against chance at 0.5")


def finding_tab(results: dict[str, Any]) -> None:
    data = results["data"]
    detectors = results["registered"]["detectors"]
    score, base = detectors["scorecard_intraday"], detectors["baseline_abs_return_intraday"]
    power = injection_row(results, "A", "scorecard", 0.3)
    st.markdown(main_finding(results))
    cards(
        [
            ("Expiry days", str(data["expiry_days"]), f"{data['first_expiry']} to {data['last_expiry']}"),
            ("Scorecard", f"{score['mean_rank_pct']:.2f}", f"mean rank, p = {score['permutation_p']:.2f}"),
            ("Absolute return", f"{base['mean_rank_pct']:.2f}", f"mean rank, p = {base['permutation_p']:.4f}"),
            ("Synthetic reversals found", f"{power['power']:.0%}", "by the scorecard, at 30% added turnover"),
        ]
    )
    group = st.segmented_control(
        "Alleged pattern", ["Intraday reversal", "Close push"], default="Intraday reversal", key="ranking_group"
    )
    close = group == "Close push"
    names = CLOSE_NAMES if close else NAMES
    count = data["marking_close_labels"] if close else data["intraday_labels"]
    note = f"{count} alleged days. " + ("Too few to support a conclusion." if close else "Dots are means; lines are 95% intervals.")
    heading("Do the scores rank the alleged days high?", note)
    ranking_chart(results, names)
    st.dataframe(ranking_rows(results, names), hide_index=True, width="stretch")
    st.caption(stop_condition(results))


def days_tab() -> None:
    days = load_days()
    options = {
        "Rule scorecard, intraday": "scorecard_A",
        "Rule scorecard, close": "scorecard_B",
        "Anomaly distance, intraday": "anomaly_A",
        "Anomaly distance, close": "anomaly_B",
        "Absolute daily return": "baseline_abs_return",
        "High-low range": "baseline_range",
    }
    choice = st.selectbox("Score", list(options))
    column = options[choice]
    heading("Every expiry day, ranked", "A day that is not named is not known to be clean, and a high rank is not an accusation.")
    fig = go.Figure()
    for status, color, size in (("Not named", "#7E8994", 8), ("Alleged intraday", ORANGE, 12), ("Alleged close", AQUA, 12)):
        part = days.filter(pl.col("status") == status)
        fig.add_trace(
            go.Scatter(
                x=part["date"].to_list(),
                y=part[f"{column}_rank_pct"].to_list(),
                mode="markers",
                name=status,
                marker={"color": color, "size": size, "line": {"color": PANEL, "width": 2}},
                hovertemplate="%{x|%d %b %Y}<br>rank percentile %{y:.3f}<extra>" + status + "</extra>",
            )
        )
    fig.update_yaxes(range=[-0.02, 1.02], title="Rank percentile")
    show(fig, height=430, alt=f"Rank percentile of each expiry day by {choice}, with alleged days highlighted")

    heading("One day's features", "How unusual each measure was against the previous 20 expiry days.")
    dates = days["date"].to_list()
    named = days.filter(pl.col("status") != "Not named")["date"].to_list()
    day = st.selectbox(
        "Expiry day",
        dates,
        index=dates.index(named[0]),
        format_func=lambda d: f"{d:%d %b %Y}" + (" (alleged)" if d in named else ""),
    )
    row = days.filter(pl.col("date") == day).row(0, named=True)
    shown = {name: row[f"{key}_z"] for key, name in FEATURES.items() if row[f"{key}_z"] is not None}
    fig = go.Figure(
        go.Bar(
            x=list(shown.values()),
            y=list(shown),
            orientation="h",
            marker={"color": BLUE},
            width=0.55,
            hovertemplate="%{y}: z = %{x:.2f}<extra></extra>",
        )
    )
    fig.add_vline(x=2, line={"color": MUTED, "width": 1.5, "dash": "dash"}, annotation_text="scorecard cut-off = 2")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Robust z-score (positive = in the direction of the alleged pattern)")
    show(fig, height=470, alt=f"Feature z-scores on {day}", legend=False)
    with st.expander("All expiry days as a table"):
        st.dataframe(
            days.select("date", "status", *[f"{c}_rank_pct" for c in options.values()]), hide_index=True, width="stretch"
        )


def power_chart(results: dict[str, Any], strategy: str) -> None:
    single = "single_feature_A1" if strategy == "A" else "single_feature_B1_60"
    injection = results["exploratory"]["injection"]
    fig = go.Figure()
    for statistic, color in (("scorecard", BLUE), (single, ORANGE), ("anomaly", AQUA)):
        rows = sorted(
            (
                r
                for r in injection["rows"]
                if (r["strategy"], r["design"], r["statistic"]) == (strategy, "randomized", statistic)
            ),
            key=lambda r: r["q_fraction"],
        )
        fig.add_trace(
            go.Scatter(
                x=[f"{r['q_fraction']:.0%}" for r in rows],
                y=[r["power"] for r in rows],
                mode="lines+markers",
                name=STATISTIC_NAMES[statistic],
                line={"color": color, "width": 2},
                marker={"size": 9, "line": {"color": PANEL, "width": 2}},
                customdata=[interval(r["power_ci95"]) for r in rows],
                hovertemplate="%{y:.1%} flagged (95% interval %{customdata})<extra>%{fullData.name}</extra>",
            )
        )
    limit = injection["alpha"]
    fig.add_hline(y=limit, line={"color": MUTED, "width": 1.5, "dash": "dash"}, annotation_text=f"false-positive limit = {limit:.0%}")
    fig.update_yaxes(range=[0, 0.5], tickformat=".0%", title="Synthetic footprints flagged")
    # Without an explicit type Plotly parses "30%" as the number 30 and drops the labels.
    fig.update_xaxes(type="category", title="Added turnover, share of the traded window")
    fig.update_layout(hovermode="x unified")
    show(fig, height=400, alt="Share of synthetic footprints flagged by size, at one false-positive rate")


def robustness_tab(results: dict[str, Any]) -> None:
    heading(
        "Could the detectors find a footprint that is really there?",
        "Synthetic footprints added to real expiry days with random direction and timing. The price impact is assumed, not estimated.",
    )
    pattern = st.segmented_control(
        "Injected pattern", ["Intraday reversal", "Close push"], default="Intraday reversal", key="injected"
    )
    power_chart(results, "B" if pattern == "Close push" else "A")

    heading("Placebos and confounds", "Where the alleged days rank among ordinary days, on NIFTY for the same dates, and after controls.")
    rows = []
    for name, checks in results["registered"]["validity"].items():
        cross, confound = checks["cross_index_placebo"], checks["confound_residual"]
        residual = confound.get("residual_label_metrics", {})
        rows.append(
            {
                "Score": name.replace("_", " "),
                "Percentile among ordinary days": round(checks["nonexpiry_placebo"]["mean_labeled_percentile"], 2),
                "Mean rank on NIFTY": f"{cross['mean_rank_pct']:.2f} (p = {cross['permutation_p']:.2f})" if cross["available"] else cross["reason"],
                "Mean rank after controls": f"{residual['mean_rank_pct']:.2f} (p = {residual['permutation_p']:.2f})" if residual else confound["reason"],
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch")

    heading("Days flagged at 5%", "Against ordinary trading days, before and after correcting for testing many days.")
    st.dataframe(
        [
            {
                "Score": name.replace("_", " "),
                "Flagged": f"{r['flagged_uncorrected']} of {r['n_expiry_days']}",
                "After correction": r["flagged_after_benjamini_hochberg"],
                "False positives on held-out ordinary days": f"{r['placebo_false_positive_rate_held_out']:.1%}",
            }
            for name, r in results["exploratory"]["flagged_days"].items()
        ],
        hide_index=True,
        width="stretch",
    )

    heading("Other parameter choices", "Scorecard result for the intraday days under each setting.")
    st.dataframe(
        [
            {
                "Setting": f"{r['parameter'].replace('_', ' ')}: {r['setting']}",
                "In the registered plan": "yes" if r["registered"] else "no",
                "Mean rank percentile": round(r["scorecard_intraday"]["mean_rank_pct"], 3),
                "p-value": round(r["scorecard_intraday"]["permutation_p"], 3),
            }
            for r in load_json("sensitivity_banknifty.json")["rows"]
        ],
        hide_index=True,
        width="stretch",
    )


def method_tab(results: dict[str, Any]) -> None:
    data = results["data"]
    st.markdown(
        f"""
**Data.** {data['minute_bars_total']:,} one-minute bars for index members and indices, plus NSE end-of-day files.
Index membership is the membership of each day, and weights are estimated from the previous 20 days.

**Labels.** {data['intraday_labels']} intraday and {data['marking_close_labels']} close days from Table 44 of
[SEBI's interim order]({ORDER}). SEBI chose them for high profit, so they are not a random sample.

**Plan.** Features, thresholds and tests were frozen before the first evaluation. The labels were already
public by then, and no outside party holds a timestamp, so treat it as a frozen plan rather than an
independent pre-registration. Later analyses are marked exploratory.

**Why no price charts?** Upstox's terms do not allow its data to be shown to others, so this site carries only
daily statistics computed from it.

[Code]({REPO}) · [Full report]({REPO}/blob/master/docs/REPORT.md) ·
[Departures from the plan]({REPO}/blob/master/docs/DEVIATIONS.md) ·
[Frozen plan]({REPO}/blob/master/docs/PREREGISTRATION.md)
"""
    )


def main() -> None:
    css = (ROOT / "app" / "brutalist.css").read_text(encoding="utf-8")
    logo = (ROOT / "app" / "assets" / "expiry-sentinel-logo.svg").read_text(encoding="utf-8")
    results = load_json("results.json")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.markdown(
        f'<header class="masthead"><div class="masthead-logo">{logo}</div><div>'
        "<h1>Expiry Sentinel</h1><p>Can public market data pick out the BANKNIFTY expiry days "
        "that India's regulator says were manipulated?</p></div></header>"
        f'<div class="warning-strip">{html.escape(LIMITATION)}</div>',
        unsafe_allow_html=True,
    )
    finding, days, robustness, method = st.tabs(["Finding", "Expiry days", "Robustness", "Method and data"])
    with finding:
        finding_tab(results)
    with days:
        days_tab()
    with robustness:
        robustness_tab(results)
    with method:
        method_tab(results)


main()
