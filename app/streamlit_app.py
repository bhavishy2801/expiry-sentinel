"""Streamlit dashboard for Expiry Sentinel."""

from __future__ import annotations

from pathlib import Path

import plotly.express as px
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FEATURES = ROOT / "data" / "features"

BANNER = (
    "SEBI's order is an ex-parte interim order containing **allegations**, not final findings. "
    "This dashboard shows public-data patterns **consistent with** alleged strategies. Public data "
    "cannot identify who traded. High scores are not accusations, compliance conclusions, trading "
    "signals or investment advice."
)

st.set_page_config(page_title="Expiry Sentinel", layout="wide")
st.title("Expiry Sentinel")
st.warning(BANNER)


def read_optional(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pl.read_parquet(path)
    except Exception as exc:
        st.error(f"Could not read {path}: {exc}")
        return None


feature_files = sorted(FEATURES.glob("index=*/features.parquet"))
score_files = sorted(RESULTS.glob("*_scored.parquet")) + sorted(RESULTS.glob("*_scores.parquet"))

page = st.sidebar.radio("View", ["Calendar", "Day", "Evaluation"])
if page == "Calendar":
    st.header("Expiry-day score calendar")
    if not score_files:
        st.info("No scored parquet artifacts found. Run `sentinel evaluate` or `sentinel score`.")
    else:
        selected = st.selectbox("Artifact", score_files, format_func=lambda p: p.name)
        df = read_optional(selected)
        if df is not None and df.height:
            score_cols = [c for c in df.columns if c.endswith("_score")]
            score_col = st.selectbox("Score", score_cols)
            plot_df = df.select(["date", "index", score_col]).drop_nulls().to_pandas()
            fig = px.scatter(
                plot_df,
                x="date",
                y=score_col,
                color="index",
                title=f"{score_col} by day",
                hover_data=["index"],
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df.sort("date", descending=True).head(100).to_pandas(), use_container_width=True)

elif page == "Day":
    st.header("One-day explanation")
    if not feature_files:
        st.info("No feature tables found. Run `sentinel features` first.")
    else:
        selected = st.selectbox("Feature table", feature_files, format_func=lambda p: p.parts[-2])
        df = read_optional(selected)
        if df is not None and df.height:
            dates = sorted(df.get_column("date").unique().to_list())
            day = st.selectbox("Day", dates)
            row = df.filter(pl.col("date") == day).row(0, named=True)
            st.write(
                "Plain-language meaning: high positive z-scores indicate a stronger than usual "
                "public-data pattern consistent with an alleged footprint; they never identify a trader."
            )
            cols = st.columns(3)
            with cols[0]:
                st.metric("Changepoint", str(row.get("changepoint_time", "—")))
                st.metric("A1 z", f"{row.get('A1_z') or 0:.2f}" if row.get("A1_z") is not None else "—")
            with cols[1]:
                st.metric("B1 60m z", f"{row.get('B1_60_z') or 0:.2f}" if row.get("B1_60_z") is not None else "—")
                st.metric("B4 reversal z", f"{row.get('B4_z') or 0:.2f}" if row.get("B4_z") is not None else "—")
            with cols[2]:
                st.metric("Missing share", f"{row.get('missing_share', 0):.1%}")
                st.metric("Beta", f"{row.get('beta', 0):.2f}")
            feature_cols = [c for c in df.columns if c.endswith("_z") and c[0] in {"A", "B"}]
            table = [{"feature": c, "z": row.get(c)} for c in feature_cols]
            st.dataframe(table, use_container_width=True)
            st.json({k: row.get(k) for k in ["date", "index", "day_type", "changepoint_time", "settlement_value"]})

else:
    st.header("Evaluation artifacts")
    json_files = sorted(RESULTS.glob("tier*.json"))
    if not json_files:
        st.info("No evaluation JSON files found. Run `sentinel evaluate --freeze-check`.")
    else:
        selected = st.selectbox("Evaluation", json_files, format_func=lambda p: p.name)
        import json

        payload = json.loads(selected.read_text(encoding="utf-8"))
        st.write(payload.get("metadata", {}))
        rows = []
        for name, result in payload.get("detectors", {}).items():
            rows.append(
                {
                    "detector": name,
                    "labels": result.get("label_group"),
                    "mean_rank_pct": result.get("mean_rank_pct"),
                    "median_rank_pct": result.get("median_rank_pct"),
                    "recall@10": result.get("recall_at", {}).get("10"),
                    "recall@20": result.get("recall_at", {}).get("20"),
                    "recall@30": result.get("recall_at", {}).get("30"),
                    "permutation_p": result.get("permutation_p"),
                    "auroc_lower_bound": result.get("auroc_unlabeled_negative_lower_bound"),
                }
            )
        st.dataframe(rows, use_container_width=True)
        chart_rows = [r for r in rows if isinstance(r.get("mean_rank_pct"), (int, float))]
        if chart_rows:
            fig = px.bar(chart_rows, x="detector", y="mean_rank_pct", title="Mean label rank percentile")
            fig.add_hline(y=0.5, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)

st.caption(BANNER)
