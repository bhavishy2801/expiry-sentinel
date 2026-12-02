"""Machine-generated report figures. No numeric figure content is hand-entered."""

from __future__ import annotations

import json
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import polars as pl

from expiry_sentinel.config import Settings


def _write(fig: go.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn", full_html=True)
    return f"../results/figures/{path.name}"


def build_report_figures(settings: Settings, tier1: dict | None) -> list[str]:
    """Write available evaluation/injection figures and return markdown link lines."""

    out = settings.results_dir / "figures"
    links: list[str] = []

    scored_path = settings.results_dir / "tier1_banknifty_scored.parquet"
    if scored_path.exists():
        df = pl.read_parquet(scored_path)
        try:
            labels = pl.read_csv(settings.labels_path).with_columns(pl.col("date").str.to_date())
            bank = labels.filter(pl.col("index").eq("BANKNIFTY"))
            intraday = set(bank.filter(pl.col("strategy").eq("intraday")).get_column("date").to_list())
            close = set(bank.filter(pl.col("strategy").eq("marking_close")).get_column("date").to_list())
            df = df.with_columns(
                pl.col("date").is_in(intraday).alias("labeled_intraday"),
                pl.col("date").is_in(close).alias("labeled_marking_close"),
            )
            for column, flag, name in (
                ("scorecard_A_score", "labeled_intraday", "scorecard_intraday_scores.html"),
                ("scorecard_B_score", "labeled_marking_close", "scorecard_close_scores.html"),
            ):
                if column in df.columns:
                    plot_df = df.select(["date", column, flag]).drop_nulls().to_pandas()
                    fig = px.scatter(
                        plot_df,
                        x="date",
                        y=column,
                        color=flag,
                        title=f"{column}: red points are SEBI-label dates (allegations only)",
                    )
                    fig.update_layout(showlegend=True)
                    links.append(f"[{name}]({_write(fig, out / name)})")
        except Exception:
            pass

    if tier1 and tier1.get("detectors"):
        rows = []
        for name, result in tier1.get("detectors", {}).items():
            if isinstance(result, dict) and isinstance(result.get("mean_rank_pct"), (int, float)):
                rows.append(
                    {
                        "detector": name,
                        "mean_rank_pct": result["mean_rank_pct"],
                        "median_rank_pct": result.get("median_rank_pct"),
                        "label_group": result.get("label_group", ""),
                    }
                )
        if rows:
            fig = px.bar(rows, x="detector", y="mean_rank_pct", color="label_group", title="Mean labeled-day rank percentile")
            fig.add_hline(y=0.5, line_dash="dash")
            links.append(f"[detector mean rank summary]({_write(fig, out / 'detector_mean_rank.html')})")

    injection_rows = []
    for path in sorted(settings.results_dir.glob("injection_*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            injection_rows.extend(payload.get("rows", []))
        except Exception:
            continue
    if injection_rows:
        fig = px.line(
            injection_rows,
            x="q_fraction",
            y="power",
            color="strategy",
            markers=True,
            title="Synthetic injection power by participation rate",
        )
        fig.update_yaxes(range=[0, 1])
        links.append(f"[injection power curve]({_write(fig, out / 'injection_power.html')})")
    return links
