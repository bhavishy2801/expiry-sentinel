"""Typer command-line interface for Expiry Sentinel."""

from __future__ import annotations

import json
from datetime import date

import polars as pl
import typer

from expiry_sentinel.config import get_settings
from expiry_sentinel.evaluate.run import evaluate_index, run_nifty_may2025_holdout
from expiry_sentinel.features.pipeline import compute_feature_table, write_feature_table
from expiry_sentinel.ingest.orchestrate import ingest_index_universe
from expiry_sentinel.report.build import build_report
from expiry_sentinel.simulate.inject import power_curve
from expiry_sentinel.storage import atomic_write_json

app = typer.Typer(
    name="sentinel",
    help="Public-data expiry-day pattern surveillance research. Outputs never attribute trading to any party.",
    no_args_is_help=True,
)


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def _echo_json(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command()
def ingest(
    index: str = typer.Option(..., "--index", help="BANKNIFTY or NIFTY"),
    from_date: str = typer.Option(..., "--from", help="YYYY-MM-DD"),
    to_date: str = typer.Option(..., "--to", help="YYYY-MM-DD"),
    tier: int = typer.Option(1, "--tier", min=1, max=3),
    refresh: bool = typer.Option(False, "--refresh"),
    skip_bhavcopy: bool = typer.Option(False, "--skip-bhavcopy"),
) -> None:
    """Ingest public market data into cached hive-partitioned parquet."""

    settings = get_settings()
    stats = ingest_index_universe(
        index.upper(),
        _parse_date(from_date),
        _parse_date(to_date),
        tier=tier,
        settings=settings,
        refresh=refresh,
        include_bhavcopy=not skip_bhavcopy,
        log=lambda msg: typer.echo(msg),
    )
    _echo_json(stats)


@app.command()
def features(
    index: str = typer.Option(..., "--index"),
    from_date: str = typer.Option("2022-01-01", "--from"),
    to_date: str = typer.Option("2026-11-30", "--to"),
    baseline_window: int = typer.Option(20, "--baseline-window"),
) -> None:
    """Build the merged Strategy A/B feature table."""

    df = compute_feature_table(
        index.upper(),
        _parse_date(from_date),
        _parse_date(to_date),
        settings=get_settings(),
        baseline_window=baseline_window,
    )
    path = write_feature_table(df, index.upper(), settings=get_settings())
    _echo_json({"rows": df.height, "path": str(path) if path else None})


@app.command()
def score(
    index: str = typer.Option(..., "--index"),
    detector: str = typer.Option(..., "--detector", help="scorecard, anomaly, or pu"),
    tier: int = typer.Option(1, "--tier"),
) -> None:
    """Score feature rows with one detector and write a parquet artifact."""

    settings = get_settings()
    path = settings.feature_dir / f"index={index.upper()}" / "features.parquet"
    if not path.exists():
        raise typer.BadParameter(f"missing feature table {path}")
    df = pl.read_parquet(path)
    if detector == "scorecard":
        from expiry_sentinel.detect.scorecard import scorecard_scores

        out = scorecard_scores(df, tier=tier)
    elif detector == "anomaly":
        from expiry_sentinel.detect.anomaly import anomaly_scores

        out = anomaly_scores(df, tier=tier)
    elif detector == "pu":
        from expiry_sentinel.detect.pu import pu_scores
        from expiry_sentinel.evaluate.run import load_labels

        labels = load_labels(settings)
        label_dates = labels.filter(pl.col("index").eq(index.upper())).get_column("date").to_list()
        out_a = pu_scores(df, label_dates, strategy="A", tier=tier)
        out_b = pu_scores(df, label_dates, strategy="B", tier=tier)
        out = out_a.join(out_b, on=["date", "index"], how="full", coalesce=True)
    else:
        raise typer.BadParameter("detector must be scorecard, anomaly or pu")
    settings.results_dir.mkdir(exist_ok=True)
    target = settings.results_dir / f"{index.lower()}_{detector}_scores.parquet"
    out.write_parquet(target)
    _echo_json({"rows": out.height, "path": str(target)})


@app.command()
def evaluate(
    index: str = typer.Option("BANKNIFTY", "--index"),
    tier: int = typer.Option(1, "--tier"),
    freeze_check: bool = typer.Option(False, "--freeze-check"),
    n_permutations: int = typer.Option(10_000, "--n-permutations"),
    n_bootstrap: int = typer.Option(10_000, "--n-bootstrap"),
    holdout: bool = typer.Option(False, "--holdout", help="Score only the frozen May-2025 holdout window."),
) -> None:
    """Run the frozen ranking evaluation."""

    from datetime import date as date_type

    kwargs: dict[str, object] = {}
    if holdout:
        kwargs = {
            "start": date_type(2025, 5, 1),
            "end": date_type(2025, 5, 31),
            "output_name": f"tier{tier}_{index.lower()}_holdout_may2025.json",
        }
    payload = evaluate_index(
        index.upper(),
        settings=get_settings(),
        tier=tier,
        freeze_check=freeze_check,
        n_permutations=n_permutations,
        n_bootstrap=n_bootstrap,
        **kwargs,  # type: ignore[arg-type]
    )
    detectors = payload.get("detectors", {})
    _echo_json({"detectors": len(detectors) if isinstance(detectors, dict) else 0, "population": payload["population"]})


@app.command()
def inject(
    strategy: str = typer.Option(..., "--strategy", help="A or B"),
    q: float = typer.Option(0.10, "--q"),
    n: int = typer.Option(200, "--n"),
) -> None:
    """Run label-independent synthetic injection power analysis."""

    if strategy.upper() not in {"A", "B"}:
        raise typer.BadParameter("strategy must be A or B")
    rows = power_curve(strategy=strategy.upper(), q_values=(q,), n=n)  # type: ignore[arg-type]
    settings = get_settings()
    settings.results_dir.mkdir(exist_ok=True)
    path = settings.results_dir / f"injection_{strategy.upper()}_q{str(q).replace('.', '_')}.json"
    atomic_write_json(path, {"rows": rows, "semantics": "feature-level power; no attribution"})
    _echo_json({"rows": rows, "path": str(path)})


@app.command()
def sensitivity(
    index: str = typer.Option("BANKNIFTY", "--index"),
    windows: str = typer.Option("10,20,40", "--windows"),
    n_permutations: int = typer.Option(2_000, "--n-permutations"),
    changepoint: bool = typer.Option(True, "--changepoint/--no-changepoint"),
) -> None:
    """Run the pre-registered baseline and changepoint sensitivity grids."""

    from expiry_sentinel.evaluate.sensitivity import (
        baseline_window_sensitivity,
        changepoint_window_sensitivity,
    )

    parsed = tuple(int(x.strip()) for x in windows.split(",") if x.strip())
    payload = baseline_window_sensitivity(
        index.upper(), settings=get_settings(), windows=parsed, n_permutations=n_permutations
    )
    artifacts = [f"results/sensitivity_{index.lower()}_baselines.json"]
    baseline_rows = payload.get("rows", [])
    row_count = len(baseline_rows) if isinstance(baseline_rows, list) else 0
    if changepoint:
        cp_payload = changepoint_window_sensitivity(
            index.upper(), settings=get_settings(), n_permutations=n_permutations
        )
        artifacts.append(f"results/sensitivity_{index.lower()}_changepoint.json")
        cp_rows = cp_payload.get("rows", [])
        row_count += len(cp_rows) if isinstance(cp_rows, list) else 0
    _echo_json({"rows": row_count, "artifacts": artifacts})


@app.command()
def qa(
    index: str = typer.Option("BANKNIFTY", "--index"),
) -> None:
    """Write a data-quality report for cached minute bars and features."""

    from expiry_sentinel.evaluate.qa import write_qa_report

    path = write_qa_report(get_settings(), index=index.upper())
    typer.echo(str(path))


@app.command()
def holdout() -> None:
    """Score the frozen NIFTY May 2025 out-of-index/out-of-time holdout once."""

    payload = run_nifty_may2025_holdout(get_settings())
    typer.echo(str(get_settings().results_dir / "holdout_nifty_may2025.json"))
    _echo_json(payload.get("scorecard_marking_close"))


@app.command()
def report() -> None:
    """Generate docs/REPORT.md from machine-generated artifacts."""

    path = build_report(get_settings())
    typer.echo(str(path))


@app.command()
def day(
    day: str = typer.Argument(..., help="YYYY-MM-DD"),
    index: str = typer.Option(..., "--index"),
) -> None:
    """Print a one-day non-attributive feature explanation."""

    settings = get_settings()
    target = _parse_date(day)
    path = settings.feature_dir / f"index={index.upper()}" / "features.parquet"
    if not path.exists():
        raise typer.BadParameter(f"missing feature table {path}")
    df = pl.read_parquet(path).filter(pl.col("date").eq(target))
    if df.height == 0:
        raise typer.BadParameter(f"no feature row for {target} {index}")
    row = df.row(0, named=True)
    interesting = {
        key: row.get(key)
        for key in [
            "date",
            "index",
            "day_type",
            "changepoint_time",
            "changepoint_pre_residual",
            "changepoint_post_residual",
            "A1_z",
            "A2_z",
            "A3_z",
            "A4_z",
            "A5_z",
            "A8_z",
            "B1_60_z",
            "B1_30_z",
            "B2_z",
            "B3_z",
            "B4_z",
            "B5_z",
            "B7_z",
        ]
        if key in row
    }
    typer.echo(
        "Public-data pattern summary only; alleged means alleged, and this output never attributes "
        "trading to any person or entity."
    )
    _echo_json(interesting)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
