"""Typer command-line interface for Expiry Sentinel."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import polars as pl
import typer

from expiry_sentinel.config import get_settings
from expiry_sentinel.evaluate.run import (
    evaluate_index,
    load_feature_table,
    run_nifty_may2025_holdout,
)
from expiry_sentinel.ingest.orchestrate import ingest_index_universe
from expiry_sentinel.report.build import build_report
from expiry_sentinel.reproduce import build_features, reproduce_all
from expiry_sentinel.simulate.inject import run_injection

app = typer.Typer(
    name="sentinel",
    help="Public-data expiry-day pattern research. Outputs never attribute trading to any party.",
    no_args_is_help=True,
)
WORKERS = typer.Option(max(1, min(4, (os.cpu_count() or 2) // 2)), "--workers", min=1)


def _echo_json(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


@app.command()
def ingest(
    index: str = typer.Option(..., "--index", help="BANKNIFTY or NIFTY"),
    from_date: str = typer.Option(..., "--from", help="YYYY-MM-DD"),
    to_date: str = typer.Option(..., "--to", help="YYYY-MM-DD"),
    refresh: bool = typer.Option(False, "--refresh"),
    skip_bhavcopy: bool = typer.Option(False, "--skip-bhavcopy"),
    missing_only: bool = typer.Option(False, "--missing-only", help="Skip symbols already stored for this range."),
) -> None:
    """Download market data into local parquet files (about one request per second)."""

    _echo_json(
        ingest_index_universe(
            index.upper(),
            date.fromisoformat(from_date),
            date.fromisoformat(to_date),
            settings=get_settings(),
            refresh=refresh,
            include_bhavcopy=not skip_bhavcopy,
            missing_only=missing_only,
            log=lambda msg: typer.echo(msg),
        )
    )


@app.command()
def features(index: str = typer.Option(..., "--index"), workers: int = WORKERS) -> None:
    """Rebuild one index's feature table for the study period from local raw data."""

    _echo_json({"rows": build_features(index.upper(), get_settings(), workers=workers)})


@app.command()
def evaluate(
    index: str = typer.Option("BANKNIFTY", "--index"),
    freeze_check: bool = typer.Option(True, "--freeze-check/--no-freeze-check"),
) -> None:
    """Run the pre-registered evaluation and the exploratory analyses from the feature table."""

    payload = evaluate_index(index.upper(), settings=get_settings(), freeze_check=freeze_check)
    _echo_json(payload["population"])


@app.command()
def holdout() -> None:
    """Score the May 2025 NIFTY expiries with the fixed scorecard."""

    _echo_json(run_nifty_may2025_holdout(get_settings())["scorecard_marking_close"])


@app.command()
def inject(index: str = typer.Option("BANKNIFTY", "--index"), workers: int = WORKERS) -> None:
    """Measure detection power by adding synthetic footprints to real expiry days (needs raw data)."""

    payload = run_injection(index, settings=get_settings(), workers=workers)
    _echo_json({"rows": len(payload["rows"])})  # type: ignore[arg-type]


@app.command()
def sensitivity(index: str = typer.Option("BANKNIFTY", "--index")) -> None:
    """Re-run the rank evaluation under other parameter choices."""

    from expiry_sentinel.evaluate.sensitivity import run_sensitivity

    payload = run_sensitivity(index, settings=get_settings())
    _echo_json({"rows": len(payload["rows"])})  # type: ignore[arg-type]


@app.command()
def qa() -> None:
    """Write a data-quality report for the local raw data and feature tables (needs raw data)."""

    from expiry_sentinel.evaluate.qa import write_qa_report

    typer.echo(str(write_qa_report(get_settings())))


@app.command()
def report() -> None:
    """Regenerate docs/REPORT.md and its figures from the results files."""

    typer.echo(str(build_report(get_settings())))


@app.command()
def reproduce(
    from_features: bool = typer.Option(
        False, "--from-features", help="Skip steps that need raw data; use the committed feature tables."
    ),
    workers: int = WORKERS,
) -> None:
    """Reproduce every result, figure and report in one run."""

    reproduce_all(get_settings(), from_features=from_features, workers=workers, log=lambda m: typer.echo(m))


@app.command()
def demo(
    out: str = typer.Option("demo_output", "--out", help="Folder for the synthetic project."),
    workers: int = WORKERS,
) -> None:
    """Run the whole pipeline on SYNTHETIC data with planted footprints. No downloads needed."""

    from expiry_sentinel.simulate.demo import run_demo

    _echo_json(run_demo(Path(out), repo_root=get_settings().project_root, workers=workers))


@app.command()
def day(
    day: str = typer.Argument(..., help="YYYY-MM-DD"),
    index: str = typer.Option("BANKNIFTY", "--index"),
) -> None:
    """Print one day's feature z-scores. A high value is a market pattern, not an accusation."""

    df = load_feature_table(get_settings(), index).filter(pl.col("date") == date.fromisoformat(day))
    if df.height == 0:
        raise typer.BadParameter(f"no feature row for {day} {index}")
    row = df.row(0, named=True)
    _echo_json({k: v for k, v in row.items() if k in {"date", "index", "day_type", "changepoint_time"} or k.endswith("_z")})


def main() -> None:
    app()


if __name__ == "__main__":
    main()
