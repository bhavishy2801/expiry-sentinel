"""Compare version 1.0's published numbers with the corrected ones and explain each change.

Three stages separate the causes:
  published   version 1.0 output, from results/v1/
  evaluation  corrected evaluation code on version 1.0's feature table (read from git)
  features    corrected evaluation code on the corrected feature table

Run from a full git clone after `sentinel reproduce`: python scripts/compare_v1.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from expiry_sentinel.config import Settings
from expiry_sentinel.evaluate.run import evaluate_index
from expiry_sentinel.storage import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
V1_COMMIT = "8dd67b9"
TABLE = "data/features/index=BANKNIFTY/features.parquet"


def load(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def evaluate_v1_features() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        target = root / TABLE
        target.parent.mkdir(parents=True)
        target.write_bytes(subprocess.run(["git", "show", f"{V1_COMMIT}:{TABLE}"], cwd=ROOT, capture_output=True, check=True).stdout)
        for name in ("data/labels/sebi_js_interim_order.csv", "docs/PREREGISTRATION.md"):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / name, root / name)
        return evaluate_index("BANKNIFTY", settings=Settings(project_root=root), n_refits=1)


def power(rows: list[dict[str, Any]], q: float, **match: str) -> dict[str, Any]:
    return next(r for r in rows if r["q_fraction"] == q and all(r[k] == v for k, v in match.items()))


def main() -> None:
    old, new = load("v1/tier1_banknifty.json"), load("evaluation_banknifty.json")
    middle = evaluate_v1_features()
    rows: list[dict[str, Any]] = []

    def add(metric: str, before: Any, evaluation: Any, after: Any, why: str) -> None:
        rows.append({"metric": metric, "published_v1": before, "evaluation_fixes_only": evaluation, "all_fixes": after, "why": why})

    exact = "Exact weight solver and corrected trading-day calendar move the residual-based features slightly."
    for name in ("scorecard_intraday", "anomaly_intraday", "pu_A_05"):
        blocks = [old["detectors"][name], middle["registered"]["detectors"][name], new["registered"]["detectors"][name]]
        add(f"{name}: mean rank percentile", *[b["mean_rank_pct"] for b in blocks], exact)
        add(f"{name}: permutation p", *[b["permutation_p"] for b in blocks], exact)
    blocks = [p["detectors"] for p in (old, middle["registered"], new["registered"])]
    add(
        "baseline_abs_return_intraday: mean rank percentile",
        *[b["baseline_abs_return_intraday"]["mean_rank_pct"] for b in blocks],
        "Uses only the index's own prices, which did not change.",
    )
    add(
        "scorecard_intraday: recall in top 20",
        *[b["scorecard_intraday"]["recall_at"]["20"] for b in blocks],
        "Ties are averaged instead of being broken by calendar order.",
    )

    checks = [p["registered"]["validity"]["scorecard_intraday"] for p in (middle, new)]
    add(
        "scorecard_intraday: percentile among ordinary days",
        old["validity"]["intraday_nonexpiry_placebo"]["mean_labeled_percentile"],
        *[c["nonexpiry_placebo"]["mean_labeled_percentile"] for c in checks],
        "Ties no longer count as wins. The old value suggested a separation that is not there.",
    )
    before = old["validity"]["intraday_confound_residual"]["residual_label_metrics"]
    add(
        "scorecard_intraday: days used in confound check",
        before["n_population"],
        *[c["confound_residual"]["n_used"] for c in checks],
        "One unpriced stock no longer erases the day's market return.",
    )
    add(
        "scorecard_intraday: mean rank after controls",
        before["mean_rank_pct"],
        *[c["confound_residual"]["residual_label_metrics"]["mean_rank_pct"] for c in checks],
        "All days and all collected registered controls are used; the unregistered range control is removed.",
    )
    injection = load("injection_banknifty.json")["rows"]
    for strategy, feature in (("A", "A1"), ("B", "B1_60")):
        v1 = power(load(f"v1/injection_{strategy}_power.json")["rows"], 0.30)
        same = power(injection, 0.30, strategy=strategy, design="registered", statistic=f"single_feature_{feature}")
        full = power(injection, 0.30, strategy=strategy, design="registered", statistic="scorecard")
        add(
            f"Injection, strategy {strategy}: single feature {feature}, 30% size, quiet days",
            v1["power"],
            None,
            same["power"],
            "Cut-off now set on all expiry days, and the quantity is scaled by the window's share of the day.",
        )
        add(
            f"Injection, strategy {strategy}: scorecard, 30% size, quiet days",
            None,
            None,
            full["power"],
            "Version 1.0 never tested a detector, only the single feature.",
        )
    atomic_write_json(ROOT / "results" / "before_after.json", {"v1_commit": V1_COMMIT, "rows": rows})

    def cell(value: Any) -> str:
        return "not measured" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)

    lines = [
        "# What changed since version 1.0",
        "",
        "Generated by `python scripts/compare_v1.py` from `results/v1/` and the current results. The middle",
        "column runs the corrected evaluation on version 1.0's own feature table, which separates the two",
        "kinds of fix. The bugs themselves are listed in [DEVIATIONS.md](DEVIATIONS.md).",
        "",
        "| Metric | Version 1.0 | Evaluation fixes only | All fixes | Why |",
        "|---|---:|---:|---:|---|",
    ]
    lines += [
        f"| {r['metric']} | {cell(r['published_v1'])} | {cell(r['evaluation_fixes_only'])} | {cell(r['all_fixes'])} | {r['why']} |"
        for r in rows
    ]
    (ROOT / "docs" / "CHANGES_SINCE_V1.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
