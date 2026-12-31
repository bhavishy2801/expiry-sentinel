"""Static SVG figures drawn directly from the results files. No number is typed by hand."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any

INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
FONT = "font-family='Segoe UI, Helvetica, Arial, sans-serif'"

DETECTOR_LABELS = {
    "scorecard_intraday": "Rule scorecard",
    "anomaly_intraday": "Robust anomaly distance",
    "pu_A_05": "Positive-unlabeled classifier",
    "baseline_turnover_intraday": "Turnover z-score",
    "baseline_range_intraday": "High-low range",
    "baseline_abs_return_intraday": "Absolute daily return",
}


def _text(x: float, y: float, body: str, *, size: int = 13, fill: str = INK, anchor: str = "start", weight: int = 400) -> str:
    return (
        f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' "
        f"font-weight='{weight}'>{escape(body)}</text>"
    )


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str, width: float = 1, dash: str = "") -> str:
    extra = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{stroke}' stroke-width='{width}'{extra}/>"


def _dot(x: float, y: float, r: float, fill: str) -> str:
    return f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r}' fill='{fill}' stroke='{SURFACE}' stroke-width='2'/>"


def _document(width: int, height: int, title: str, parts: list[str]) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='{width}' height='{height}' "
        f"role='img' aria-label='{escape(title, quote=True)}' {FONT}>"
        f"<rect width='{width}' height='{height}' fill='{SURFACE}'/>" + "".join(parts) + "</svg>\n"
    )


def ranking_figure(evaluation: dict[str, Any]) -> str:
    """Mean rank percentile of the labeled intraday days, with every labeled day shown."""

    detectors = evaluation["registered"]["detectors"]
    n_labels = evaluation["population"]["intraday_labels"]
    n_days = evaluation["population"]["expiry_days"]
    width, left, right, top, row = 860, 230, 690, 112, 46
    height = top + row * len(DETECTOR_LABELS) + 62

    def x(value: float) -> float:
        return left + value * (right - left)

    title = "No registered detector ranks the alleged days significantly above chance"
    parts = [
        _text(24, 34, title, size=18, weight=600),
        _text(24, 56, f"Rank percentile of {n_labels} alleged intraday days among {n_days} BANKNIFTY expiries (1 = most suspicious)", fill=MUTED),
        _dot(30, 80, 5, BLUE), _text(42, 84, "registered detector", size=12, fill=MUTED),
        _dot(172, 80, 5, ORANGE), _text(184, 84, "simple baseline", size=12, fill=MUTED),
        _line(290, 80, 318, 80, MUTED, 2), _text(326, 84, "95% bootstrap interval of the mean", size=12, fill=MUTED),
        _line(545, 75, 545, 85, MUTED, 1.5), _text(553, 84, "one alleged day (ties overlap)", size=12, fill=MUTED),
    ]
    bottom = top + row * len(DETECTOR_LABELS)
    for tick in (0, 0.25, 0.5, 0.75, 1):
        if tick != 0.5:
            parts.append(_line(x(tick), top - 8, x(tick), bottom, GRID))
        parts.append(_text(x(tick), bottom + 20, f"{tick:g}", size=12, fill=MUTED, anchor="middle"))
    parts.append(_line(x(0.5), top - 8, x(0.5), bottom, MUTED, 1.5, "6 4"))
    parts.append(_text(x(0.5), bottom + 40, "chance = 0.5", size=12, fill=MUTED, anchor="middle"))
    parts.append(_text(right + 24, top - 12, "mean", size=12, fill=MUTED))
    parts.append(_text(right + 84, top - 12, "p-value", size=12, fill=MUTED))
    for i, (key, label) in enumerate(DETECTOR_LABELS.items()):
        block = detectors[key]
        y = top + row * i + row / 2
        color = ORANGE if key.startswith("baseline") else BLUE
        parts.append(_text(24, y + 5, label))
        parts += [_line(x(r), y - 9, x(r), y + 9, "#b9b9b9", 1.5) for r in block["label_rank_percentiles"]]
        low, high = block["bootstrap_ci95_mean_rank_pct"]
        parts.append(_line(x(low), y, x(high), y, color, 2))
        parts.append(_dot(x(block["mean_rank_pct"]), y, 7, color))
        parts.append(_text(right + 24, y + 5, f"{block['mean_rank_pct']:.2f}"))
        parts.append(_text(right + 84, y + 5, f"{block['permutation_p']:.4f}"))
    return _document(width, height, title, parts)


POWER_SERIES = {
    strategy: (
        ("scorecard", "Rule scorecard", BLUE),
        ("anomaly", "Anomaly distance", AQUA),
        (f"single_feature_{feature}", "Single feature shaped like the footprint", ORANGE),
    )
    for strategy, feature in (("A", "A1"), ("B", "B1_60"))
}
POWER_AXIS_MAX = 0.5


def power_figure(injection: dict[str, Any]) -> str:
    """Detection rate of synthetic footprints by size, at one false-positive rate."""

    rows = [r for r in injection["rows"] if r["design"] == "randomized"]
    sizes = sorted({r["q_fraction"] for r in rows})
    width, height, top, bottom = 860, 412, 126, 332
    title = "Most synthetic footprints are missed at every size tested"
    parts = [
        _text(24, 34, title, size=18, weight=600),
        _text(24, 56, f"Share of synthetic footprints flagged, with every score held to at most {injection['alpha']:.0%} false positives", fill=MUTED),
    ]
    cursor = 30.0
    for _, label, color in POWER_SERIES["A"]:
        parts += [_line(cursor, 80, cursor + 22, 80, color, 2), _text(cursor + 30, 84, label, size=12, fill=MUTED)]
        cursor += 52 + 6.3 * len(label)
    parts += [_line(cursor, 80, cursor + 22, 80, MUTED, 1.5, "6 4"), _text(cursor + 30, 84, f"{injection['alpha']:.0%} false-positive limit", size=12, fill=MUTED)]
    for panel, (strategy, name) in enumerate((("A", "Intraday reversal"), ("B", "Close push"))):
        left = 64 + panel * 420
        right = left + 340

        def x(size: float, left: int = left, right: int = right) -> float:
            return left + sizes.index(size) / (len(sizes) - 1) * (right - left)

        def y(value: float) -> float:
            return bottom - value / POWER_AXIS_MAX * (bottom - top)

        parts.append(_text(left, top - 6, name, weight=600))
        for tick in (0, 0.1, 0.2, 0.3, 0.4, 0.5):
            parts.append(_line(left, y(tick), right, y(tick), GRID))
            parts.append(_text(left - 8, y(tick) + 4, f"{tick:.0%}", size=12, fill=MUTED, anchor="end"))
        parts.append(_line(left, y(injection["alpha"]), right, y(injection["alpha"]), MUTED, 1.5, "6 4"))
        for size in sizes:
            parts.append(_text(x(size), bottom + 20, f"{size:.0%}", size=12, fill=MUTED, anchor="middle"))
        parts.append(_text((left + right) / 2, bottom + 42, "added turnover, share of the traded window", size=12, fill=MUTED, anchor="middle"))
        for key, _, color in POWER_SERIES[strategy]:
            series = {r["q_fraction"]: r["power"] for r in rows if r["strategy"] == strategy and r["statistic"] == key}
            points = " ".join(f"{x(s):.1f},{y(series[s]):.1f}" for s in sizes)
            parts.append(f"<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2' stroke-linejoin='round'/>")
            parts += [_dot(x(s), y(series[s]), 4.5, color) for s in sizes]
    parts.append(_text(24, height - 12, "Synthetic impact on real expiry days; random direction and timing. Steps between sizes are not to scale.", size=12, fill=MUTED))
    return _document(width, height, title, parts)


def build_figures(folder: Path, evaluation: dict[str, Any], injection: dict[str, Any]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for name, svg in (("ranking.svg", ranking_figure(evaluation)), ("injection_power.svg", power_figure(injection))):
        path = folder / name
        path.write_text(svg, encoding="utf-8", newline="\n")
        out.append(path)
    return out
