"""Compare rebuilt results with the committed ones: `python scripts/compare_rebuild.py`.

Prints every number that moved by more than TOLERANCE and every changed report line, and exits with 1
if there are any. Smaller differences are floating-point noise between platforms.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-9
FILES = ("results/results.json", "results/evaluation_banknifty.json")
REPORT = "docs/REPORT.md"


def leaves(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else None
    if items is None:
        yield path, value
    else:
        for key, child in items:
            yield from leaves(child, f"{path}/{key}")


def differences(old: Any, new: Any, tolerance: float = TOLERANCE) -> tuple[list[str], float]:
    """Changes beyond the tolerance, and the largest numeric change of any size."""

    before, after = dict(leaves(old)), dict(leaves(new))
    changed, largest = [], 0.0
    for path in sorted(before.keys() | after.keys()):
        a, b = before.get(path, "missing"), after.get(path, "missing")
        numeric = all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v) for v in (a, b))
        if numeric:
            largest = max(largest, abs(a - b))
            if abs(a - b) > tolerance:
                changed.append(f"{path}: {a} -> {b}")
        elif repr(a) != repr(b):
            changed.append(f"{path}: {a} -> {b}")
    return changed, largest


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True)
    return done.stdout


def main() -> int:
    failed = False
    for name in FILES:
        new = json.loads((ROOT / name).read_text(encoding="utf-8"))
        changed, largest = differences(json.loads(git("show", f"HEAD:{name}")), new)
        print(f"{name}: {len(changed)} changes beyond {TOLERANCE}, largest numeric change {largest:.3g}")
        print("\n".join(changed))
        failed |= bool(changed)
    report = git("diff", "-U0", "--", REPORT)
    print(report or f"{REPORT}: unchanged")
    return int(failed or bool(report))


if __name__ == "__main__":
    sys.exit(main())
