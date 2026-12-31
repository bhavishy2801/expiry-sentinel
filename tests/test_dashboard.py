"""The dashboard renders from the committed results and shows their numbers."""

from __future__ import annotations

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from expiry_sentinel.report.build import main_finding

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_renders_and_quotes_the_results_file():
    app = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    results = json.loads((ROOT / "results" / "results.json").read_text(encoding="utf-8"))
    text = "\n".join(block.value for block in app.markdown)
    assert main_finding(results) in text
    assert f">{results['data']['expiry_days']}<" in text

    for index in range(len(app.selectbox)):
        app.selectbox[index].select_index(len(app.selectbox[index].options) - 1).run()
        assert not app.exception
