.PHONY: setup data features score evaluate report app test lint typecheck ci clean

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -e '.[dev]'

data:
	sentinel ingest --index BANKNIFTY --from 2022-01-01 --to 2026-11-30
	sentinel ingest --index NIFTY --from 2022-01-01 --to 2026-11-30

features:
	sentinel features --index BANKNIFTY
	sentinel features --index NIFTY

score:
	sentinel score --index BANKNIFTY --detector scorecard
	sentinel score --index BANKNIFTY --detector anomaly

evaluate:
	sentinel evaluate --freeze-check

report:
	sentinel report

app:
	streamlit run app/streamlit_app.py

test:
	pytest

lint:
	ruff check src tests app

typecheck:
	mypy

ci: lint typecheck test

clean:
	if exist results\*.json del results\*.json
