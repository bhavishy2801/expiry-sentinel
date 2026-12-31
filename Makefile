.PHONY: setup data reproduce rankings demo app test lint typecheck ci

setup:
	python -m pip install -r requirements-dev.txt

data:
	sentinel ingest --index BANKNIFTY --from 2022-08-01 --to 2026-11-30
	sentinel ingest --index NIFTY --from 2022-08-01 --to 2025-05-31 --missing-only

reproduce:
	sentinel reproduce

rankings:
	sentinel reproduce --from-features

demo:
	sentinel demo

app:
	streamlit run app/streamlit_app.py

test:
	pytest

lint:
	ruff check src tests app scripts

typecheck:
	mypy

ci: lint typecheck test
