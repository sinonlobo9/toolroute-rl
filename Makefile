.PHONY: install test lint experiments report dashboard

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check . && ruff format --check .

experiments:
	python -m toolroute.experiments main --seeds 0 1 2 3 4 --episodes 3000
	python -m toolroute.experiments cost-sweep --seeds 0 1 2 --scales 0.5 1 2 4 8

report:
	python -m toolroute.experiments report

dashboard:
	streamlit run dashboard.py
