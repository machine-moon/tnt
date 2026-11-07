.PHONY: check format lint type test report tarek-report

check: lint type test

format:
	uv run ruff format .

lint:
	uv run ruff check .

type:
	uv run ty check

test:
	uv run pytest -q

report:
	uv run python scripts/aggregate.py --runs runs/main --output runs/main/tables
	uv run python scripts/fill_report.py

tarek-report:
	uv run python scripts/tarek_report.py --tarek tarek-experiments --output runs/tarek/tables
