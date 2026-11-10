"""Shared loading helpers for the analysis scripts."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

NUMERIC = (
    "batch_size",
    "lr",
    "loop",
    "severity",
    "examples",
    "error",
    "accuracy",
    "entropy",
    "batches",
    "mean_batch_ms",
    "median_batch_ms",
    "images_per_s",
    "peak_memory_mb",
    "baseline_memory_mb",
    "fraction_used",
    "batches_skipped",
    "trainable_params",
)


def load_metrics(outputs: str | Path) -> list[dict[str, Any]]:
    """All rows of every ``<outputs>/*/metrics.csv``, numeric columns converted."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(outputs).glob("*/metrics.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for key in NUMERIC:
                    row[key] = float(row[key])
                for key in ("batch_size", "loop", "severity", "examples", "batches"):
                    row[key] = int(row[key])
                rows.append(row)
    return rows


def load_layer_change(outputs: str | Path, run: str) -> list[dict[str, Any]]:
    path = Path(outputs) / run / "layer_change.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("depth", "abs_change", "rel_change"):
            row[key] = float(row[key])
        for key in ("loop", "severity"):
            row[key] = int(row[key])
    return rows


def select(rows: list[dict[str, Any]], **where: Any) -> list[dict[str, Any]]:
    return [row for row in rows if all(row.get(key) == value for key, value in where.items())]


def runs_with_tag(rows: list[dict[str, Any]], tag: str) -> list[str]:
    """Run names containing ``_<tag>_`` (e.g. ``e5``), in alphabetical order."""
    return sorted({row["run"] for row in rows if f"_{tag}_" in row["run"] or row["run"].endswith(f"_{tag}")})


def mean(values: list[float]) -> float:
    values = list(values)
    return statistics.fmean(values) if values else float("nan")


def pct(value: float) -> str:
    return "n/a" if value != value else f"{100 * value:.1f}%"
