"""Run artifact writing and resumable journal helpers."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tnt_pytorch.config import Config, dump_yaml
from tnt_pytorch.evaluation.types import BenchmarkResult

METRIC_FIELDS = [
    "corruption",
    "severity",
    "epochs",
    "examples",
    "correct",
    "accuracy",
    "error",
    "top5_accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "loss",
    "entropy",
    "manifest",
]


def read_completed_cells(journal: Path) -> set[tuple[str, int]]:
    """Read completed (corruption, severity) pairs from a metrics journal."""
    completed: set[tuple[str, int]] = set()
    if not journal.is_file():
        return completed
    for line in journal.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        completed.add((str(item["corruption"]), int(item["severity"])))
    return completed


def append_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Append records to a JSONL file, creating it when needed."""
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def save_run(
    output_dir: str | Path,
    config: Config,
    result: BenchmarkResult,
    *,
    overwrite: bool = False,
    resume: bool = False,
) -> dict[str, Path]:
    """Write config, JSON, and CSV artifacts."""
    directory = Path(output_dir)
    if directory.exists() and not (overwrite or resume or (directory / "metrics.jsonl").is_file()):
        raise FileExistsError(f"output directory already exists: {directory}")

    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "config": directory / "config.yaml",
        "results": directory / "results.json",
        "metrics": directory / "metrics.csv",
    }
    rows = _merged_rows(directory / "metrics.jsonl", result)
    payload = _results_payload(result, rows)

    paths["config"].write_text(dump_yaml(config), encoding="utf-8")
    paths["results"].write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _write_metrics_csv(paths["metrics"], rows)
    return paths


def _merged_rows(journal: Path, result: BenchmarkResult) -> list[dict[str, Any]]:
    if journal.is_file():
        return [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [row.to_dict() for row in result.rows]


def _results_payload(result: BenchmarkResult, rows: list[dict[str, Any]]) -> dict[str, Any]:
    payload = result.to_dict()
    payload["rows"] = rows
    if rows:
        errors = [float(row["error"]) for row in rows]
        payload["mean_error"] = sum(errors) / len(errors)
        severity5 = [float(row["error"]) for row in rows if int(row["severity"]) == 5]
        payload["severity5_mean_error"] = sum(severity5) / len(severity5) if severity5 else 0.0
    return payload


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


__all__ = ["METRIC_FIELDS", "append_jsonl", "read_completed_cells", "save_run"]
