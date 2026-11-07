"""Figure data preparation: raw scatter, live entropy, and chunked accuracy."""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from tnt_pytorch.reporting.runs import Run, short_model
from tnt_pytorch.reporting.tables import write_csv


def write_batches(runs: list[Run], output: Path) -> None:
    """Write all per-batch records into one long CSV."""
    rows: list[dict[str, Any]] = [
        {"model": run.model, "method": run.method, "seed": run.seed, **batch} for run in runs for batch in run.batches
    ]
    if not rows:
        return
    write_csv(
        output / "batches.csv",
        [
            "model",
            "method",
            "seed",
            "corruption",
            "severity",
            "epoch",
            "batch",
            "examples",
            "correct",
            "accuracy",
            "loss",
            "entropy",
            "seconds",
        ],
        rows,
    )


def write_raw_scatter(runs: list[Run], output: Path) -> None:
    """Write one wide CSV per model/corruption for the no-TENT scatter panels."""
    source = [run for run in runs if run.method == "source" and run.seed == 46 and run.batches]
    for model in sorted({run.model for run in source}):
        model_runs = [run for run in source if run.model == model]
        corruptions = sorted({str(batch["corruption"]) for run in model_runs for batch in run.batches})
        for corruption in corruptions:
            rows = _scatter_rows(model_runs, corruption)
            fields = ["batch"] + [f"{metric}_s{severity}" for severity in range(1, 6) for metric in ("loss", "entropy")]
            write_csv(output / f"raw_{short_model(model)}_{corruption}.csv", fields, rows)


def _scatter_rows(model_runs: list[Run], corruption: str) -> list[dict[str, Any]]:
    by_severity: dict[int, list[dict[str, Any]]] = {}
    for run in model_runs:
        for batch in run.batches:
            if batch["corruption"] == corruption:
                by_severity.setdefault(int(batch["severity"]), []).append(batch)
    if not by_severity:
        return []

    longest = max(len(items) for items in by_severity.values())
    rows: list[dict[str, Any]] = []
    for index in range(longest):
        row: dict[str, Any] = {"batch": index}
        for severity in range(1, 6):
            items = by_severity.get(severity, [])
            row[f"loss_s{severity}"] = items[index]["loss"] if index < len(items) else ""
            row[f"entropy_s{severity}"] = items[index]["entropy"] if index < len(items) else ""
        rows.append(row)
    return rows


def write_live_curves(runs: list[Run], output: Path, severity: int = 5, chunks: int = 10) -> None:
    """Write live entropy and chunked accuracy for the severity-5 stream."""
    series = {f"{short_model(run.model)}_{run.method}": _chunked(run, severity, chunks) for run in runs if run.batches}
    if not series:
        return

    entropy_rows = [
        {"chunk": chunk, **{name: values[chunk][0] for name, values in series.items()}} for chunk in range(chunks)
    ]
    accuracy_rows = [
        {"chunk": chunk, **{name: values[chunk][1] for name, values in series.items()}} for chunk in range(chunks)
    ]
    write_csv(output / "live_entropy.csv", ["chunk", *series], entropy_rows)
    write_csv(output / "chunked_accuracy.csv", ["chunk", *series], accuracy_rows)


def _chunked(run: Run, severity: int, chunks: int = 10) -> dict[int, tuple[float, float]]:
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for batch in run.batches:
        if int(batch["severity"]) == severity:
            by_cell.setdefault(str(batch["corruption"]), []).append(batch)

    values: dict[int, list[tuple[float, float]]] = {chunk: [] for chunk in range(chunks)}
    for records in by_cell.values():
        ordered = sorted(records, key=lambda item: (int(item["epoch"]), int(item["batch"])))
        for index, record in enumerate(ordered):
            chunk = min(chunks - 1, int(index * chunks / max(len(ordered), 1)))
            values[chunk].append((float(record["entropy"]), float(record["accuracy"])))

    return {
        chunk: (
            statistics.fmean(item[0] for item in items) if items else float("nan"),
            statistics.fmean(item[1] for item in items) if items else float("nan"),
        )
        for chunk, items in values.items()
    }


__all__ = ["write_batches", "write_live_curves", "write_raw_scatter"]
