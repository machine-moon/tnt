"""The deliverable layout: summary.csv plus With-tnt and Without-tnt traces per cell.

A cell is complete exactly when it has a summary.csv row; the row is appended under a file lock only
after the cell's traces are written, so an interrupted cell is simply rerun.
"""

import csv
import fcntl
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from tnt.experiment._metrics import StreamMetrics
from tnt.experiment._profile import METHODS, Cell, Method, Profile
from tnt.tent import ParameterShare

_log = logging.getLogger(__name__)

METHOD_DIRECTORIES: dict[Method, str] = {"tent": "With-tnt", "source": "Without-tnt"}
SUMMARY_FIELDS: tuple[str, ...] = (
    "method",
    "seed",
    "corruption",
    "severity",
    "examples",
    "accuracy",
    "error",
    "f1_weighted",
    "loss",
    "entropy",
    "adapted_parameter_share",
    "seconds",
    "ms_per_image",
    "adapted_parameters",
    "parameters",
)


def cell_directory(output: Path, cell: Cell) -> Path:
    """Return the folder holding a cell's traces.

    Args:
        output: Deliverable directory.
        cell: The cell.

    Returns:
        output/<With-tnt|Without-tnt>/seed-S/corruption/severity-V.
    """
    method = METHOD_DIRECTORIES[cell.method]
    return output / method / f"seed-{cell.seed}" / cell.corruption / f"severity-{cell.severity}"


def write_cell(output: Path, cell: Cell, metrics: StreamMetrics, share: ParameterShare) -> dict[str, Any]:
    """Write a finished cell's traces, then append its summary row.

    TENT cells get a per-batch Trace.csv (step,acc,entropy,loss,time); source cells get a one-row
    Trace.csv (acc,entropy_avg,time) and a per-batch batches.csv.

    Args:
        output: Deliverable directory.
        cell: The finished cell.
        metrics: The cell's batches.
        share: The model's adapted-parameter count, reported as zero for source cells.

    Returns:
        The summary row.

    Raises:
        ValueError: If no batch was recorded.
    """
    result = metrics.result()
    directory = cell_directory(output, cell)
    directory.mkdir(parents=True, exist_ok=True)
    batches = [
        {"step": record.step, "acc": record.accuracy, "entropy": record.entropy, "loss": record.loss}
        for record in metrics.records
    ]
    if cell.method == "tent":
        rows = [
            {**batch, "time": round(record.time, 3)} for batch, record in zip(batches, metrics.records, strict=True)
        ]
        _write_csv(directory / "Trace.csv", rows)
    else:
        _write_csv(
            directory / "Trace.csv", [{"acc": result.accuracy, "entropy_avg": result.entropy, "time": result.seconds}]
        )
        _write_csv(directory / "batches.csv", batches)
    adapted = share.adapted if cell.method == "tent" else 0
    row = {
        "method": cell.method,
        "seed": cell.seed,
        "corruption": cell.corruption,
        "severity": cell.severity,
        "examples": result.examples,
        "accuracy": result.accuracy,
        "error": result.error,
        "f1_weighted": result.f1_weighted,
        "loss": result.loss,
        "entropy": result.entropy,
        "adapted_parameter_share": adapted / share.total if share.total else 0.0,
        "seconds": round(result.seconds, 2),
        "ms_per_image": round(result.ms_per_image, 3),
        "adapted_parameters": adapted,
        "parameters": share.total,
    }
    append_summary(output, [row])
    return row


def append_summary(output: Path, rows: Iterable[dict[str, Any]]) -> None:
    """Append rows to summary.csv under an exclusive lock, writing the header for a new file.

    Args:
        output: Deliverable directory.
        rows: Summary rows.
    """
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("a+", newline="", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
            if handle.seek(0, 2) == 0:
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def read_summary(output: Path) -> list[dict[str, str]]:
    """Read summary.csv under a shared lock.

    Args:
        output: Deliverable directory.

    Returns:
        The rows, or an empty list if there is no summary.
    """
    path = output / "summary.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        try:
            return list(csv.DictReader(handle))
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def completed_cells(output: Path) -> set[Cell]:
    """Return the cells that have a summary row.

    Args:
        output: Deliverable directory.

    Returns:
        The finished cells.

    Raises:
        ValueError: If a summary row is malformed.
    """
    return {_cell(row) for row in read_summary(output)}


def missing_cells(profile: Profile, output: Path) -> list[Cell]:
    """Return a profile's unfinished cells in sweep order.

    Args:
        profile: The sweep.
        output: Deliverable directory.

    Returns:
        Cells without a summary row.

    Raises:
        ValueError: If a summary row is malformed.
    """
    done = completed_cells(output)
    return [cell for cell in profile.cells() if cell not in done]


def _cell(row: dict[str, str]) -> Cell:
    try:
        method, seed, corruption, severity = row["method"], int(row["seed"]), row["corruption"], int(row["severity"])
    except KeyError, TypeError, ValueError:
        raise ValueError(f"malformed summary row: {row}") from None
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} in summary row")
    return Cell(method, seed, corruption, severity)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pending = path.with_name(path.name + ".partial")
    with pending.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)
