"""Read a deliverable's summary rows and per-batch traces."""

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tnt.experiment import METHOD_DIRECTORIES, METHODS, Method, read_summary


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """One summary.csv row; numeric fields are NaN when a column is absent.

    Attributes:
        method: source or tent.
        seed: Stream seed.
        corruption: Weather corruption.
        severity: Severity level.
        examples: Images evaluated.
        accuracy: Top-1 accuracy, as a fraction.
        error: Top-1 error, as a fraction.
        f1_weighted: Support-weighted F1.
        loss: Mean cross-entropy.
        entropy: Mean prediction entropy in nats.
        adapted_parameter_share: Adapted fraction of the model's parameters.
        seconds: Summed batch wall time.
        ms_per_image: Mean wall time per image in milliseconds.
        adapted_parameters: Adapted scalar parameters.
        parameters: Scalar parameters in the model.
    """

    method: Method
    seed: int
    corruption: str
    severity: int
    examples: float
    accuracy: float
    error: float
    f1_weighted: float
    loss: float
    entropy: float
    adapted_parameter_share: float
    seconds: float
    ms_per_image: float
    adapted_parameters: float
    parameters: float


@dataclass(frozen=True, slots=True)
class BatchRow:
    """One batch from a With-tnt Trace.csv or a Without-tnt batches.csv.

    Attributes:
        method: source or tent.
        seed: Stream seed.
        corruption: Weather corruption.
        severity: Severity level.
        step: Images streamed before the batch.
        examples: Images in the batch.
        acc: Batch accuracy, as a fraction.
        entropy: Batch mean entropy in nats.
        loss: Batch mean cross-entropy.
    """

    method: Method
    seed: int
    corruption: str
    severity: int
    step: int
    examples: int
    acc: float
    entropy: float
    loss: float


_NUMERIC = (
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
_BATCH_FILES: dict[Method, str] = {"tent": "Trace.csv", "source": "batches.csv"}


def load_summary(deliverable: Path) -> list[SummaryRow]:
    """Read a deliverable's summary rows.

    Args:
        deliverable: Directory holding summary.csv.

    Returns:
        Typed rows.

    Raises:
        FileNotFoundError: If there are no summary rows.
        ValueError: If a row is malformed.
    """
    rows = read_summary(deliverable)
    if not rows:
        raise FileNotFoundError(f"no summary rows in {deliverable / 'summary.csv'}")
    return [_summary_row(row) for row in rows]


def load_batches(deliverable: Path, rows: Sequence[SummaryRow] = ()) -> list[BatchRow]:
    """Read every per-batch record of both methods.

    A batch's image count is the gap to the next batch; the last batch of a cell ends at the cell's
    summary examples, or is taken to be as large as the batch before it.

    Args:
        deliverable: Deliverable directory.
        rows: The deliverable's summary rows, which fix the size of each cell's last batch.

    Returns:
        The batches.
    """
    totals = {(row.method, row.seed, row.corruption, row.severity): int(row.examples) for row in rows}
    batches: list[BatchRow] = []
    for method, filename in _BATCH_FILES.items():
        root = deliverable / METHOD_DIRECTORIES[method]
        for path in sorted(root.glob(f"seed-*/*/severity-*/{filename}")):
            seed_name, corruption, severity_name, _ = path.relative_to(root).parts
            seed, severity = int(seed_name.removeprefix("seed-")), int(severity_name.removeprefix("severity-"))
            with path.open(newline="", encoding="utf-8") as handle:
                records = list(csv.DictReader(handle))
            steps = [int(float(record["step"])) for record in records]
            previous = steps[-1] - steps[-2] if len(steps) > 1 else 0
            fallback = steps[-1] + previous if steps else 0
            ends = [*steps[1:], totals.get((method, seed, corruption, severity), fallback)]
            batches += [
                BatchRow(
                    method=method,
                    seed=seed,
                    corruption=corruption,
                    severity=severity,
                    step=step,
                    examples=end - step,
                    acc=_number(record.get("acc")),
                    entropy=_number(record.get("entropy")),
                    loss=_number(record.get("loss")),
                )
                for record, step, end in zip(records, steps, ends, strict=True)
            ]
    return batches


def _summary_row(row: dict[str, str]) -> SummaryRow:
    method = row.get("method")
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r} in summary row")
    try:
        seed, severity = int(row["seed"]), int(row["severity"])
    except KeyError, ValueError:
        raise ValueError(f"malformed summary row: {row}") from None
    numbers = {field: _number(row.get(field)) for field in _NUMERIC}
    return SummaryRow(method=method, seed=seed, corruption=row["corruption"], severity=severity, **numbers)


def _number(value: str | None) -> float:
    try:
        return float(value) if value else math.nan
    except ValueError:
        return math.nan
