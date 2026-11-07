"""Turn a deliverable into report tables and figure data, as CSV."""

import csv
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from tnt.data import CORRUPTIONS
from tnt.report._load import load_batches, load_summary
from tnt.report._stats import (
    aggregate,
    by_category,
    category_figure,
    corruption_streams,
    deltas,
    entropy_bins,
    entropy_loss_correlation,
    severity_scatter,
    stream_chunks,
    stream_tails,
)

AGGREGATE_FIELDS: tuple[str, ...] = (
    "method",
    "seeds",
    "mean_accuracy",
    "ci95_accuracy",
    "mean_severity5_accuracy",
    "ci95_severity5_accuracy",
    "mean_error",
    "ci95_error",
    "mean_f1_weighted",
    "mean_entropy",
    "ci95_entropy",
    "mean_loss",
    "ci95_loss",
    "adapted_parameter_share",
    "images_per_second",
    "ms_per_image",
    "ci95_ms_per_image",
    "overhead_pct",
    "adapted_parameters",
    "parameters",
)

_CATEGORY_FIELDS = (
    "source_acc",
    "tent_acc",
    "source_acc_ci",
    "tent_acc_ci",
    "source_err",
    "tent_err",
    "source_err_ci",
    "tent_err_ci",
    "source_entropy",
    "tent_entropy",
    "source_loss",
    "tent_loss",
)


def write_report(deliverable: str | Path, output: str | Path) -> list[Path]:
    """Write every report table for a deliverable, which may be partial.

    Aggregates over missing data are written as empty fields.

    Args:
        deliverable: Directory with summary.csv and the traces.
        output: Directory for the tables.

    Returns:
        The written files.

    Raises:
        FileNotFoundError: If the deliverable has no summary rows.
        ValueError: If a summary row is malformed.
    """
    source, target = Path(deliverable), Path(output)
    rows = load_summary(source)
    batches = load_batches(source, rows)
    target.mkdir(parents=True, exist_ok=True)
    aggregates = aggregate(rows)
    stream_images = max(row.examples for row in rows)
    corruptions = [name for name in CORRUPTIONS if any(row.corruption == name for row in rows)]

    tables: list[tuple[str, Sequence[str], Iterable[dict[str, Any]]]] = [
        ("aggregate.csv", AGGREGATE_FIELDS, aggregates),
        (
            "by_corruption.csv",
            ("method", "corruption", "seeds", "mean_accuracy", "mean_entropy"),
            by_category(rows, "corruption"),
        ),
        (
            "by_severity.csv",
            ("method", "severity", "seeds", "mean_accuracy", "mean_entropy"),
            by_category(rows, "severity"),
        ),
        ("figure_severity.csv", ("severity", *_CATEGORY_FIELDS), category_figure(rows, "severity")),
        (
            "figure_corruption.csv",
            ("corruption", *_CATEGORY_FIELDS, "source_ms", "tent_ms"),
            category_figure(rows, "corruption"),
        ),
        (
            "figure_live_entropy.csv",
            ("percent", "step_k", "source_entropy", "tent_entropy"),
            stream_chunks(batches, "entropy", stream_images=stream_images),
        ),
        (
            "figure_chunked_accuracy.csv",
            ("percent", "step_k", "source_acc", "tent_acc"),
            stream_chunks(batches, "acc", stream_images=stream_images, scale=100.0),
        ),
        ("figure_entropy_bins.csv", ("bin", "entropy", "error_pct", "acc_pct"), entropy_bins(batches)),
        (
            "figure_deltas.csv",
            ("corruption", "severity", "delta_entropy", "delta_loss", "delta_acc_pct"),
            deltas(rows, corruptions),
        ),
        (
            "figure_streams.csv",
            ("corruption", "images_k", "source_acc", "tent_acc", "source_entropy", "tent_entropy"),
            corruption_streams(batches),
        ),
        (
            "figure_stream_seeds.csv",
            ("corruption", "seed", "images_k", "source_acc", "tent_acc", "source_entropy", "tent_entropy"),
            corruption_streams(batches, by_seed=True),
        ),
        (
            "stream_tails.csv",
            ("method", "corruption", "seed", "acc_pct", "tail_images", "tail_acc_pct", "tail_entropy"),
            stream_tails(batches),
        ),
        ("figure_correlation.csv", ("pearson_r", "cells"), entropy_loss_correlation(batches, corruptions)),
    ]
    tables += [
        (
            f"scatter_{name}.csv",
            ("severity", "loss", "entropy", "loss_ci", "entropy_ci", "acc_pct", "err_pct"),
            severity_scatter(batches, name),
        )
        for name in corruptions
    ]
    return [_write_csv(target / name, fields, records) for name, fields, records in tables]


def _write_csv(path: Path, fields: Sequence[str], rows: Iterable[dict[str, Any]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(
            {key: "" if isinstance(value, float) and math.isnan(value) else value for key, value in row.items()}
            for row in rows
        )
    return path
