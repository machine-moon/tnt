"""Seed-joined aggregates: every number is a mean over per-seed means with a 95% bound."""

import math
import statistics
from collections.abc import Iterable, Sequence
from typing import Any

from tnt.data import CORRUPTIONS
from tnt.experiment import METHODS
from tnt.report._load import BatchRow, SummaryRow

SEVERITY_FIVE = 5
CHUNKS = 10
STREAM_WINDOW = 8
TAIL_BATCHES = 16

# Two-sided 95% Student-t critical values by degrees of freedom.
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(values: Sequence[float]) -> float:
    """Compute the Student-t 95% confidence half-width of the mean.

    Args:
        values: Samples; NaN values are ignored.

    Returns:
        The half-width, 0.0 for fewer than two samples; beyond nine degrees of freedom 1.96 is used.
    """
    clean = _finite(values)
    if len(clean) < 2:
        return 0.0
    return _T95.get(len(clean) - 1, 1.96) * statistics.stdev(clean) / math.sqrt(len(clean))


def mean(values: Iterable[float]) -> float:
    """Average the finite values.

    Args:
        values: Samples; NaN values are ignored.

    Returns:
        The mean, NaN if there are no finite values.
    """
    clean = _finite(values)
    return statistics.fmean(clean) if clean else math.nan


def weighted_mean(batches: Iterable[BatchRow], field: str) -> float:
    """Average a per-batch field, weighting each batch by its images.

    Args:
        batches: Batch rows; NaN values are ignored.
        field: BatchRow attribute to average.

    Returns:
        The weighted mean, NaN if no batch has a finite value and images.
    """
    pairs = [(getattr(batch, field), batch.examples) for batch in batches]
    pairs = [(value, images) for value, images in pairs if value == value and images > 0]
    images = sum(images for _, images in pairs)
    return sum(value * images for value, images in pairs) / images if images else math.nan


def seed_means(rows: Iterable[SummaryRow], field: str, *, severity: int | None = None) -> list[float]:
    """Average a field per seed, the unit of every confidence bound.

    Args:
        rows: Summary rows.
        field: SummaryRow attribute to average.
        severity: Restrict to one severity, if given.

    Returns:
        Per-seed means in seed order.
    """
    grouped: dict[int, list[float]] = {}
    for row in rows:
        value = getattr(row, field)
        if (severity is None or row.severity == severity) and value == value:
            grouped.setdefault(row.seed, []).append(value)
    return [statistics.fmean(values) for _, values in sorted(grouped.items())]


def aggregate(rows: Sequence[SummaryRow]) -> list[dict[str, Any]]:
    """Aggregate a deliverable per method.

    Args:
        rows: Summary rows.

    Returns:
        One row per method with means, 95% bounds, throughput, and latency overhead.
    """
    result: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        members = [row for row in rows if row.method == method]
        if not members:
            continue
        examples = sum(row.examples for row in members if row.examples == row.examples)
        seconds = sum(row.seconds for row in members if row.seconds == row.seconds)
        result[method] = {
            "method": method,
            "seeds": len({row.seed for row in members}),
            **_mean_and_ci(members, "accuracy"),
            **_mean_and_ci(members, "accuracy", severity=SEVERITY_FIVE, name="severity5_accuracy"),
            **_mean_and_ci(members, "error"),
            "mean_f1_weighted": mean(seed_means(members, "f1_weighted")),
            **_mean_and_ci(members, "entropy"),
            **_mean_and_ci(members, "loss"),
            "adapted_parameter_share": mean(seed_means(members, "adapted_parameter_share")),
            "adapted_parameters": mean(row.adapted_parameters for row in members),
            "parameters": mean(row.parameters for row in members),
            "images_per_second": examples / seconds if seconds else math.nan,
            "ms_per_image": 1000.0 * seconds / examples if examples else math.nan,
            "ci95_ms_per_image": ci95(seed_means(members, "ms_per_image")),
            "overhead_pct": math.nan,
        }
    source, tent = result.get("source"), result.get("tent")
    if source is not None:
        source["overhead_pct"] = 0.0
        if tent is not None:
            tent["overhead_pct"] = (tent["ms_per_image"] / source["ms_per_image"] - 1.0) * 100.0
    return [result[method] for method in METHODS if method in result]


def by_category(rows: Sequence[SummaryRow], key: str) -> list[dict[str, Any]]:
    """Average accuracy and entropy per method and category.

    Args:
        rows: Summary rows.
        key: corruption or severity.

    Returns:
        One row per method and category.
    """
    output: list[dict[str, Any]] = []
    for method in METHODS:
        members = [row for row in rows if row.method == method]
        for value in sorted({getattr(row, key) for row in members}):
            group = [row for row in members if getattr(row, key) == value]
            output.append(
                {
                    "method": method,
                    key: value,
                    "seeds": len({row.seed for row in group}),
                    "mean_accuracy": mean(seed_means(group, "accuracy")),
                    "mean_entropy": mean(seed_means(group, "entropy")),
                }
            )
    return output


def category_figure(rows: Sequence[SummaryRow], key: str) -> list[dict[str, Any]]:
    """Tabulate both methods' accuracy and error in percent with 95% bounds per category.

    Args:
        rows: Summary rows.
        key: corruption or severity.

    Returns:
        One row per category.
    """
    output: list[dict[str, Any]] = []
    for value in sorted({getattr(row, key) for row in rows}):
        figure: dict[str, Any] = {key: value}
        for method in METHODS:
            group = [row for row in rows if row.method == method and getattr(row, key) == value]
            for field, column in (("accuracy", "acc"), ("error", "err")):
                values = seed_means(group, field)
                figure[f"{method}_{column}"] = mean(values) * 100.0
                figure[f"{method}_{column}_ci"] = ci95(values) * 100.0 if values else math.nan
            figure[f"{method}_entropy"] = mean(seed_means(group, "entropy"))
            figure[f"{method}_loss"] = mean(seed_means(group, "loss"))
            figure[f"{method}_ms"] = mean(seed_means(group, "ms_per_image"))
        output.append(figure)
    return output


def stream_chunks(
    batches: Sequence[BatchRow], field: str, *, stream_images: float, scale: float = 1.0
) -> list[dict[str, Any]]:
    """Average a per-batch field per method over ten equal chunks of the severity-5 streams, weighted by images.

    Args:
        batches: Batch rows.
        field: BatchRow attribute to average.
        stream_images: Images per stream, to place each chunk.
        scale: Factor applied to the averages.

    Returns:
        One row per chunk.
    """
    chunks: dict[str, list[list[BatchRow]]] = {method: [[] for _ in range(CHUNKS)] for method in METHODS}
    for (method, _, _), stream in _severity_five_streams(batches).items():
        for index, batch in enumerate(stream):
            chunks[method][min(CHUNKS - 1, index * CHUNKS // len(stream))].append(batch)
    return [
        {
            "percent": (chunk + 0.5) * (100.0 / CHUNKS),
            "step_k": (chunk + 0.5) * stream_images / CHUNKS / 1000.0,
            **{f"{method}_{field}": weighted_mean(chunks[method][chunk], field) * scale for method in METHODS},
        }
        for chunk in range(CHUNKS)
    ]


def corruption_streams(
    batches: Sequence[BatchRow], *, window: int = STREAM_WINDOW, by_seed: bool = False
) -> list[dict[str, Any]]:
    """Average accuracy and entropy over windows of consecutive batches of each severity-5 stream.

    Each window's average is weighted by images, and is placed at the images streamed before it.

    Args:
        batches: Batch rows.
        window: Consecutive batches per window.
        by_seed: Keep each seed's stream apart instead of pooling the seeds.

    Returns:
        One row per corruption (and seed, if by_seed) and window, with both methods.
    """
    windows: dict[tuple[str, int, int], dict[str, list[BatchRow]]] = {}
    for (method, corruption, seed), stream in _severity_five_streams(batches).items():
        for index, batch in enumerate(stream):
            key = (corruption, seed if by_seed else 0, index // window)
            windows.setdefault(key, {}).setdefault(method, []).append(batch)
    output: list[dict[str, Any]] = []
    for (corruption, seed, _), methods in sorted(windows.items(), key=lambda item: (_order(item[0][0]), item[0][1:])):
        start = min(batch.step for group in methods.values() for batch in group)
        seed_column = {"seed": seed} if by_seed else {}
        row: dict[str, Any] = {"corruption": corruption, **seed_column, "images_k": start / 1000.0}
        for method in METHODS:
            group = methods.get(method, [])
            row[f"{method}_acc"] = weighted_mean(group, "acc") * 100.0
            row[f"{method}_entropy"] = weighted_mean(group, "entropy")
        output.append(row)
    return output


def stream_tails(batches: Sequence[BatchRow], *, tail: int = TAIL_BATCHES) -> list[dict[str, Any]]:
    """Compare each severity-5 stream's accuracy with its accuracy over the final batches, weighted by images.

    Args:
        batches: Batch rows.
        tail: Final batches to average.

    Returns:
        One row per method, corruption, and seed.
    """
    return [
        {
            "method": method,
            "corruption": corruption,
            "seed": seed,
            "acc_pct": weighted_mean(stream, "acc") * 100.0,
            "tail_images": sum(batch.examples for batch in stream[-tail:]),
            "tail_acc_pct": weighted_mean(stream[-tail:], "acc") * 100.0,
            "tail_entropy": weighted_mean(stream[-tail:], "entropy"),
        }
        for (method, corruption, seed), stream in sorted(
            _severity_five_streams(batches).items(), key=lambda item: (item[0][0], _order(item[0][1]), item[0][2])
        )
    ]


def entropy_loss_correlation(batches: Sequence[BatchRow], corruptions: Sequence[str]) -> list[dict[str, Any]]:
    """Correlate source entropy with cross-entropy across the corruption and severity cells.

    Args:
        batches: Batch rows.
        corruptions: Corruptions to include.

    Returns:
        One row with Pearson's r and the number of cells.
    """
    cells = [point for name in corruptions for point in severity_scatter(batches, name)]
    entropies, losses = [cell["entropy"] for cell in cells], [cell["loss"] for cell in cells]
    pearson = statistics.correlation(entropies, losses) if len(cells) > 2 else math.nan
    return [{"pearson_r": pearson, "cells": len(cells)}]


def severity_scatter(batches: Sequence[BatchRow], corruption: str) -> list[dict[str, Any]]:
    """Average source loss and entropy per severity of one corruption, weighted by images within each seed.

    Args:
        batches: Batch rows.
        corruption: The corruption.

    Returns:
        One row per severity.
    """
    members = [batch for batch in batches if batch.corruption == corruption and batch.method == "source"]
    output: list[dict[str, Any]] = []
    for severity in sorted({batch.severity for batch in members}):
        by_seed: dict[int, list[BatchRow]] = {}
        for batch in members:
            if batch.severity == severity:
                by_seed.setdefault(batch.seed, []).append(batch)
        losses = [weighted_mean(group, "loss") for group in by_seed.values()]
        entropies = [weighted_mean(group, "entropy") for group in by_seed.values()]
        accuracies = [weighted_mean(group, "acc") * 100.0 for group in by_seed.values()]
        output.append(
            {
                "severity": severity,
                "loss": mean(losses),
                "entropy": mean(entropies),
                "loss_ci": ci95(losses),
                "entropy_ci": ci95(entropies),
                "acc_pct": mean(accuracies),
                "err_pct": 100.0 - mean(accuracies),
            }
        )
    return output


def entropy_bins(batches: Sequence[BatchRow], bins: int = 10) -> list[dict[str, Any]]:
    """Group source batches into equal-count entropy bins.

    Args:
        batches: Batch rows.
        bins: Number of bins.

    Returns:
        One row per bin with its mean entropy, accuracy, and error.
    """
    ordered = sorted(
        (
            batch
            for batch in batches
            if batch.method == "source" and batch.entropy == batch.entropy and batch.acc == batch.acc
        ),
        key=lambda batch: batch.entropy,
    )
    output: list[dict[str, Any]] = []
    for index in range(bins):
        group = ordered[index * len(ordered) // bins : (index + 1) * len(ordered) // bins]
        if group:
            accuracy = statistics.fmean(batch.acc for batch in group) * 100.0
            output.append(
                {
                    "bin": index + 1,
                    "entropy": statistics.fmean(batch.entropy for batch in group),
                    "error_pct": 100.0 - accuracy,
                    "acc_pct": accuracy,
                }
            )
    return output


def deltas(rows: Sequence[SummaryRow], corruptions: Sequence[str]) -> list[dict[str, Any]]:
    """Subtract source from TENT entropy, loss, and accuracy per cell.

    Args:
        rows: Summary rows.
        corruptions: Corruptions in output order.

    Returns:
        One row per corruption and severity with both methods.
    """
    output: list[dict[str, Any]] = []
    for corruption in corruptions:
        for severity in sorted({row.severity for row in rows if row.corruption == corruption}):
            group = [row for row in rows if row.corruption == corruption and row.severity == severity]
            source = [row for row in group if row.method == "source"]
            tent = [row for row in group if row.method == "tent"]
            if source and tent:
                output.append(
                    {
                        "corruption": corruption,
                        "severity": severity,
                        "delta_entropy": mean(seed_means(tent, "entropy")) - mean(seed_means(source, "entropy")),
                        "delta_loss": mean(seed_means(tent, "loss")) - mean(seed_means(source, "loss")),
                        "delta_acc_pct": (mean(seed_means(tent, "accuracy")) - mean(seed_means(source, "accuracy")))
                        * 100.0,
                    }
                )
    return output


def _mean_and_ci(
    rows: Sequence[SummaryRow], field: str, *, severity: int | None = None, name: str | None = None
) -> dict[str, float]:
    values = seed_means(rows, field, severity=severity)
    label = name or field
    return {f"mean_{label}": mean(values), f"ci95_{label}": ci95(values)}


def _severity_five_streams(batches: Sequence[BatchRow]) -> dict[tuple[str, str, int], list[BatchRow]]:
    streams: dict[tuple[str, str, int], list[BatchRow]] = {}
    for batch in batches:
        if batch.severity == SEVERITY_FIVE:
            streams.setdefault((batch.method, batch.corruption, batch.seed), []).append(batch)
    return {key: sorted(stream, key=lambda batch: batch.step) for key, stream in streams.items()}


def _order(corruption: str) -> int:
    return CORRUPTIONS.index(corruption) if corruption in CORRUPTIONS else len(CORRUPTIONS)


def _finite(values: Iterable[float]) -> list[float]:
    return [value for value in values if value == value]
