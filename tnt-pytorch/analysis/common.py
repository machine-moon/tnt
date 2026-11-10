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


# --- cost profiles (``profile`` command) -------------------------------------------------------


def load_profiles(outputs: str | Path) -> list[dict[str, Any]]:
    """Every ``<outputs>/*/profile.csv`` row, numeric columns converted."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(outputs).glob("*/profile.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for key, value in list(row.items()):
                    if key in ("run", "model", "method", "variant", "corruption"):
                        continue
                    try:
                        row[key] = float(value)
                    except (TypeError, ValueError):
                        pass
                rows.append(row)
    return rows


# --- per-image predictions saved by every run ----------------------------------------------------


def load_predictions(
    outputs: str | Path, run: str, corruption: str, severity: int, loop: int = 0
) -> dict[str, Any] | None:
    """``indices, labels, preds, entropy, confidence`` arrays of one split, in stream order (or None)."""
    import numpy as np

    path = Path(outputs) / run / "predictions" / f"{corruption}_s{severity}_loop{loop}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def expected_calibration_error(confidence: Any, correct: Any, bins: int = 15) -> float:
    """ECE with equal-width confidence bins: sum over bins of (bin share) * |accuracy - confidence|."""
    import numpy as np

    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    if confidence.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if mask.any():
            total += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(total)


def reliability_curve(confidence: Any, correct: Any, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean confidence, accuracy, count) per non-empty equal-width bin."""
    import numpy as np

    confidence, correct = np.asarray(confidence, dtype=float), np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, bins - 1)
    out = []
    for b in range(bins):
        mask = which == b
        if mask.any():
            out.append((float(confidence[mask].mean()), float(correct[mask].mean()), int(mask.sum())))
    return out


def auroc(scores: Any, positives: Any) -> float:
    """Area under the ROC curve for ``scores`` ranking ``positives`` above negatives (ties count half)."""
    import numpy as np

    scores, positives = np.asarray(scores, dtype=float), np.asarray(positives, dtype=bool)
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # average ranks over ties
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def distinct_per_window(preds: Any, window: int = 500) -> list[int]:
    """Number of distinct predicted classes in consecutive windows of the stream (collapse check)."""
    import numpy as np

    preds = np.asarray(preds)
    return [int(len(np.unique(preds[start : start + window]))) for start in range(0, len(preds) - window + 1, window)]


def per_class_accuracy(labels: Any, preds: Any) -> dict[int, tuple[float, int]]:
    """class -> (accuracy, count)."""
    import numpy as np

    labels, preds = np.asarray(labels), np.asarray(preds)
    out: dict[int, tuple[float, int]] = {}
    for label in np.unique(labels):
        mask = labels == label
        out[int(label)] = (float((preds[mask] == label).mean()), int(mask.sum()))
    return out


def seed_spread(values: list[float]) -> tuple[float, float]:
    """(mean, sample standard deviation; 0 for a single value)."""
    values = list(values)
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), statistics.stdev(values) if len(values) > 1 else 0.0
