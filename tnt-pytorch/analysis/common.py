"""Shared loading helpers for the analysis scripts."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

DEFAULT_STREAM_WINDOW = 500

FLOATS = (
    "lr",
    "error",
    "accuracy",
    "entropy",
    "collapse_rate",
    "mean_confidence",
    "probe_first",
    "probe_last",
    "grad_norm_first",
    "grad_norm_mean",
    "grad_norm_max",
    "update_norm_mean",
    "mean_batch_ms",
    "median_batch_ms",
    "images_per_s",
    "peak_memory_mb",
    "baseline_memory_mb",
)
INTS = ("batch_size", "severity", "seed", "examples", "skip_examples", "batches", "trainable_params")


def _number(value: str, kind: type) -> Any:
    if value in ("", None):
        return None
    return kind(float(value)) if kind is int else float(value)


def load_metrics(outputs: str | Path) -> list[dict[str, Any]]:
    """All rows of every ``<outputs>/*/metrics.csv``, numeric columns converted."""
    rows: list[dict[str, Any]] = []
    for path in sorted(Path(outputs).glob("*/metrics.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                for key in FLOATS:
                    if key in row:
                        row[key] = _number(row[key], float)
                for key in INTS:
                    if key in row:
                        row[key] = _number(row[key], int)
                rows.append(row)
    return rows


def select(rows: list[dict[str, Any]], **where: Any) -> list[dict[str, Any]]:
    return [row for row in rows if all(row.get(key) == value for key, value in where.items())]


def mean(values: Any) -> float:
    values = [value for value in values if value is not None]
    return statistics.fmean(values) if values else float("nan")


def pct(value: float) -> str:
    return "n/a" if value != value else f"{100 * value:.1f}%"


def mean_accuracy(rows: list[dict[str, Any]], run: str) -> float:
    """Mean top-1 accuracy of one run over its corruptions (NaN if the run is missing)."""
    return mean(row["accuracy"] for row in rows if row["run"] == run)


def has_run(rows: list[dict[str, Any]], run: str) -> bool:
    return any(row["run"] == run for row in rows)


# --- cost profiles (``profile`` command, experiment 4) --------------------------------------------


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


def load_results(outputs: str | Path, run: str) -> dict[str, Any] | None:
    """A run's ``results.json`` (settings, adaptation info and the model-size block), or None."""
    import json

    path = Path(outputs) / run / "results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# --- per-layer BatchNorm statistics (``bnstats`` command, experiment 7) ---------------------------


def load_bn_stats(outputs: str | Path, run: str) -> list[dict[str, Any]]:
    path = Path(outputs) / run / "bn_stats.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in list(row.items()):
            if key in ("model", "corruption", "layer", "stage"):
                continue
            if key == "pooled":
                row[key] = value == "True"
                continue
            row[key] = float(value)
    return rows


# --- per-image predictions saved by every run ----------------------------------------------------


def load_predictions(outputs: str | Path, run: str, corruption: str, severity: int) -> dict[str, Any] | None:
    """``indices, labels, preds, entropy, confidence, loss`` (``loss`` = per-image cross-entropy; absent in
    runs made before it was recorded) (plus ``probe_per_batch`` and ``batch_sizes`` when
    the run used ``experiment.track_norm``) of one split, in stream order, or None."""
    import numpy as np

    path = Path(outputs) / run / "predictions" / f"{corruption}_s{severity}.npz"
    if not path.is_file():
        return None
    with np.load(path) as data:
        return {key: data[key] for key in data.files}


def collapse_per_window(preds: Any, window: int = 500) -> list[float]:
    """Share of the most common predicted class in consecutive windows of the stream (1.0 = collapsed)."""
    import numpy as np

    preds = np.asarray(preds)
    out = []
    for start in range(0, len(preds) - window + 1, window):
        _, counts = np.unique(preds[start : start + window], return_counts=True)
        out.append(float(counts.max() / window))
    return out


def accuracy_per_window(labels: Any, preds: Any, window: int = 500) -> list[float]:
    import numpy as np

    correct = np.asarray(labels) == np.asarray(preds)
    return [float(correct[start : start + window].mean()) for start in range(0, len(correct) - window + 1, window)]


def classification_metrics(labels: Any, preds: Any) -> dict[str, float]:
    """Top-1 accuracy and macro precision, recall and F1.

    Macro = computed per class, then averaged over every class that appears in the labels or the
    predictions (a class that is predicted but never present gets precision 0, which is how a collapse
    onto a few classes lowers macro precision). Classes with no predictions get precision 0.
    """
    import numpy as np

    labels, preds = np.asarray(labels), np.asarray(preds)
    if labels.size == 0:
        nan = float("nan")
        return {"accuracy": nan, "macro_precision": nan, "macro_recall": nan, "macro_f1": nan}
    classes = np.union1d(labels, preds)
    precision, recall, f1 = [], [], []
    for c in classes:
        tp = float(np.sum((preds == c) & (labels == c)))
        predicted, actual = float(np.sum(preds == c)), float(np.sum(labels == c))
        p = tp / predicted if predicted else 0.0
        r = tp / actual if actual else 0.0
        precision.append(p)
        recall.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return {
        "accuracy": float(np.mean(labels == preds)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
    }


def stream_windows(values: Any, window: int = 500) -> list[float]:
    """Mean of ``values`` (per-image correctness, entropy, ...) in consecutive windows of the stream."""
    import numpy as np

    values = np.asarray(values, dtype=float)
    return [float(values[start : start + window].mean()) for start in range(0, len(values) - window + 1, window)]


def spearman(x: Any, y: Any) -> float:
    """Spearman rank correlation (ties get their average rank); nan with fewer than 3 points or no spread."""
    import numpy as np

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.size < 3 or x.size != y.size:
        return float("nan")

    def ranks(values: Any) -> Any:
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        start = np.concatenate(([0], np.cumsum(counts)[:-1]))
        return (start + (counts - 1) / 2)[inverse]

    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def expected_calibration_error(confidence: Any, correct: Any, bins: int = 15) -> float:
    """ECE (optional metric): sum over equal-width confidence bins of (bin share) * |accuracy - confidence|."""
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
