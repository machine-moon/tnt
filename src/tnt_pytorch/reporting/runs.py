"""Run discovery and common ordering helpers for report aggregation."""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

MODEL_ORDER = {"resnet50": 0, "convnext_large": 1, "resnetrs420": 2, "convnext_tiny": 3}
METHOD_ORDER = {"source": 0, "norm": 1, "tent": 2}

_MODEL_NAMES = {
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-T",
    "convnext_large": "ConvNeXt-Large",
    "resnetrs420": "ResNet-RS-420",
}
_MODEL_CODES = {
    "resnet50": "r50",
    "convnext_tiny": "cnext_t",
    "convnext_large": "cnext_l",
    "resnetrs420": "rs420",
}
_METHOD_NAMES = {"source": "Source", "norm": "Norm", "tent": "TENT"}


@dataclass(frozen=True)
class Run:
    """One model/method/seed run loaded from a results directory."""

    model: str
    method: str
    seed: int
    rows: tuple[dict[str, Any], ...]
    batches: tuple[dict[str, Any], ...] = ()
    adapted_share: float = 0.0

    @property
    def examples(self) -> int:
        return sum(int(row["examples"]) for row in self.rows)

    def mean(self, key: str, **where: Any) -> float:
        values = [float(row[key]) for row in self.rows if all(row[k] == v for k, v in where.items())]
        return statistics.fmean(values) if values else float("nan")

    @property
    def mean_error(self) -> float:
        return self.mean("error")

    @property
    def severity5_error(self) -> float:
        return self.mean("error", severity=5)

    @property
    def compute_seconds(self) -> float:
        return sum(float(batch.get("seconds", 0.0)) for batch in self.batches)

    @property
    def batch_examples(self) -> int:
        return sum(int(batch.get("examples", 0)) for batch in self.batches)

    @property
    def images_per_second(self) -> float:
        return self.batch_examples / self.compute_seconds if self.compute_seconds else float("nan")


def load_runs(root: Path) -> list[Run]:
    """Load every ``results.json`` below a tier directory."""
    runs: list[Run] = []
    for path in sorted(root.glob("*/imagenet-c_weather_*_seed*/results.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        method, _, seed_text = path.parent.name.removeprefix("imagenet-c_weather_").rpartition("_seed")
        rows = tuple(payload.get("rows", ()))
        if not rows:
            continue

        batches = _read_batches(path.parent / "batches.jsonl")
        adaptation = payload.get("adaptation", {})
        runs.append(
            Run(
                model=path.parent.parent.name,
                method=method,
                seed=int(seed_text),
                rows=rows,
                batches=batches,
                adapted_share=float(adaptation.get("adapted_parameter_share", 0.0) or 0.0),
            )
        )
    return runs


def _read_batches(path: Path) -> tuple[dict[str, Any], ...]:
    if not path.is_file():
        return ()
    return tuple(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def group(runs: Iterable[Run], keys: tuple[str, ...]) -> dict[tuple[Any, ...], list[Run]]:
    """Group runs by one or more dataclass fields."""
    grouped: dict[tuple[Any, ...], list[Run]] = {}
    for run in runs:
        grouped.setdefault(tuple(getattr(run, key) for key in keys), []).append(run)
    return grouped


def group_order(key: tuple[str, str]) -> tuple[int, int]:
    """Sort by a readable model and method order rather than alphabetically."""
    model, method = key
    return (MODEL_ORDER.get(model, 99), METHOD_ORDER.get(method, 99))


def run_order(run: Run) -> tuple[int, int, int]:
    """Sort runs by model, method, then seed."""
    return (*group_order((run.model, run.method)), run.seed)


def model_name(model: str) -> str:
    """Display name for a model directory."""
    return _MODEL_NAMES.get(model, model)


def method_name(method: str) -> str:
    """Display name for an adaptation method."""
    return _METHOD_NAMES.get(method, method)


def short_model(model: str) -> str:
    """Compact model code used in plot column names."""
    return _MODEL_CODES.get(model, model)


__all__ = [
    "MODEL_ORDER",
    "METHOD_ORDER",
    "Run",
    "group",
    "group_order",
    "load_runs",
    "method_name",
    "model_name",
    "run_order",
    "short_model",
]
