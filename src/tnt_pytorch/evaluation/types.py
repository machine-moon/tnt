"""Benchmark result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tnt_pytorch.metrics import MetricAccumulator


@dataclass(frozen=True)
class BenchmarkRow:
    """Metrics for one ImageNet-C weather combination."""

    corruption: str
    severity: int
    epochs: int
    manifest: str
    metrics: MetricAccumulator

    def to_dict(self) -> dict[str, Any]:
        return {
            "corruption": self.corruption,
            "severity": self.severity,
            "epochs": self.epochs,
            "manifest": self.manifest,
            **self.metrics.to_dict(),
        }


@dataclass(frozen=True)
class BenchmarkResult:
    """Complete weather benchmark result."""

    config: dict[str, Any]
    model: dict[str, Any]
    device: dict[str, Any]
    normalize: str | None
    adaptation: dict[str, Any]
    rows: tuple[BenchmarkRow, ...] = field(default_factory=tuple)
    elapsed_seconds: float = 0.0

    @property
    def mean_error(self) -> float:
        return _mean([row.metrics.error for row in self.rows])

    @property
    def severity5_mean_error(self) -> float:
        return _mean([row.metrics.error for row in self.rows if row.severity == 5])

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "model": self.model,
            "device": self.device,
            "normalize": self.normalize,
            "adaptation": self.adaptation,
            "rows": [row.to_dict() for row in self.rows],
            "mean_error": self.mean_error,
            "severity5_mean_error": self.severity5_mean_error,
            "elapsed_seconds": self.elapsed_seconds,
        }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


__all__ = ["BenchmarkResult", "BenchmarkRow"]
