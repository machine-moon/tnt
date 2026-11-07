"""Compatibility re-exports for the evaluation package.

Implementation lives in :mod:`tnt_pytorch.evaluation`.  This module keeps the original
``tnt_pytorch.evaluate`` import path stable for downstream code and tests.
"""

from __future__ import annotations

from tnt_pytorch.evaluation import (
    BatchRecord,
    BenchmarkResult,
    BenchmarkRow,
    build_optimizer,
    evaluate,
    reset,
    run_benchmark,
    save_run,
    setup_adaptation,
)
from tnt_pytorch.metrics import MetricAccumulator

__all__ = [
    "BatchRecord",
    "BenchmarkResult",
    "BenchmarkRow",
    "MetricAccumulator",
    "build_optimizer",
    "evaluate",
    "reset",
    "run_benchmark",
    "save_run",
    "setup_adaptation",
]
