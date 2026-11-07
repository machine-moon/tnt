"""Evaluation engine, adaptation setup, benchmark orchestration, and artifacts."""

from tnt_pytorch.evaluation.adaptation import build_optimizer, reset, setup_adaptation
from tnt_pytorch.evaluation.artifacts import save_run
from tnt_pytorch.evaluation.benchmark import run_benchmark
from tnt_pytorch.evaluation.engine import BatchRecord, evaluate
from tnt_pytorch.evaluation.types import BenchmarkResult, BenchmarkRow

__all__ = [
    "BatchRecord",
    "BenchmarkResult",
    "BenchmarkRow",
    "build_optimizer",
    "evaluate",
    "reset",
    "run_benchmark",
    "save_run",
    "setup_adaptation",
]
