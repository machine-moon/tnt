"""Report aggregation and figure data generation."""

from tnt_pytorch.reporting import tarek
from tnt_pytorch.reporting.cli import main
from tnt_pytorch.reporting.runs import Run, load_runs

__all__ = ["Run", "load_runs", "main", "tarek"]
