"""TENT test-time adaptation on ImageNet-C weather, reproducible across models and hardware."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tnt")
except PackageNotFoundError:
    __version__ = "0.0.0"

__all__ = ["__version__"]
