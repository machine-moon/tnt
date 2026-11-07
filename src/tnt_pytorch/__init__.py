"""Tent for PyTorch: fully test-time adaptation on ImageNet-C weather."""

from importlib.metadata import PackageNotFoundError, version

from tnt_pytorch.device import device_info, resolve_device
from tnt_pytorch.metrics import MetricAccumulator
from tnt_pytorch.models import (
    ModelConfig,
    ModelSpec,
    TinyCNN,
    build_model,
    load_checkpoint,
    save_checkpoint,
)
from tnt_pytorch.norm import Norm
from tnt_pytorch.tent import (
    NORM_TYPES,
    NoAdaptableNormalizationError,
    Tent,
    check_model,
    collect_params,
    configure_model,
    extract_logits,
    parameter_summary,
    softmax_entropy,
)

try:
    __version__ = version("tnt-pytorch")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.1.0"

__all__ = [
    "NORM_TYPES",
    "MetricAccumulator",
    "ModelConfig",
    "ModelSpec",
    "NoAdaptableNormalizationError",
    "Norm",
    "Tent",
    "TinyCNN",
    "build_model",
    "check_model",
    "collect_params",
    "configure_model",
    "device_info",
    "extract_logits",
    "load_checkpoint",
    "parameter_summary",
    "resolve_device",
    "save_checkpoint",
    "softmax_entropy",
    "__version__",
]
