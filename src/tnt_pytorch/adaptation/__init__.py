"""TENT building blocks: affine parameters, entropy, and the adaptation step."""

from tnt_pytorch.adaptation.affine import (
    NORM_TYPES,
    NoAdaptableNormalizationError,
    check_model,
    collect_params,
    configure_model,
    parameter_summary,
)
from tnt_pytorch.adaptation.core import (
    Tent,
    copy_model_and_optimizer,
    forward_and_adapt,
    load_model_and_optimizer,
)
from tnt_pytorch.adaptation.entropy import extract_logits, softmax_entropy

__all__ = [
    "NORM_TYPES",
    "NoAdaptableNormalizationError",
    "Tent",
    "check_model",
    "collect_params",
    "configure_model",
    "copy_model_and_optimizer",
    "extract_logits",
    "forward_and_adapt",
    "load_model_and_optimizer",
    "parameter_summary",
    "softmax_entropy",
]
