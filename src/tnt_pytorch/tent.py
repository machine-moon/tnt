"""Compatibility re-exports for the TENT adaptation package.

Implementation lives in :mod:`tnt_pytorch.adaptation`.  This module keeps the original
``tnt_pytorch.tent`` import path stable for downstream code and examples.
"""

from __future__ import annotations

from tnt_pytorch.adaptation import (
    NORM_TYPES,
    NoAdaptableNormalizationError,
    Tent,
    check_model,
    collect_params,
    configure_model,
    copy_model_and_optimizer,
    extract_logits,
    forward_and_adapt,
    load_model_and_optimizer,
    parameter_summary,
    softmax_entropy,
)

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
