"""Prediction entropy and logits extraction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor


def softmax_entropy(logits: Tensor, dim: int = 1) -> Tensor:
    """Entropy of a softmax distribution computed from logits."""
    log_probs = torch.log_softmax(logits, dim=dim)
    return -(log_probs.exp() * log_probs).sum(dim=dim)


def extract_logits(outputs: Any, logits_fn: Callable[[Any], Tensor] | str | None = None) -> Tensor:
    """Extract logits from a tensor, wrapper object, or dictionary."""
    if logits_fn is None:
        if not isinstance(outputs, Tensor):
            raise TypeError("model returned a non-tensor output; pass logits_fn")
        return outputs

    if callable(logits_fn):
        logits = logits_fn(outputs)
    elif isinstance(logits_fn, str):
        value = outputs
        for part in logits_fn.split("."):
            value = value[part] if isinstance(value, dict) else getattr(value, part)
        logits = value
    else:
        raise TypeError("logits_fn must be callable, a dotted path, or None")

    if not isinstance(logits, Tensor):
        raise TypeError("logits_fn did not return a torch.Tensor")
    return logits
