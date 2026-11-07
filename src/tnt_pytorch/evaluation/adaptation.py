"""Adaptation method setup: source, norm, and TENT."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from tnt_pytorch.adaptation import (
    Tent,
    check_model,
    collect_params,
    configure_model,
    parameter_summary,
)
from tnt_pytorch.config import AdaptConfig, Config
from tnt_pytorch.models import ModelSpec, enable_gradient_checkpointing
from tnt_pytorch.norm import Norm
from tnt_pytorch.norm import parameter_summary as norm_parameter_summary


def setup_adaptation(
    model: nn.Module,
    config: Config,
    spec: ModelSpec,
) -> tuple[nn.Module, dict[str, Any]]:
    """Configure source, norm, or TENT on a device-placed model."""
    if config.adapt.method == "source":
        model.eval()
        return model, {"method": "source", "adapted_parameter_share": 0.0}

    if config.adapt.method == "norm":
        normed = Norm(model, eps=config.adapt.bn_eps, momentum=config.adapt.bn_momentum)
        summary = norm_parameter_summary(normed.model)
        return normed, {
            "method": "norm",
            "bn_modules": summary["batch_norm_modules"],
            "adapted_parameter_share": 0.0,
        }

    model = configure_model(model)
    if config.adapt.gradient_checkpoint:
        # Identical gradients, a fraction of the activation memory: needed to
        # fit ConvNeXtV2-Huge fwd+bwd at batch 64 / 384px on one 32 GiB chip.
        enable_gradient_checkpointing(model)
    params, names = collect_params(model)
    check_model(model)
    optimizer = build_optimizer(params, config.adapt)
    tented = Tent(
        model,
        optimizer,
        steps=config.adapt.steps,
        episodic=config.adapt.episodic,
        logits_fn=spec.logits_fn,
    )
    summary = parameter_summary(model)
    return tented, {
        "method": "tent",
        **summary,
        "parameters": names,
        "adapted_parameter_share": summary["fraction"],
    }


def build_optimizer(params: list[nn.Parameter], adapt: AdaptConfig) -> torch.optim.Optimizer:
    """Build the optimizer configured for TENT."""
    if adapt.optimizer == "adam":
        return torch.optim.Adam(
            params,
            lr=adapt.lr,
            betas=(adapt.beta1, adapt.beta2),
            weight_decay=adapt.weight_decay,
        )
    return torch.optim.SGD(
        params,
        lr=adapt.lr,
        momentum=adapt.momentum,
        weight_decay=adapt.weight_decay,
    )


def reset(model: nn.Module) -> None:
    """Reset an adaptation wrapper when supported."""
    reset_fn = getattr(model, "reset", None)
    if callable(reset_fn):
        reset_fn()


__all__ = ["build_optimizer", "reset", "setup_adaptation"]
