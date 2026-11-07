"""TENT wrapper and the online entropy-minimization step."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn

from tnt_pytorch.adaptation.entropy import extract_logits, softmax_entropy


class Tent(nn.Module):
    """Adapt normalization affine parameters by prediction entropy minimization."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps: int = 1,
        episodic: bool = False,
        *,
        logits_fn: Callable[[Any], Tensor] | str | None = None,
        forward_fn: Callable[[nn.Module, Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError("model must be a torch.nn.Module")
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")

        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.logits_fn = logits_fn
        self.forward_fn = forward_fn
        self.model_state, self.optimizer_state = copy_model_and_optimizer(model, optimizer)

    def forward(self, x: Tensor) -> Any:
        if self.episodic:
            self.reset()
        outputs: Any = None
        for _ in range(self.steps):
            outputs = forward_and_adapt(
                x,
                self.model,
                self.optimizer,
                logits_fn=self.logits_fn,
                forward_fn=self.forward_fn,
            )
        return outputs

    def reset(self) -> None:
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)


@torch.enable_grad()
def forward_and_adapt(
    x: Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    logits_fn: Callable[[Any], Tensor] | str | None = None,
    forward_fn: Callable[[nn.Module, Tensor], Any] | None = None,
) -> Any:
    """Forward, minimize batch entropy, update, and return the pre-update output."""
    outputs = model(x) if forward_fn is None else forward_fn(model, x)
    loss = softmax_entropy(extract_logits(outputs, logits_fn), dim=1).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return outputs


def copy_model_and_optimizer(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Copy model and optimizer state for episodic resets."""
    return deepcopy(model.state_dict()), deepcopy(optimizer.state_dict())


def load_model_and_optimizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
) -> None:
    """Restore model and optimizer state."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)
