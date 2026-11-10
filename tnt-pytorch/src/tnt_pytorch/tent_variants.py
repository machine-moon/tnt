"""Opt-in TENT variants. They plug into the hooks of ``Tent`` / ``setup_adaptation``; none of the TENT
update logic is repeated here.

* ``EntropyFilter``: pass as ``reduce`` so only confident samples enter the loss, and a batch with no
  confident sample skips backward and the optimizer step.
* ``restrict_trainable``: pass (with prefixes bound) as ``select_params`` so only the normalization
  layers under the given module-name prefixes are trained.
* ``IntermittentAdaptation``: wrap an adapted model so it only adapts every ``every``-th batch and runs
  plain inference in between (cheaper, at some cost in accuracy).
* ``ComeObjective``: pass as ``objective`` to replace entropy with the COME loss (Zhang et al., ICLR 2025).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from tnt_pytorch.tent import collect_params


class EntropyFilter:
    """Loss reducer: mean entropy over samples with entropy below ``threshold`` (nats).

    EATA's choice is ``0.4 * ln(num_classes)``. Counters accumulate until ``reset_counters``.
    """

    def __init__(self, threshold: float) -> None:
        if threshold <= 0:
            raise ValueError("threshold must be positive")
        self.threshold = threshold
        self.reset_counters()

    def __call__(self, entropy: Tensor) -> Tensor | None:
        mask = (entropy.detach() < self.threshold).to(entropy.dtype)
        used = int(mask.sum().item())
        self.samples_seen += int(entropy.numel())
        self.samples_used += used
        self.batches_seen += 1
        if used == 0:
            self.batches_skipped += 1
            return None
        return (entropy * mask).sum() / used

    def reset_counters(self) -> None:
        self.samples_seen = 0
        self.samples_used = 0
        self.batches_seen = 0
        self.batches_skipped = 0

    @property
    def fraction_used(self) -> float:
        return self.samples_used / self.samples_seen if self.samples_seen else 0.0


def restrict_trainable(model: nn.Module, prefixes: Sequence[str]) -> tuple[list[nn.Parameter], list[str]]:
    """Keep gradients only for normalization parameters under the given module-name prefixes.

    Prefixes match whole dotted components (``blocks.1`` matches ``blocks.1.norm1`` but not
    ``blocks.10.norm1``). Other normalization layers behave as before in the forward pass (BatchNorm
    still uses batch statistics) but are frozen, so autograd stops at the earliest trainable layer.
    Raises if a prefix matches nothing, so a typo cannot silently train nothing.
    """
    prefixes = tuple(prefixes)
    if not prefixes:
        raise ValueError("prefixes must be non-empty")
    all_params, all_names = collect_params(model)
    hits = dict.fromkeys(prefixes, 0)
    kept_params: list[nn.Parameter] = []
    kept_names: list[str] = []
    for parameter, name in zip(all_params, all_names):
        module_name = name.rsplit(".", 1)[0]
        matched = [p for p in prefixes if module_name == p or module_name.startswith(p + ".")]
        for prefix in matched:
            hits[prefix] += 1
        if matched:
            kept_params.append(parameter)
            kept_names.append(name)
        else:
            parameter.requires_grad_(False)
    unmatched = [prefix for prefix, count in hits.items() if count == 0]
    if unmatched:
        raise ValueError(f"trainable prefixes matched no normalization parameters: {unmatched}")
    return kept_params, kept_names


def select_by_prefix(prefixes: Sequence[str]) -> Callable[[nn.Module], tuple[list[nn.Parameter], list[str]]]:
    """``select_params`` hook for ``setup_adaptation`` that trains only the given prefixes."""
    prefixes = tuple(prefixes)
    return lambda model: restrict_trainable(model, prefixes)


class IntermittentAdaptation(nn.Module):
    """Adapt on every ``every``-th batch (the 1st, then every ``every`` after); plain inference otherwise.

    Wraps a ``Tent``-style module: ``reset()`` is passed through and also restarts the batch counter, so
    an episodic evaluation behaves the same whether or not the wrapper is present.
    """

    def __init__(self, adapted: nn.Module, every: int) -> None:
        super().__init__()
        if every < 1:
            raise ValueError("every must be at least 1")
        self.adapted = adapted
        self.every = every
        self.counter = 0

    @property
    def model(self) -> nn.Module:
        inner = getattr(self.adapted, "model", None)
        if not isinstance(inner, nn.Module):
            raise TypeError("the wrapped module has no .model to run plain inference with")
        return inner

    def forward(self, x: Tensor) -> Any:
        due = self.counter % self.every == 0
        self.counter += 1
        if due:
            return self.adapted(x)
        with torch.no_grad():
            return self.model(x)

    def reset(self) -> None:
        self.counter = 0
        reset = getattr(self.adapted, "reset", None)
        if callable(reset):
            reset()


def come_opinion(logits: Tensor, tau: float = 1.0) -> tuple[Tensor, Tensor]:
    """Belief masses ``(B, K)`` and uncertainty mass ``(B, 1)`` from logits (COME, Eqs. 2-3 and 9).

    The logits become Dirichlet evidence ``e = exp(f) - 1`` (so ``alpha = e + 1 = exp(f)``), with strength
    ``S = sum(alpha) = sum(e) + K``, belief ``b_k = e_k / S`` and uncertainty ``u = K / S``; they always
    sum to one. Before that, the logits are rescaled to ``f / ||f|| * ||f||.detach() * tau`` (Eq. 9): the
    values are unchanged for ``tau = 1`` but no gradient flows through the logit norm, which keeps
    ``u`` from being trained away.

    Not specified in the paper, so decided here: ``exp(f) - 1`` is negative for ``f < 0``, which would give
    negative belief. The evidence is clamped at zero (classes with a negative logit carry no evidence),
    and logits are capped at 60 so ``exp`` cannot overflow.
    """
    logits = logits.float()
    norm = logits.norm(p=2, dim=1, keepdim=True)
    scaled = logits / (norm + 1e-12) * norm.detach() * tau
    evidence = torch.expm1(scaled.clamp(max=60.0)).clamp_min(0.0)
    classes = logits.shape[1]
    strength = evidence.sum(dim=1, keepdim=True) + classes
    return evidence / strength, classes / strength


def come_loss(logits: Tensor, tau: float = 1.0) -> Tensor:
    """Per-sample COME loss: entropy of the opinion ``[b_1..b_K, u]`` (Eq. 6), shape ``(B,)``."""
    belief, uncertainty = come_opinion(logits, tau)
    opinion = torch.cat([belief, uncertainty], dim=1)
    return -(opinion * opinion.clamp_min(1e-12).log()).sum(dim=1)


class ComeObjective:
    """``objective`` hook for ``Tent``: the batch mean of the COME loss."""

    def __init__(self, tau: float = 1.0) -> None:
        if tau <= 0:
            raise ValueError("tau must be positive")
        self.tau = tau

    def __call__(self, logits: Tensor) -> Tensor:
        return come_loss(logits, self.tau).mean()


__all__ = [
    "ComeObjective",
    "EntropyFilter",
    "IntermittentAdaptation",
    "come_loss",
    "come_opinion",
    "restrict_trainable",
    "select_by_prefix",
]
