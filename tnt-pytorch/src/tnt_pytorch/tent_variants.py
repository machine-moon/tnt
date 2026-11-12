"""TENT modifications that wrap or configure ``Tent``; none of the TENT update logic is repeated here.

* ``IntermittentAdaptation`` (Modification 2): adapt on 1 batch in every ``every`` and run plain
  inference on the batches in between (cheaper, at some cost in accuracy).
* ``restrict_trainable`` / ``select_params`` (optional "which layers to adapt" test): train only the
  normalization layers under some module-name prefixes, or all except some. The other normalization
  layers behave as before in the forward pass but are not updated, so autograd stops at the earliest
  trainable layer.

Modification 1 (blended BatchNorm statistics) lives in ``bn_stats`` because it changes where the
statistics come from, not the update.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from tnt_pytorch.tent import collect_params


def _matches(module_name: str, prefix: str) -> bool:
    return module_name == prefix or module_name.startswith(prefix + ".")


def restrict_trainable(
    model: nn.Module,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] = (),
) -> tuple[list[nn.Parameter], list[str]]:
    """Keep gradients only for normalization parameters under ``include`` (all when None) and not under
    ``exclude``.

    Prefixes match whole dotted components (``blocks.1`` matches ``blocks.1.norm1`` but not
    ``blocks.10.norm1``). Raises if a prefix matches nothing, so a typo cannot silently change the run.
    """
    include = tuple(include) if include is not None else None
    exclude = tuple(exclude)
    if include is not None and not include:
        raise ValueError("include must be non-empty or None")
    all_params, all_names = collect_params(model)
    hits = dict.fromkeys((*(include or ()), *exclude), 0)
    kept_params: list[nn.Parameter] = []
    kept_names: list[str] = []
    for parameter, name in zip(all_params, all_names):
        module_name = name.rsplit(".", 1)[0]
        included = include is None
        for prefix in include or ():
            if _matches(module_name, prefix):
                hits[prefix] += 1
                included = True
        excluded = False
        for prefix in exclude:
            if _matches(module_name, prefix):
                hits[prefix] += 1
                excluded = True
        if included and not excluded:
            kept_params.append(parameter)
            kept_names.append(name)
        else:
            parameter.requires_grad_(False)
    unmatched = [prefix for prefix, count in hits.items() if count == 0]
    if unmatched:
        raise ValueError(f"layer prefixes matched no normalization parameters: {unmatched}")
    if not kept_params:
        raise ValueError("the layer selection leaves no parameters to adapt")
    return kept_params, kept_names


def select_params(
    include: Sequence[str] | None = None, exclude: Sequence[str] = ()
) -> Callable[[nn.Module], tuple[list[nn.Parameter], list[str]]]:
    """``select_params`` hook for ``setup_adaptation``."""
    include = tuple(include) if include is not None else None
    exclude = tuple(exclude)
    return lambda model: restrict_trainable(model, include, exclude)


class IntermittentAdaptation(nn.Module):
    """Adapt on every ``every``-th batch (the 1st, then every ``every`` after); plain inference otherwise.

    Wraps a ``Tent``-style module: ``reset()`` is passed through and also restarts the batch counter, so
    an episodic evaluation behaves the same whether or not the wrapper is present. The skipped batches
    still run the adapted model (same normalization statistics), only without the backward pass and
    the optimizer step.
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


__all__ = ["IntermittentAdaptation", "restrict_trainable", "select_params"]
