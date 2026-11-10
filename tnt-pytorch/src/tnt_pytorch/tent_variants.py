"""Opt-in TENT variants. They plug into the hooks of ``Tent`` / ``setup_adaptation``; none of the TENT
update logic is repeated here.

* ``EntropyFilter``: pass as ``reduce`` so only confident samples enter the loss, and a batch with no
  confident sample skips backward and the optimizer step.
* ``restrict_trainable``: pass (with prefixes bound) as ``select_params`` so only the normalization
  layers under the given module-name prefixes are trained.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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


__all__ = ["EntropyFilter", "restrict_trainable", "select_by_prefix"]
