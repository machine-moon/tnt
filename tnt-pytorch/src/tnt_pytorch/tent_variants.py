"""Which normalization layers TENT adapts: a diagnostic ablation on top of ``Tent``; none of the TENT
update logic is repeated here.

``restrict_trainable`` / ``select_params`` train only the normalization layers under some module-name
prefixes, or all except some (experiment 11 freezes the final norm before the classifier; the optional
"which layers matter" runs adapt one stage at a time). The other normalization layers behave as before
in the forward pass but are not updated, so autograd stops at the earliest trainable layer.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from torch import nn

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


__all__ = ["restrict_trainable", "select_params"]
