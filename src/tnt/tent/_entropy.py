"""Shannon entropy of softmax predictions."""

import torch
from torch import Tensor

from tnt._validate import check_type


def softmax_entropy(logits: Tensor) -> Tensor:
    """Compute the per-example entropy of softmax predictions, in nats.

    Args:
        logits: Class scores with classes on the last dimension.

    Returns:
        Entropies with the last dimension removed.

    Raises:
        TypeError: If logits is not a tensor.
    """
    check_type(logits, Tensor, "logits")
    log_probabilities = torch.log_softmax(logits, dim=-1)
    return -(log_probabilities.exp() * log_probabilities).sum(dim=-1)
