"""The online TENT step."""

import copy

import torch
from torch import Tensor, nn

from tnt._validate import check_type
from tnt.tent._entropy import softmax_entropy
from tnt.tent._norm import NoNormalizationError, adapted_parameters


class Tent(nn.Module):
    """Predict each batch, then take one entropy-minimization step on the adapted parameters.

    Args:
        model: A model prepared with configure.
        optimizer: An optimizer over the model's adapted parameters.

    Raises:
        TypeError: If model or optimizer has the wrong type.
        NoNormalizationError: If no adapted parameter is trainable.
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        super().__init__()
        check_type(model, nn.Module, "model")
        check_type(optimizer, torch.optim.Optimizer, "optimizer")
        parameters = {name: parameter for name, parameter in adapted_parameters(model) if parameter.requires_grad}
        if not parameters:
            raise NoNormalizationError("model has no trainable normalization parameters; call configure first")
        self.model = model
        self.optimizer = optimizer
        self._adapted = parameters
        self._initial = {name: parameter.detach().clone() for name, parameter in parameters.items()}
        self._initial_optimizer = copy.deepcopy(optimizer.state_dict())

    def forward(self, images: Tensor) -> Tensor:
        """Predict images, then update the adapted parameters for the next batch.

        Args:
            images: A batch of images.

        Returns:
            The detached logits from before the update.

        Raises:
            TypeError: If the model does not return a tensor.
        """
        with torch.enable_grad():
            logits = self.model(images)
            check_type(logits, Tensor, "model output")
            softmax_entropy(logits).mean().backward()
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        return logits.detach()

    def reset(self) -> None:
        """Restore the adapted parameters and the optimizer to their initial state."""
        with torch.no_grad():
            for name, parameter in self._adapted.items():
                parameter.copy_(self._initial[name])
        self.optimizer.load_state_dict(copy.deepcopy(self._initial_optimizer))
