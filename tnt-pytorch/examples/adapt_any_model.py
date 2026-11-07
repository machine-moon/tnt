"""Adapt any PyTorch model with Tent in a few lines."""

from __future__ import annotations

import torch
from torchvision.models import resnet18

from tnt_pytorch import Tent, collect_params, configure_model, parameter_summary


def main() -> None:
    model = resnet18(weights=None)
    model = configure_model(model)
    params, names = collect_params(model)
    optimizer = torch.optim.Adam(params, lr=1e-3)
    tented = Tent(model, optimizer, steps=1, episodic=False)
    logits = tented(torch.randn(2, 3, 224, 224))
    print("logits:", tuple(logits.shape))
    print("adaptable parameters:", names)
    print("summary:", parameter_summary(model))


if __name__ == "__main__":
    main()
