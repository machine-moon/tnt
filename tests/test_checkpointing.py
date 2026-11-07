import copy

import torch
from torch import nn

from tnt_pytorch.models import TinyCNN, enable_gradient_checkpointing


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(width, width, 3, padding=1)
        self.norm = nn.LayerNorm([width, 8, 8])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv(x).relu()) + x


class Stage(nn.Module):
    """timm-style stage: a ``blocks`` container the checkpointing targets."""

    def __init__(self, width: int, depth: int) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(x)


class Staged(nn.Module):
    """Tiny stand-in for a timm ConvNeXt: a stem plus a ``stages`` container."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.stages = nn.Sequential(Stage(8, 3))
        self.head = nn.Conv2d(8, 10, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x).relu())).mean(dim=(2, 3))


class StageFallback(nn.Module):
    """A stage without a ``blocks`` container: checkpointing wraps the stage."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.stages = nn.Sequential(nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.LayerNorm([8, 8, 8])))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x).relu()).mean(dim=(2, 3))


def _assert_identical_gradients(plain: nn.Module, checked: nn.Module) -> None:
    inputs = torch.randn(4, 3, 8, 8)
    plain(inputs).sum().backward()
    checked(inputs).sum().backward()
    assert torch.allclose(plain(inputs), checked(inputs))
    for plain_parameter, checked_parameter in zip(plain.parameters(), checked.parameters()):
        assert plain_parameter.grad is not None
        assert checked_parameter.grad is not None
        assert torch.allclose(plain_parameter.grad, checked_parameter.grad)


def test_block_checkpointing_preserves_gradients() -> None:
    torch.manual_seed(0)
    plain = Staged().eval()
    checked = enable_gradient_checkpointing(copy.deepcopy(plain).eval())
    _assert_identical_gradients(plain, checked)


def test_stage_fallback_checkpointing_preserves_gradients() -> None:
    torch.manual_seed(0)
    plain = StageFallback().eval()
    checked = enable_gradient_checkpointing(copy.deepcopy(plain).eval())
    _assert_identical_gradients(plain, checked)


def test_checkpointing_skips_inference() -> None:
    model = enable_gradient_checkpointing(Staged().eval())
    with torch.inference_mode():
        assert model(torch.randn(2, 3, 8, 8)).shape == (2, 10)


def test_checkpointing_ignores_non_staged_models() -> None:
    model = TinyCNN(num_classes=10)
    assert enable_gradient_checkpointing(model) is model
