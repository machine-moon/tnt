import pytest

from tnt_pytorch.models import ModelConfig, build_model
from tnt_pytorch.tent import collect_params, configure_model

pytest.importorskip("timm")


def test_timm_spec_and_tent_compatibility() -> None:
    model, spec = build_model(ModelConfig(source="timm", name="resnet18", pretrained=False, num_classes=10))
    assert spec.source == "timm"
    assert spec.input_size == 224
    assert spec.crop_size == 224
    assert spec.resize_size is not None and spec.resize_size >= 224
    assert spec.normalize == "imagenet"
    assert spec.mean == (0.485, 0.456, 0.406)
    assert spec.std == (0.229, 0.224, 0.225)
    configure_model(model)
    params, names = collect_params(model)
    assert params and any("bn" in name for name in names)
