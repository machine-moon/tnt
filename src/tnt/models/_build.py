"""timm model construction with its evaluation preprocessing."""

from pathlib import Path

from torch import nn

from tnt._validate import check, check_type
from tnt.data import Preprocess
from tnt.models._weights import load_weights


def build_model(
    name: str, *, weights: str | Path | None = None, sha256: str | None = None
) -> tuple[nn.Module, Preprocess]:
    """Create a timm classifier in evaluation mode with its preprocessing.

    Args:
        name: timm model name, for example resnet50.tv_in1k.
        weights: Local safetensors state dict; timm's pretrained weights are downloaded if omitted.
        sha256: Required digest of weights.

    Returns:
        The model and its preprocessing at the pretrained resolution.

    Raises:
        TypeError: If name is not a string.
        ValueError: If name is empty, weights lack a digest, or the digest differs.
        FileNotFoundError: If weights do not exist.
    """
    import timm
    from timm.data import resolve_data_config

    check_type(name, str, "name")
    check(bool(name), "name must not be empty")
    check(weights is None or sha256 is not None, "weights require an sha256 digest")
    model = timm.create_model(name, pretrained=weights is None)
    if weights is not None and sha256 is not None:
        load_weights(model, weights, sha256=sha256)
    config = resolve_data_config({}, model=model)
    size = int(config["input_size"][-1])
    mean, std = (tuple(float(value) for value in config[key]) for key in ("mean", "std"))
    preprocess = Preprocess(
        size=size,
        resize_size=round(size / float(config.get("crop_pct", 0.875))),
        mean=(mean[0], mean[1], mean[2]),
        std=(std[0], std[1], std[2]),
    )
    return model.eval(), preprocess
