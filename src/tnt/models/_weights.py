"""Checksummed safetensors weights."""

import hashlib
import logging
import shutil
from pathlib import Path

from safetensors.torch import load_file, save_file
from torch import nn

from tnt._validate import check, check_type

_log = logging.getLogger(__name__)


def file_sha256(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file.

    Args:
        path: The file.

    Returns:
        The digest.
    """
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_weights(path: str | Path, sha256: str) -> Path:
    """Check that a weights file exists and has the expected digest.

    Args:
        path: The weights file.
        sha256: Expected hex digest.

    Returns:
        The path.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the digest differs.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"weights not found: {source} (fetch them with: tnt weights --fetch)")
    actual = file_sha256(source)
    check(actual == sha256.lower(), f"{source}: sha256 {actual} does not match {sha256}")
    return source


def load_weights(model: nn.Module, path: str | Path, *, sha256: str) -> nn.Module:
    """Verify a safetensors state dict, then load it strictly.

    Args:
        model: The model to load into.
        path: The weights file.
        sha256: Expected hex digest.

    Returns:
        The same model.

    Raises:
        TypeError: If model is not a module.
        FileNotFoundError: If the file does not exist.
        ValueError: If the digest differs.
    """
    check_type(model, nn.Module, "model")
    model.load_state_dict(load_file(str(verify_weights(path, sha256))), strict=True)
    return model


def fetch_weights(name: str, destination: str | Path, *, sha256: str) -> Path:
    """Place a timm model's pretrained weights at destination and verify them.

    The Hub file timm/<name>/model.safetensors is used as is when its digest matches; otherwise the
    weights are timm's pretrained state dict saved with safetensors, which reproduces byte for byte.
    An existing file with the expected digest is kept.

    Args:
        name: timm model name, also the Hub repository under the timm organization.
        destination: Where to place the weights.
        sha256: Expected hex digest.

    Returns:
        The destination path.

    Raises:
        ValueError: If neither form has the expected digest.
    """
    target = Path(destination)
    if target.is_file():
        return verify_weights(target, sha256)
    from huggingface_hub import hf_hub_download

    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".partial")
    downloaded = Path(hf_hub_download(f"timm/{name}", "model.safetensors"))
    if file_sha256(downloaded) == sha256.lower():
        shutil.copyfile(downloaded, pending)
    else:
        import timm

        _log.info("%s: re-serializing timm's state dict", name)
        state = timm.create_model(name, pretrained=True).state_dict()
        save_file({key: value.detach().cpu() for key, value in state.items()}, str(pending))
    try:
        verify_weights(pending, sha256)
    except ValueError:
        pending.unlink()
        raise
    return pending.replace(target)
