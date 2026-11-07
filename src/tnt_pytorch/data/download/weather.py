"""ImageNet-C weather archive metadata and orchestration."""

from __future__ import annotations

from pathlib import Path

from tnt_pytorch.data.download.archive import safe_extract
from tnt_pytorch.data.download.parallel import download_parallel

WEATHER_ARCHIVE = {
    "record": "2235448",
    "file": "weather.tar",
    "md5": "33ffea4db4d93fe4a428c40a6ce0c25d",
}


def download_imagenet_c_weather(
    root: str | Path = "data",
    *,
    force: bool = False,
    workers: int = 8,
) -> Path:
    """Download and extract the official ImageNet-C weather archive."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / WEATHER_ARCHIVE["file"]
    if force:
        for path in root.glob("weather.tar*"):
            path.unlink()

    url = f"https://zenodo.org/records/{WEATHER_ARCHIVE['record']}/files/{WEATHER_ARCHIVE['file']}?download=1"
    download_parallel(url, target, expected_md5=WEATHER_ARCHIVE["md5"], workers=workers)
    safe_extract(target, root)
    nested = root / "ImageNet-C"
    return nested if nested.is_dir() else root


__all__ = ["WEATHER_ARCHIVE", "download_imagenet_c_weather"]
