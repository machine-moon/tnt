import tarfile
from pathlib import Path

import pytest

from tnt_pytorch.data.download import WEATHER_ARCHIVE, md5sum, safe_extract, verify_md5


def test_weather_archive_metadata() -> None:
    assert WEATHER_ARCHIVE["file"] == "weather.tar"
    assert len(WEATHER_ARCHIVE["md5"]) == 32


def test_md5_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "payload.bin"
    path.write_bytes(b"tent")
    digest = md5sum(path)
    verify_md5(path, digest)
    with pytest.raises(ValueError):
        verify_md5(path, "0" * 32)


def test_safe_extract_rejects_parent_paths(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.tar"
    payload = tmp_path / "payload.txt"
    payload.write_text("tent")
    with tarfile.open(archive, "w") as handle:
        handle.add(payload, arcname="../payload.txt")
    with pytest.raises(ValueError):
        safe_extract(archive, tmp_path / "out")


def test_safe_extract_writes_normal_archive(tmp_path: Path) -> None:
    archive = tmp_path / "safe.tar"
    payload = tmp_path / "payload.txt"
    payload.write_text("tent")
    with tarfile.open(archive, "w") as handle:
        handle.add(payload, arcname="nested/payload.txt")
    safe_extract(archive, tmp_path / "out")
    assert (tmp_path / "out" / "nested" / "payload.txt").read_text() == "tent"
