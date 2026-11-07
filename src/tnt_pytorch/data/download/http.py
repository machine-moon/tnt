"""Single-file HTTP download with resume and checksum verification."""

from __future__ import annotations

import time
from pathlib import Path

import requests

from tnt_pytorch.data.download.checksums import verify_md5


def download_file(url: str, destination: str | Path, *, expected_md5: str | None = None) -> Path:
    """Download one file with HTTP Range resume and checksum verification."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and expected_md5 is not None:
        try:
            verify_md5(destination, expected_md5)
            return destination
        except ValueError:
            destination.unlink()

    part = destination.with_suffix(destination.suffix + ".part")
    if part.is_file() and expected_md5 is not None:
        try:
            verify_md5(part, expected_md5)
            part.replace(destination)
            return destination
        except ValueError:
            pass

    while True:
        resume = part.stat().st_size if part.is_file() else 0
        headers = {"Range": f"bytes={resume}-"} if resume else {}
        with requests.get(url, headers=headers, stream=True, timeout=120) as response:
            if response.status_code == 416 and resume:
                part.unlink()
                continue
            response.raise_for_status()
            if response.status_code == 206:
                _, _, total_text = response.headers.get("content-range", "").rpartition("/")
                total = int(total_text) if total_text.isdigit() else None
                mode = "ab"
            else:
                total = int(response.headers.get("content-length", 0)) or None
                resume = 0
                mode = "wb"
            _stream_to_file(response, part, destination.name, mode, resume, total)
            break

    if expected_md5 is not None:
        verify_md5(part, expected_md5)
    part.replace(destination)
    return destination


def _stream_to_file(
    response: requests.Response,
    part: Path,
    name: str,
    mode: str,
    resume: int,
    total: int | None,
) -> None:
    downloaded = resume
    next_report = 0
    started = time.monotonic()
    with part.open(mode) as handle:
        for chunk in response.iter_content(chunk_size=1 << 20):
            if not chunk:
                continue
            handle.write(chunk)
            downloaded += len(chunk)
            if total and downloaded >= next_report:
                elapsed = max(time.monotonic() - started, 1e-6)
                print(
                    f"{name}: {100 * downloaded / total:.1f}% "
                    f"({downloaded / 1e6:.1f}/{total / 1e6:.1f} MB, "
                    f"{(downloaded - resume) / elapsed / 1e6:.1f} MB/s)"
                )
                next_report += max(total // 10, 1)


__all__ = ["download_file"]
