"""Download, verify, and extract the official ImageNet-C weather archive."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

from tnt_pytorch.config import IMAGENET_C_WEATHER

# Zenodo record 2235448 is ImageNet-C (record 3565846 is ImageNet-P, a different dataset).
WEATHER_ARCHIVE = {
    "file": "weather.tar",
    "url": "https://zenodo.org/records/2235448/files/weather.tar?download=1",
    "md5": "33ffea4db4d93fe4a428c40a6ce0c25d",
}
_CHUNK = 1 << 20


def md5sum(path: str | Path) -> str:
    """MD5 hex digest of a file, read in chunks."""
    digest = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_md5(path: str | Path, expected: str) -> None:
    """Raise ValueError when the file's MD5 differs from ``expected``."""
    actual = md5sum(path)
    if actual != expected.lower():
        raise ValueError(f"md5 mismatch for {path}: expected {expected}, got {actual}")


def safe_extract(archive: str | Path, destination: str | Path) -> None:
    """Extract a tar archive, refusing members that would land outside ``destination``."""
    root = Path(destination).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as handle:
        members = handle.getmembers()
        for member in members:
            target = (root / member.name).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"unsafe path in archive: {member.name!r}")
            if member.issym() or member.islnk():
                anchor = target.parent if member.issym() else root
                linked = (anchor / member.linkname).resolve()
                if linked != root and root not in linked.parents:
                    raise ValueError(f"unsafe link in archive: {member.name!r} -> {member.linkname!r}")
        if hasattr(tarfile, "data_filter"):
            handle.extractall(root, members=members, filter="data")
        else:  # Python without extraction filters: the member checks above are the only guard
            handle.extractall(root, members=members)


def download_file(url: str, destination: str | Path, *, chunk_size: int = _CHUNK) -> Path:
    """Download ``url`` to ``destination``, resuming a partial ``.part`` file when the server allows."""
    final = Path(destination)
    partial = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"} if start else {})
    try:
        response = urllib.request.urlopen(request, timeout=60)  # noqa: S310 - fixed https URL
    except urllib.error.HTTPError as error:
        if error.code != 416:  # 416: the partial file already holds everything
            raise
        partial.replace(final)
        return final
    with response:
        resumed = start > 0 and response.status == 206
        if not resumed:
            start = 0
        total = start + int(response.headers.get("Content-Length", 0))
        done = start
        next_report = done
        with partial.open("ab" if resumed else "wb") as handle:
            while chunk := response.read(chunk_size):
                handle.write(chunk)
                done += len(chunk)
                if done >= next_report:
                    print(f"  {done / 1e9:6.2f} / {total / 1e9:.2f} GB", file=sys.stderr, flush=True)
                    next_report = done + 512 * _CHUNK
    partial.replace(final)
    return final


def download_imagenet_c_weather(root: str | Path, *, force: bool = False) -> Path:
    """Fetch ImageNet-C ``weather.tar`` into ``<root>/ImageNet-C`` and return that folder.

    Does nothing when all four weather corruptions are already extracted, unless ``force``. The
    archive is kept next to the extracted data so a failed extraction does not need a re-download.
    """
    target = Path(root) / "ImageNet-C"
    if not force and _is_complete(target):
        return target
    target.mkdir(parents=True, exist_ok=True)
    archive = target / WEATHER_ARCHIVE["file"]
    if force or not _archive_ok(archive):
        archive.unlink(missing_ok=True)
        download_file(WEATHER_ARCHIVE["url"], archive)
    verify_md5(archive, WEATHER_ARCHIVE["md5"])
    safe_extract(archive, target)
    _flatten(target)
    missing = [name for name in IMAGENET_C_WEATHER if not (target / name).is_dir()]
    if missing:
        raise RuntimeError(f"extracted archive is missing weather corruptions: {missing}")
    return target


def _archive_ok(archive: Path) -> bool:
    if not archive.is_file():
        return False
    try:
        verify_md5(archive, WEATHER_ARCHIVE["md5"])
    except ValueError:
        return False
    return True


def _is_complete(target: Path) -> bool:
    return all((target / name / str(severity)).is_dir() for name in IMAGENET_C_WEATHER for severity in range(1, 6))


def _flatten(target: Path) -> None:
    """Move ``<target>/<wrapper>/<corruption>`` up to ``<target>/<corruption>`` when the tar has a wrapper dir."""
    for name in IMAGENET_C_WEATHER:
        destination = target / name
        if destination.exists():
            continue
        nested = next((path for path in sorted(target.glob(f"*/{name}")) if path.is_dir()), None)
        if nested is not None:
            shutil.move(str(nested), str(destination))
    for wrapper in sorted(path for path in target.iterdir() if path.is_dir() and path.name not in IMAGENET_C_WEATHER):
        try:
            wrapper.rmdir()
        except OSError:
            pass


__all__ = [
    "WEATHER_ARCHIVE",
    "download_file",
    "download_imagenet_c_weather",
    "md5sum",
    "safe_extract",
    "verify_md5",
]
