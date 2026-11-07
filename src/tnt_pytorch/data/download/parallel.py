"""Parallel byte-range download with chunk resume."""

from __future__ import annotations

import math
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

import requests

from tnt_pytorch.data.download.checksums import verify_md5
from tnt_pytorch.data.download.http import download_file


def download_parallel(
    url: str,
    destination: str | Path,
    *,
    expected_md5: str | None = None,
    workers: int = 8,
) -> Path:
    """Download independent byte ranges concurrently and concatenate them."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and expected_md5 is not None:
        try:
            verify_md5(destination, expected_md5)
            return destination
        except ValueError:
            destination.unlink()
    if workers < 1:
        raise ValueError("workers must be positive")

    part = destination.with_suffix(destination.suffix + ".part")
    if part.is_file() and not any(part.parent.glob(part.name + ".chunk*")):
        return download_file(url, destination, expected_md5=expected_md5)

    response = requests.head(url, allow_redirects=True, timeout=60)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    if total < 1:
        return download_file(url, destination, expected_md5=expected_md5)

    workers = min(workers, total)
    chunk_size = math.ceil(total / workers)
    chunks = [part.with_name(f"{part.name}.chunk{index}") for index in range(workers)]
    tracker = _ProgressTracker(total, sum(c.stat().st_size for c in chunks if c.is_file()), destination.name)
    fetch = _RangeFetcher(url, chunks, chunk_size, total, tracker)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(fetch, index) for index in range(workers)]
        for future in as_completed(futures):
            future.result()

    _validate_chunks(chunks, chunk_size, total)
    _concatenate(part, chunks)
    if expected_md5 is not None:
        verify_md5(part, expected_md5)
    part.replace(destination)
    for chunk in chunks:
        chunk.unlink(missing_ok=True)
    return destination


class _ProgressTracker:
    def __init__(self, total: int, done: int, name: str) -> None:
        self.total = total
        self.done = done
        self.name = name
        self.lock = Lock()
        self.started = time.monotonic()
        self.step = max(total // 10, 1)
        self.next_report = (done // self.step + 1) * self.step
        self.session_start = done

    def report(self, written: int) -> None:
        with self.lock:
            self.done += written
            if self.done < self.next_report:
                return
            elapsed = max(time.monotonic() - self.started, 1e-6)
            print(
                f"{self.name}: {100 * self.done / self.total:.1f}% "
                f"({self.done / 1e6:.1f}/{self.total / 1e6:.1f} MB, "
                f"{(self.done - self.session_start) / elapsed / 1e6:.1f} MB/s)"
            )
            self.next_report += self.step


class _RangeFetcher:
    def __init__(
        self,
        url: str,
        chunks: list[Path],
        chunk_size: int,
        total: int,
        tracker: _ProgressTracker,
    ) -> None:
        self.url = url
        self.chunks = chunks
        self.chunk_size = chunk_size
        self.total = total
        self.tracker = tracker

    def __call__(self, index: int) -> None:
        start = index * self.chunk_size
        end = min(start + self.chunk_size - 1, self.total - 1)
        expected = end - start + 1
        chunk = self.chunks[index]
        have = _prepare_chunk(chunk, expected)
        if have == expected:
            return

        headers = {"Range": f"bytes={start + have}-{end}"}
        with requests.get(self.url, headers=headers, stream=True, timeout=120) as response:
            response.raise_for_status()
            if response.status_code != 206:
                raise RuntimeError("server does not support range requests")
            with chunk.open("ab") as handle:
                for data in response.iter_content(chunk_size=1 << 20):
                    if data:
                        handle.write(data)
                        self.tracker.report(len(data))


def _prepare_chunk(path: Path, expected: int) -> int:
    have = path.stat().st_size if path.is_file() else 0
    if have > expected:
        with path.open("r+b") as handle:
            handle.truncate(expected)
        have = expected
    return have


def _validate_chunks(chunks: list[Path], chunk_size: int, total: int) -> None:
    for index, chunk in enumerate(chunks):
        start = index * chunk_size
        expected = min(start + chunk_size, total) - start
        if not chunk.is_file() or chunk.stat().st_size != expected:
            raise RuntimeError(f"incomplete chunk {chunk}")


def _concatenate(destination: Path, chunks: list[Path]) -> None:
    with destination.open("wb") as output:
        for chunk in chunks:
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, output)


__all__ = ["download_parallel"]
