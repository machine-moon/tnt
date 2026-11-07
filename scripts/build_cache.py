#!/usr/bin/env python3
"""Pack the fixed ImageNet-C weather subset into mmap-friendly npy arrays."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from tnt_pytorch.config import IMAGENET_C_WEATHER
from tnt_pytorch.data import ImageNetC


def _load(dataset: ImageNetC, index: int) -> np.ndarray:
    image, _ = dataset[index]
    return image.mul(255).round().byte().permute(1, 2, 0).numpy()


def build_corruption(source: Path, output: Path, corruption: str, examples: int, workers: int) -> dict[str, Any]:
    """Write one (5 x examples, H, W, 3) uint8 array plus shared labels."""
    first = ImageNetC(source, corruption=corruption, severity=1, num_examples=examples)
    height, width = first[0][0].shape[-2:]
    labels = first.labels.astype(np.int64)
    total = len(labels) * 5
    destination = output / f"{corruption}.npy"
    array = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8, shape=(total, height, width, 3))
    for severity in range(1, 6):
        dataset = ImageNetC(source, corruption=corruption, severity=severity, num_examples=examples)
        if not np.array_equal(dataset.labels, labels):
            raise RuntimeError(f"label order differs across severities for {corruption}")
        start = (severity - 1) * examples
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, image in enumerate(pool.map(lambda i: _load(dataset, i), range(len(dataset)))):
                array[start + index] = image
        print(f"  {corruption} severity {severity}: {examples} images", flush=True)
    array.flush()
    return {
        "corruption": corruption,
        "examples_per_severity": examples,
        "shape": [total, height, width, 3],
        "bytes": destination.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/opencode/imagenet-c-weather-npy"))
    parser.add_argument("--examples", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    labels_written = False
    entries = []
    for corruption in IMAGENET_C_WEATHER:
        print(f"packing {corruption}", flush=True)
        entry = build_corruption(args.source, args.output, corruption, args.examples, args.workers)
        entries.append(entry)
        if not labels_written:
            labels_path = args.output / "labels.npy"
            first = ImageNetC(args.source, corruption=corruption, severity=1, num_examples=args.examples)
            np.save(labels_path, np.tile(first.labels.astype(np.int64), 5))
            labels_written = True
    metadata = {
        "source": str(args.source.resolve()),
        "examples_per_severity": args.examples,
        "corruptions": list(IMAGENET_C_WEATHER),
        "entries": entries,
    }
    (args.output / "cache.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({sum(int(item['bytes']) for item in entries) / 2**30:.1f} GiB)")


if __name__ == "__main__":
    main()
