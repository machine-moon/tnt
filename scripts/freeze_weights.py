"""Freeze a pretrained model into a portable safetensors checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    from tnt_pytorch.models import ModelConfig, build_model, save_checkpoint

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("torchvision", "timm"), required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", default="DEFAULT")
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = ModelConfig(
        source=args.source,
        name=args.name,
        pretrained=True,
        weights=args.weights,
        num_classes=args.num_classes,
    )
    model, spec = build_model(config)
    model.eval()
    path = save_checkpoint(model, args.output)
    metadata = {
        "name": args.name,
        "source": args.source,
        "weights": args.weights,
        "num_classes": args.num_classes,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_size": spec.input_size,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "torch": torch.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"saved {path} sha256={metadata['sha256']}")


if __name__ == "__main__":
    main()
