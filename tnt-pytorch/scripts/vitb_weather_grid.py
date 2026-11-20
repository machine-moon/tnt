"""Run the COMP 4102 full-stream ViT-B/16 weather experiment."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
import shutil
import subprocess
import time
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import timm
import torch
from safetensors.torch import load_file

from tnt_pytorch.config import Config, DataConfig
from tnt_pytorch.device import configure_determinism, device_info, move_model, resolve_device, seed_everything
from tnt_pytorch.evaluate import EvalMetrics, evaluate, reset, setup_adaptation, split_dataset, split_loader
from tnt_pytorch.experiments import load_experiment
from tnt_pytorch.models import ModelSpec, build_model
from tnt_pytorch.tent import Tent

PROJECT = Path(__file__).resolve().parents[1]
MODEL_NAME = "vit_base_patch16_224.orig_in21k_ft_in1k"
CORRUPTIONS = ("fog", "brightness", "snow", "frost")
SEVERITIES = (1, 2, 3, 4, 5)
SEEDS = (46, 67, 1101)
METHODS = ("without-tnt", "with-tnt")
TRACE_FIELDS = ("step", "acc", "entropy", "loss", "time")
BATCH_SIZE = 64
IMAGES_PER_SPLIT = 50_000


def run_directory(output: Path, method: str, seed: int, corruption: str, severity: int) -> Path:
    return output / method / f"seed-{seed}" / corruption / f"severity-{severity}"


def git_value(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(PROJECT), *args], text=True).strip()


def write_json(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def reserve_output(output: Path, protocol: dict, checkpoint_bytes: int) -> None:
    path = output / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"experiment settings differ from {path}; use a fresh output directory")
    else:
        write_json(path, protocol)
    pending = sum(
        not run_directory(output, "with-tnt", seed, corruption, severity).exists()
        for seed, severity, corruption in product(protocol["seeds"], protocol["severities"], protocol["corruptions"])
    )
    if shutil.disk_usage(output).free < pending * checkpoint_bytes:
        raise OSError(f"insufficient space for {pending} adapted ViT-B checkpoints in {output}")


def run_split(
    destination: Path,
    config: Config,
    spec: ModelSpec,
    runner: Tent,
    device: torch.device,
    corruption: str,
    severity: int,
    adapting: bool,
) -> None:
    started = time.perf_counter()
    dataset = split_dataset(config, spec, corruption, severity)
    expected = config.data.num_examples or IMAGES_PER_SPLIT
    if len(dataset) != expected or len(dataset.dataset) != IMAGES_PER_SPLIT:
        raise ValueError(f"{corruption}/{severity} must have {IMAGES_PER_SPLIT:,} images before sampling")
    loader = split_loader(dataset, config, device)
    model = runner.model if not adapting else runner
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        staging = Path(temporary)
        with (staging / "trace.csv").open("w", newline="", encoding="utf-8", buffering=1) as handle:
            writer = csv.writer(handle)
            writer.writerow(TRACE_FIELDS)

            def record(step: int, batch: EvalMetrics, finished: float) -> None:
                if not math.isfinite(batch.entropy) or not math.isfinite(batch.loss):
                    raise FloatingPointError(f"{destination}: non-finite metrics at step {step}")
                writer.writerow((step, 100 * batch.accuracy, batch.entropy, batch.loss, finished))

            metrics = evaluate(
                model,
                loader,
                device,
                logits_fn=spec.logits_fn,
                adapting=adapting,
                amp=config.runtime.amp,
                on_batch_metrics=record,
            )
        if metrics.examples != expected:
            raise RuntimeError(f"{destination}: evaluated {metrics.examples:,} of {expected:,} images")
        if adapting:
            torch.save(
                {name: value.cpu() for name, value in runner.model.state_dict().items()},
                staging / "best.pt",
            )
        write_json(staging / "metrics.json", {**metrics.to_dict(), "manifest": dataset.manifest})
        staging.rename(destination)
    print(
        f"Completed {destination.relative_to(config.runtime.output_dir)} | {metrics.examples:,} images | "
        f"{metrics.accuracy:.2%} accuracy | {time.perf_counter() - started:.1f} s",
        flush=True,
    )


def run(args: argparse.Namespace) -> None:
    device = resolve_device(args.device)
    if device.type not in {"mps", "cuda"}:
        raise ValueError("a GPU is required for the ViT-B grid")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_grid(args, output, device)


def run_grid(args: argparse.Namespace, output: Path, device: torch.device) -> None:
    # Use the previous ViT-B settings as the starting point, including SGD, momentum, and BF16.
    config, _ = load_experiment(PROJECT / "cfgs/vitb_weather.yaml")
    if config.model.source != "timm" or config.model.name != MODEL_NAME or not config.model.pretrained:
        raise ValueError(f"the grid requires the pretrained {MODEL_NAME} classifier")
    config.adapt.method = "tent"
    config.data = DataConfig(
        root=args.data.resolve(),
        corruptions=("fog",) if args.smoke else CORRUPTIONS,
        severities=(1,) if args.smoke else SEVERITIES,
        num_examples=130 if args.smoke else None,
        order="shuffle",
        batch_size=BATCH_SIZE,
        num_workers=args.workers,
    )
    config.runtime.device = str(device)
    config.runtime.output_dir = output
    seeds = SEEDS[:1] if args.smoke else SEEDS
    config.runtime.seed = seeds[0]
    config.validate()
    with args.weights.open("rb") as handle:
        weights_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    protocol = {
        "branch": git_value("branch", "--show-current"),
        "revision": git_value("rev-parse", "HEAD"),
        "model": config.model.name,
        "weights_sha256": weights_sha256,
        "device": device_info(device),
        "timm": timm.__version__,
        "batch_size": BATCH_SIZE,
        "images_per_run": config.data.num_examples or IMAGES_PER_SPLIT,
        "smoke": args.smoke,
        "seeds": list(seeds),
        "corruptions": list(config.data.corruptions),
        "severities": list(config.data.severities),
        "methods": list(METHODS),
        "config": config.to_dict(),
    }
    reserve_output(output, protocol, args.weights.stat().st_size)
    configure_determinism(config.runtime.deterministic)
    seed_everything(seeds[0], device)
    model, spec = build_model(replace(config.model, pretrained=False))
    model.load_state_dict(load_file(args.weights))
    model = move_model(model, device)
    if any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) for module in model.modules()):
        raise ValueError("the two methods can share the reset model only for ViT-B with LayerNorm")
    runner, adaptation = setup_adaptation(model, config, spec)
    if not isinstance(runner, Tent):
        raise TypeError("expected online TENT adaptation")
    write_json(output / "adapted_parameters.json", adaptation)
    for seed, severity, corruption in product(seeds, config.data.severities, config.data.corruptions):
        config.runtime.seed = seed
        for method in METHODS:
            target = run_directory(output, method, seed, corruption, severity)
            if target.exists():
                if (
                    not (target / "trace.csv").is_file()
                    or not (target / "metrics.json").is_file()
                    or (target / "best.pt").is_file() != (method == "with-tnt")
                ):
                    raise ValueError(f"incomplete run at {target}; move it aside to rerun")
                continue
            print(f"Starting {target.relative_to(output)}", flush=True)
            seed_everything(seed, device)
            reset(runner)
            run_split(target, config, spec, runner, device, corruption, severity, method == "with-tnt")
    print(f"Completed grid in {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data/imagenet-c-mirror")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/ishar-experiments")
    parser.add_argument("--weights", type=Path, required=True, help="Pretrained timm ViT-B/16 safetensors file")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Run both methods on 130 fog severity-1 images")
    args = parser.parse_args()
    if args.smoke and args.output.resolve() == parser.get_default("output"):
        parser.error("--smoke requires a separate --output")
    run(args)


if __name__ == "__main__":
    main()
