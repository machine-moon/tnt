"""E9 follow-up: which layers produce TENT's gradient on the first batches of a corruption?

    uv run --no-sync python analysis/layer_gradients.py --config cfgs/levit_weather.yaml     (from tnt-pytorch)
    uv run --no-sync python analysis/layer_gradients.py --config cfgs/resnet50_weather.yaml

Runs TENT exactly as E2/E9 do (same seeded batches, same optimizer), but records the gradient norm of every
adapted parameter before each update. The total of the first batch should match E9's `grad_norm_first`.
Prints the largest layers and a per-block summary; writes every number to outputs/layer_gradients_<model>.csv.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from tnt_pytorch.device import configure_determinism, move_model, resolve_device, seed_everything
from tnt_pytorch.evaluate import split_dataset, split_loader
from tnt_pytorch.experiments import _optimizer_of, build_runner, load_experiment, scaled_lr
from tnt_pytorch.models import build_model
from tnt_pytorch.tent import extract_logits, softmax_entropy


def adapt_and_record(model, optimizer, images, logits_fn, names):
    """One TENT update (as `forward_and_adapt`); returns (loss, {parameter name: gradient norm})."""
    with torch.enable_grad():
        loss = softmax_entropy(extract_logits(model(images), logits_fn), dim=1).mean()
        loss.backward()
    norms = {n: p.grad.norm().item() for n, p in names.items() if p.grad is not None}
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return loss.item(), norms


def block_of(name: str, depth: int = 2) -> str:
    """Group a parameter name by its first `depth` path parts, e.g. 'blocks.3.m.bn.weight' -> 'blocks.3'."""
    return ".".join(name.split(".")[:depth])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="cfgs/levit_weather.yaml")
    parser.add_argument("--corruptions", default="fog,snow", help="fog is the LeViT failure; snow is the control")
    parser.add_argument("--batches", type=int, default=5, help="how many first batches to log")
    parser.add_argument("--top", type=int, default=12, help="layers to print for the first batch")
    parser.add_argument("--set", dest="extra", action="append", default=[], help="override, e.g. data.batch_size=16")
    args = parser.parse_args()

    config, exp = load_experiment(args.config, [*args.extra, "adapt.method=tent"])
    device = resolve_device(config.runtime.device)
    rows = []
    for corruption in args.corruptions.split(","):
        configure_determinism(config.runtime.deterministic)
        seed_everything(config.runtime.seed, device)
        model, spec = build_model(config.model)  # fresh pretrained model per corruption (TENT resets per corruption)
        model = move_model(model, device)
        runner, _ = build_runner(model, spec, config, exp, scaled_lr(config, exp))
        optimizer = _optimizer_of(runner)
        trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
        names = {n: p for n, p in model.named_parameters() if id(p) in trained}
        loader = split_loader(split_dataset(config, spec, corruption, 5), config, device)
        print(f"\n=== {spec.name}, {corruption}, batch {config.data.batch_size}, {len(names)} adapted parameters ===")
        for step, (images, _) in enumerate(loader):
            if step == args.batches:
                break
            loss, norms = adapt_and_record(runner.model, optimizer, images.to(device), spec.logits_fn, names)
            total = sum(v * v for v in norms.values()) ** 0.5
            print(f"batch {step}: entropy {loss:.3f}   total gradient norm {total:,.1f}")
            rows += [(corruption, step, n, v) for n, v in norms.items()]
            if step == 0:
                ranked = sorted(norms.items(), key=lambda kv: -kv[1])
                print(f"  largest {args.top} parameters of the first batch (share = fraction of the squared total):")
                for n, v in ranked[: args.top]:
                    print(f"    {n:<46} {v:>12,.2f}   share {v * v / total**2:6.1%}")
                blocks: dict[str, float] = {}
                for n, v in norms.items():
                    blocks[block_of(n)] = blocks.get(block_of(n), 0.0) + v * v
                print("  per block (share of the squared total), largest first:")
                for b, sq in sorted(blocks.items(), key=lambda kv: -kv[1])[:8]:
                    print(f"    {b:<30} {sq / total**2:6.1%}")
    out = Path(config.runtime.output_dir) / f"layer_gradients_{spec.name.replace(':', '-')}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["corruption", "batch", "parameter", "grad_norm"])
        writer.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
