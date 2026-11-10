"""Print the LeViT-256 experiment commands, one per line (comments start with '#').

    python scripts/levit_plan.py | bash                      # run everything in order
    python scripts/levit_plan.py --only e3 | bash            # one experiment
    CUDA_VISIBLE_DEVICES=1 python scripts/levit_plan.py --only e4,e5 | bash   # second GPU

Experiments (names match the report): e1 source, e2 BN-statistics only, e3 full TENT,
e4 batch-size sweep, e5 cost variants, e6 layer-wise change (comes from e3's layer_change.csv, no
extra run), e7 continual adaptation.
"""

from __future__ import annotations

import argparse
import shlex

LASTK_A = "stages.2,head,head_dist"  # last stage + classifier heads (~48% of norm parameters)
LASTK_B = "stages.1,stages.2,head,head_dist"  # last two stages + heads (~82%)
CORRUPTIONS = "snow,frost,fog,brightness"


def command(base: list[str], name: str, overrides: list[str]) -> str:
    parts = [*base, "--name", name]
    for item in overrides:
        parts += ["--set", item]
    return " ".join(shlex.quote(part) for part in parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="cfgs/levit_weather.yaml")
    parser.add_argument("--runner", default="uv run --no-sync python", help="how to launch python")
    parser.add_argument("--only", default="", help="comma list of e1,e2,e3,e4,e5,e7 (default: all)")
    parser.add_argument("--batch-sizes", default="4,16,64,128")
    parser.add_argument("--subset", type=int, default=10000, help="images per split for e4 and e7")
    parser.add_argument("--loops", type=int, default=10, help="passes for e7")
    parser.add_argument("--entropy-fraction", type=float, default=0.4)
    parser.add_argument("--lastk-a", default=LASTK_A)
    parser.add_argument("--lastk-b", default=LASTK_B)
    parser.add_argument("--prefix", default="levit", help="run-name prefix")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--set", dest="extra", action="append", default=[], help="override added to every run")
    args = parser.parse_args()
    wanted = {item.strip() for item in args.only.split(",") if item.strip()} or {"e1", "e2", "e3", "e4", "e5", "e7"}
    base = [*shlex.split(args.runner), "-m", "tnt_pytorch.experiments", "run", "--config", args.config]
    if args.overwrite:
        base.append("--overwrite")
    common = list(args.extra)
    p = args.prefix
    out: list[str] = []

    def add(tag: str, title: str, name: str, overrides: list[str]) -> None:
        if tag in wanted:
            out.append(f"# {tag}: {title}")
            out.append(command(base, name, common + overrides))

    tent = ["adapt.method=tent"]
    sev5 = ["data.severities=[5]"]
    add("e1", "source model, no adaptation (all severities)", f"{p}_e1_source", ["adapt.method=source"])
    add("e2", "BatchNorm statistics only, no gradients", f"{p}_e2_norm", ["adapt.method=norm"])
    add("e3", "full TENT (all severities); also gives e6 layer_change.csv", f"{p}_e3_tent", tent)
    for batch in (int(item) for item in args.batch_sizes.split(",")):
        sweep = [*sev5, f"data.batch_size={batch}", f"data.num_examples={args.subset}"]
        add("e4", f"batch size {batch}: BN statistics only", f"{p}_e4_norm_bs{batch}", ["adapt.method=norm", *sweep])
        add(
            "e4",
            f"batch size {batch}: TENT, lr scaled by batch/64",
            f"{p}_e4_tent_bs{batch}",
            [*tent, *sweep, "experiment.lr_scale_batch=true"],
        )
    add(
        "e5",
        f"entropy filter (entropy < {args.entropy_fraction} * ln 1000)",
        f"{p}_e5_filter",
        [*tent, *sev5, f"experiment.entropy_fraction={args.entropy_fraction}"],
    )
    add(
        "e5",
        f"last-k A: only {args.lastk_a}",
        f"{p}_e5_lastk_a",
        [*tent, *sev5, f"experiment.trainable_prefixes=[{args.lastk_a}]"],
    )
    add(
        "e5",
        f"last-k B: only {args.lastk_b}",
        f"{p}_e5_lastk_b",
        [*tent, *sev5, f"experiment.trainable_prefixes=[{args.lastk_b}]"],
    )
    stream = [*sev5, f"data.corruptions=[{CORRUPTIONS}]", f"data.num_examples={args.subset}"]
    add("e7", "reference on the same subset: source", f"{p}_e7_ref_source", ["adapt.method=source", *stream])
    add("e7", "reference on the same subset: episodic TENT", f"{p}_e7_ref_tent", [*tent, *stream])
    add(
        "e7",
        f"continual TENT, {args.loops} passes, no resets",
        f"{p}_e7_continual",
        [*tent, *stream, "experiment.continual=true", f"experiment.loops={args.loops}"],
    )
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
