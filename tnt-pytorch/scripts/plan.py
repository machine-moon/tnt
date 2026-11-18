"""Print the experiment commands for one model, one per line (comments start with '#').

    python scripts/plan.py --model levit | bash                       # every core experiment, in order
    python scripts/plan.py --model levit --only E3 | bash             # one experiment
    CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model levit --only E8,E9 | bash

TENT is studied as published (no modifications). Every run uses the ImageNet-C weather subset (snow,
frost, fog, brightness), severity 5 unless stated, and seed 0 unless stated. Experiment IDs follow the
project plan, section 8 (number 5 is unused: it held the dropped modification experiments):

  E1   pipeline check: no adaptation / Norm / TENT at batch 64 on a 2,048-image slice
  E2   main comparison at batch 64: no adaptation / Norm / TENT
  E3   batch-size sweep: Norm / TENT at batch 1, 2, 4, 16, 64 (no adaptation does not depend on batch
       size: E2's run is reused)
  E4   cost profile (`profile` command) of each method at batch 1 and 64
  E6   failure cases: no new runs (analysis/qualitative.py and analysis/summarize.py read the saved
       predictions)
  E7   per-layer BatchNorm statistics (`bnstats` command), BatchNorm models only
  E8   learning-rate sensitivity: TENT at batch 64 with lr 1e-5, 2.5e-5, 1e-4, 2.5e-4, 1e-3
  E9   gradient size: TENT at batch 64 logging the gradient norm and parameter change of every update
  E10  head-fix ablation (models with BatchNorm after pooling, e.g. LeViT): Norm and TENT with the head fix
       ON at batch 2, 4, 16, 64, to compare with E3 (TENT as published, head fix off)
  E11  confidence-shortcut test (models with a final norm before the classifier): TENT with that norm
       frozen, at batch 1, 4, 16 (plain TENT at the same batch sizes is E3)
  E12  OPTIONAL severity sweep: no adaptation / Norm / TENT at severities 1-4, batch 64 (5 is E2). Needs
       those severities on disk
  E13  OPTIONAL seed repeats: E2 with seeds 1 and 2
  A    OPTIONAL which layers matter: stage swap (Norm at batch 1, one stage at a time on training
       statistics, BatchNorm models) and adapting one part at a time (TENT at batch 1, 4, 16)

TENT updates normalization affine parameters. Models without BatchNorm use the entropy update alone.
LeViT at batch 1 uses the head fix. E10 and E11 are targeted ablations.
Models without BatchNorm skip Norm, E7 and the stage swap because Norm is equivalent to no adaptation.
"""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPlan:
    config: str
    has_batchnorm: bool
    first_stage: tuple[str, ...]  # option A: earliest normalization layers
    last_stage: tuple[str, ...]  # option A: final stage (heads with the head fix excluded)
    final_norm: str | None = None  # E11 / confidence shortcut: the norm layer right before the classifier
    swap_stages: tuple[str, ...] = ()  # option A stage swap (BatchNorm models)
    pooled_bn: bool = False  # has BatchNorm after pooling: needs the head fix at batch 1; E10 applies
    light_profile: bool = False  # E4 at batch >= 32 preloads fewer batches (ResNet-50's TENT profile runs out of 8 GB)


MODELS = {
    "levit": ModelPlan(
        "cfgs/levit_weather.yaml",
        has_batchnorm=True,
        first_stage=("stem", "stages.0"),
        last_stage=("stages.2",),
        swap_stages=("stem", "stages.0", "stages.1", "stages.2"),
        pooled_bn=True,
    ),
    "resnet50": ModelPlan(
        "cfgs/resnet50_weather.yaml",
        has_batchnorm=True,
        first_stage=("bn1", "layer1"),
        last_stage=("layer4",),
        swap_stages=("bn1", "layer1", "layer2", "layer3", "layer4"),
        light_profile=True,
    ),
    "mobilenetv2": ModelPlan(
        "cfgs/mobilenetv2_weather.yaml",
        has_batchnorm=True,
        first_stage=("bn1", "blocks.0", "blocks.1"),
        last_stage=("blocks.5", "blocks.6", "bn2"),  # the 7x7-resolution part
        final_norm="bn2",
        swap_stages=("bn1", "blocks.0", "blocks.1", "blocks.2", "blocks.3", "blocks.4", "blocks.5", "blocks.6", "bn2"),
    ),
    "edgenext": ModelPlan(
        "cfgs/edgenext_weather.yaml",
        has_batchnorm=False,
        first_stage=("stem", "stages.0"),
        last_stage=("stages.3",),
        final_norm="head.norm",
    ),
    "convnext": ModelPlan(
        "cfgs/convnext_weather.yaml",
        has_batchnorm=False,
        first_stage=("stem", "stages.0"),
        last_stage=("stages.3",),
        final_norm="head.norm",
    ),
    "vitb": ModelPlan(
        "cfgs/vitb_weather.yaml",
        has_batchnorm=False,
        first_stage=("blocks.0", "blocks.1", "blocks.2"),
        last_stage=("blocks.9", "blocks.10", "blocks.11"),
        final_norm="norm",
        light_profile=True,
    ),
}
ALL = ("E1", "E2", "E3", "E4", "E6", "E7", "E8", "E9", "E10", "E11", "E12", "E13", "A")
CORE = ("E1", "E2", "E3", "E4", "E6", "E7", "E8", "E9", "E10", "E11")


def command(base: list[str], name: str, overrides: list[str]) -> str:
    parts = [*base, "--name", name]
    for item in overrides:
        parts += ["--set", item]
    return " ".join(shlex.quote(part) for part in parts)


def ints(text: str) -> list[int]:
    return [int(item) for item in text.split(",") if item.strip()]


def floats(text: str) -> list[float]:
    return [float(item) for item in text.split(",") if item.strip()]


def tag(value: float) -> str:
    """Run-name form of a number: 2.5e-05 -> 2p5e-05, 0.001 -> 0p001."""
    return f"{value:g}".replace(".", "p")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--config", help="override the model's config file")
    parser.add_argument("--runner", default="uv run --no-sync python", help="how to launch python")
    parser.add_argument("--only", default="", help=f"comma list of {','.join(ALL)} (default: {','.join(CORE)})")
    parser.add_argument("--batch-sizes", default="1,2,4,16,64", help="E3 sweep")
    parser.add_argument("--profile-batches", default="1,64", help="E4")
    parser.add_argument("--lrs", default="0.00001,0.000025,0.0001,0.00025,0.001", help="E8 learning rates")
    parser.add_argument("--head-fix-batches", default="2,4,16,64", help="E10")
    parser.add_argument("--small-batches", default="1,4,16", help="E11 and option A")
    parser.add_argument("--severities", default="1,2,3,4", help="E12 (severity 5 is E2)")
    parser.add_argument("--seeds", default="1,2", help="E13 (seed 0 is E2)")
    parser.add_argument("--check-subset", type=int, default=2048, help="images per split for E1 and E7")
    parser.add_argument("--prefix", help="run-name prefix (default: the model key)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--set", dest="extra", action="append", default=[], help="override added to every run")
    args = parser.parse_args()
    plan = MODELS[args.model]
    wanted = {item.strip().upper() for item in args.only.split(",") if item.strip()} or set(CORE)
    unknown = wanted - set(ALL)
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")
    config = args.config or plan.config
    prefix = args.prefix or args.model
    runner = shlex.split(args.runner)
    bases = {
        command_name: [*runner, "-m", "tnt_pytorch.experiments", command_name, "--config", config]
        for command_name in ("run", "profile", "bnstats")
    }
    if args.overwrite:
        for base in bases.values():
            base.append("--overwrite")
    common = list(args.extra)
    out: list[str] = []

    def add(key: str, title: str, name: str, overrides: list[str], *, kind: str = "run") -> None:
        if key in wanted:
            out.append(f"# {key}: {title}")
            out.append(command(bases[kind], f"{prefix}_{name}", common + overrides))

    def note(key: str, text: str) -> None:
        if key in wanted:
            out.append(f"# {key}: {text}")

    source = ["adapt.method=source"]
    norm = ["adapt.method=norm"]
    tent = ["adapt.method=tent"]
    methods: list[tuple[str, list[str]]] = [("tent", tent)]
    if plan.has_batchnorm:
        methods.insert(0, ("norm", norm))
    with_source = [("source", source), *methods]
    head_fix = ["experiment.freeze_pooled_bn=true"]

    def batch_overrides(batch: int) -> list[str]:
        """Batch size, plus the head fix where TENT/Norm cannot run without it (BatchNorm after pooling, batch 1)."""
        return [f"data.batch_size={batch}", *(head_fix if plan.pooled_bn and batch == 1 else [])]

    def fix_note(batch: int) -> str:
        return " (head fix on: TENT cannot run at batch 1 without it)" if plan.pooled_bn and batch == 1 else ""

    def profile_overrides(batch: int) -> list[str]:
        """The profiler keeps its batches on the GPU (38 MB each at batch 64); fewer fit in 8 GB for big models."""
        return (
            ["experiment.profile_batches=10", "experiment.warmup_batches=5"]
            if plan.light_profile and batch >= 32
            else []
        )

    check = [f"data.num_examples={args.check_subset}"]
    for method, overrides in with_source:
        add("E1", f"{method}, batch 64, check slice", f"e1_{method}", [*overrides, *check])

    for method, overrides in with_source:
        extra = " (also the batch-independent baseline for E3)" if method == "source" else ""
        add("E2", f"{method}, batch 64{extra}", f"e2_{method}", overrides)

    for batch in ints(args.batch_sizes):
        for method, overrides in methods:
            add(
                "E3",
                f"{method}, batch {batch}{fix_note(batch)}",
                f"e3_{method}_bs{batch}",
                [*overrides, *batch_overrides(batch)],
            )

    for batch in ints(args.profile_batches):
        for method, overrides in with_source:
            fixed = method != "source"  # no adaptation never uses the head fix
            add(
                "E4",
                f"cost profile: {method}, batch {batch}{fix_note(batch) if fixed else ''}",
                f"e4_{method}_bs{batch}",
                [
                    *overrides,
                    *(batch_overrides(batch) if fixed else [f"data.batch_size={batch}"]),
                    *profile_overrides(batch),
                ],
                kind="profile",
            )

    note("E6", "no new runs: analysis/qualitative.py and analysis/summarize.py read E2/E3's saved predictions")

    if plan.has_batchnorm:
        add(
            "E7",
            "per-layer BatchNorm statistics (shift and noise at batch 1, 4, 16, 64)",
            "e7_bnstats",
            check,
            kind="bnstats",
        )
    else:
        note("E7", f"skipped: {args.model} has no BatchNorm")

    for lr in floats(args.lrs):
        add("E8", f"TENT, batch 64, lr {lr:g}", f"e8_tent_lr{tag(lr)}", [*tent, f"adapt.lr={lr:.10f}".rstrip("0")])

    add(
        "E9",
        "TENT, batch 64, logging the gradient norm and parameter change of every update",
        "e9_tent_grad_bs64",
        [*tent, "experiment.log_gradients=true"],
    )

    if plan.pooled_bn:
        note("E10", "compare with E3 (head fix off). At batch 1 the fix is always on, since TENT can't run without it")
        for batch in ints(args.head_fix_batches):
            for method, overrides in methods:
                add(
                    "E10",
                    f"{method} with the head fix ON, batch {batch}",
                    f"e10_{method}_headfix_bs{batch}",
                    [*overrides, *head_fix, f"data.batch_size={batch}"],
                )
    else:
        note("E10", f"skipped: {args.model} has no BatchNorm after pooling")

    small = ints(args.small_batches)
    if plan.final_norm and not plan.has_batchnorm:
        for batch in small:
            add(
                "E11",
                f"TENT with the final norm ({plan.final_norm}) frozen, batch {batch} (plain TENT: E3)",
                f"e11_tent_nofinal_bs{batch}",
                [
                    *tent,
                    f"experiment.frozen_prefixes=[{plan.final_norm}]",
                    f"experiment.track_norm={plan.final_norm}",
                    *batch_overrides(batch),
                ],
            )
    else:
        note("E11", f"skipped: run on the LayerNorm models with a final norm before the classifier, not {args.model}")

    if "E12" in wanted:
        out.append("# E12: OPTIONAL; needs these severities under data/ImageNet-C/<corruption>/<severity>")
    for severity in ints(args.severities):
        for method, overrides in with_source:
            add(
                "E12",
                f"{method}, batch 64, severity {severity}",
                f"e12_{method}_s{severity}",
                [*overrides, f"data.severities=[{severity}]"],
            )

    if "E13" in wanted:
        out.append("# E13: OPTIONAL; seed 0 is E2. A new seed changes the image order, so compare means")
    for seed in ints(args.seeds):
        for method, overrides in with_source:
            add(
                "E13",
                f"{method}, batch 64, seed {seed}",
                f"e13_{method}_seed{seed}",
                [*overrides, f"runtime.seed={seed}"],
            )

    if "A" in wanted:
        out.append("# A: OPTIONAL (which layers matter)")
    if plan.has_batchnorm:
        for stage in plan.swap_stages:
            add(
                "A",
                f"stage swap: Norm at batch 1 with {stage} on training statistics",
                f"a_swap_{stage.replace('.', '')}_bs1",
                [*norm, *batch_overrides(1), f"experiment.bn_source_prefixes=[{stage}]"],
            )
    selections: list[tuple[str, list[str]]] = [
        ("last", [f"experiment.trainable_prefixes=[{','.join(plan.last_stage)}]"]),
        ("notlast", [f"experiment.frozen_prefixes=[{','.join(plan.last_stage)}]"]),
        ("first", [f"experiment.trainable_prefixes=[{','.join(plan.first_stage)}]"]),
    ]
    for label, overrides in selections:
        for batch in small:
            add(
                "A",
                f"adapt only some layers: {label}, batch {batch}",
                f"a_layers_{label}_bs{batch}",
                [*tent, *overrides, *batch_overrides(batch)],
            )
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
