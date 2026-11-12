"""Print the experiment commands for one model, one per line (comments start with '#').

    python scripts/plan.py --model levit | bash                       # every core experiment, in order
    python scripts/plan.py --model mobilenetv2 --only E3 | bash       # one experiment
    CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model edgenext --only E2,E3 | bash

Experiment IDs follow project_plan_TENT_only.md, section 8:

  E1   correctness check: no adaptation / Norm / TENT at batch 64 on a 2,048-image slice (TENT, and Norm
       on BatchNorm models, should beat no adaptation on snow, frost and fog). The other two checks are
       unit tests (blend alpha=0 reproduces TENT exactly) and a manual comparison with the official
       TENT code on a few batches.
  E2   main comparison at batch 64: no adaptation / Norm / TENT / Modified TENT
  E3   batch-size sweep: Norm / TENT / Modified TENT at batch 1, 2, 4, 16, 64 (no adaptation does not
       depend on batch size: E2's run is reused)
  E4   cost profile (`profile` command) of each method at batch 1 and 64
  E5A  blended statistics: TENT with alpha 0.5, 0.8, 0.95, 1 at batch 1, 4, 16 (BatchNorm models;
       alpha 0 is E3's TENT), each with a Norm + blend control (same statistics, no gradient step)
  E5B  update every k: TENT with k = 2, 5, 10 at batch 1, 4, 16 (k = 1 is E3's TENT)
  E5C  choose Modified TENT on the TUNING subset: alpha x k grid at batch 1 and 4. Then run
       `python scripts/choose_modified.py --model <model>` and pass its --modified-alpha / --modified-k
       here to add the Modified TENT runs to E2, E3 and E4.
  E6   failure cases: no new runs (analysis/qualitative.py and analysis/plots.py read E2/E3's saved
       predictions; EdgeNeXt's runs also log the confidence shortcut via experiment.track_norm)
  E7   per-layer BatchNorm statistics (`bnstats` command), BatchNorm models only
  B    OPTIONAL (plan 8A, Option B): stage swap (Norm at batch 1, one stage at a time on training
       statistics, BatchNorm models) and which layers to adapt (TENT at batch 1, 4, 16)

`--model vitb` is OPTIONAL (plan 8A, Option A): the second LayerNorm model, same experiments as EdgeNeXt.
Models without BatchNorm (EdgeNeXt, ViT-B) skip Norm, E5A and E7: for them Norm is no adaptation and
there are no statistics to blend.
"""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPlan:
    config: str
    has_batchnorm: bool
    first_stage: tuple[str, ...]  # Option B: earliest normalization layers
    last_stage: tuple[str, ...]  # Option B: final stage (heads with the head fix excluded)
    final_norm: str | None = None  # Option B / confidence shortcut: the norm layer right before the classifier
    swap_stages: tuple[str, ...] = ()  # Option B stage swap (BatchNorm models)
    optional: bool = False


MODELS = {
    "levit": ModelPlan(
        "cfgs/levit_weather.yaml",
        has_batchnorm=True,
        first_stage=("stem", "stages.0"),
        last_stage=("stages.2",),
        swap_stages=("stem", "stages.0", "stages.1", "stages.2"),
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
    "vitb": ModelPlan(
        "cfgs/vitb_weather.yaml",
        has_batchnorm=False,
        first_stage=("blocks.0", "blocks.1", "blocks.2"),
        last_stage=("blocks.9", "blocks.10", "blocks.11"),
        final_norm="norm",
        optional=True,
    ),
}
ALL = ("E1", "E2", "E3", "E4", "E5A", "E5B", "E5C", "E6", "E7", "B")
CORE = ALL[:-1]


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
    return f"{value:g}".replace(".", "p")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--config", help="override the model's config file")
    parser.add_argument("--runner", default="uv run --no-sync python", help="how to launch python")
    parser.add_argument("--only", default="", help=f"comma list of {','.join(ALL)} (default: {','.join(CORE)})")
    parser.add_argument("--batch-sizes", default="1,2,4,16,64", help="E3 sweep")
    parser.add_argument("--small-batches", default="1,4,16", help="E5A, E5B and Option B")
    parser.add_argument("--tune-batches", default="1,4", help="E5C")
    parser.add_argument("--profile-batches", default="1,64", help="E4")
    parser.add_argument("--alphas", default="0.5,0.8,0.95,1", help="E5A blend weights (0 = plain TENT)")
    parser.add_argument("--ks", default="2,5,10", help="E5B update intervals (1 = plain TENT)")
    parser.add_argument("--modified-alpha", type=float, help="Modified TENT alpha, from scripts/choose_modified.py")
    parser.add_argument("--modified-k", type=int, help="Modified TENT k, from scripts/choose_modified.py")
    parser.add_argument(
        "--modified-only", action="store_true", help="print only the Modified TENT runs (after E5C, for E2-E4)"
    )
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
    if plan.optional:
        out.append(f"# {args.model} is OPTIONAL (plan section 8A, Option A)")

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
    has_modified = args.modified_alpha is not None or args.modified_k is not None
    alpha = args.modified_alpha if args.modified_alpha is not None else 0.0
    k = args.modified_k if args.modified_k is not None else 1
    if alpha and not plan.has_batchnorm:
        parser.error(f"{args.model} has no BatchNorm: Modified TENT is update-every-k only (no --modified-alpha)")
    modified = [*tent, f"experiment.adapt_every={k}"]
    if alpha:
        modified += ["experiment.bn_stats=blend", f"experiment.bn_blend_alpha={alpha}"]
    methods: list[tuple[str, list[str]]] = [("tent", tent)]
    if plan.has_batchnorm:
        methods.insert(0, ("norm", norm))
    if has_modified:
        methods.append(("modified", modified))
    if args.modified_only:
        if not has_modified:
            parser.error("--modified-only needs --modified-alpha and/or --modified-k")
        methods = [("modified", modified)]
    no_modified = "Modified TENT runs are added once E5C is done (pass --modified-alpha / --modified-k)"

    check = [f"data.num_examples={args.check_subset}"]
    add("E1", "no adaptation, batch 64, check slice", "e1_source", [*source, *check])
    for method, overrides in methods[: 2 if plan.has_batchnorm else 1]:
        add("E1", f"{method}, batch 64, check slice (should beat no adaptation)", f"e1_{method}", [*overrides, *check])

    if not args.modified_only:
        add("E2", "no adaptation, batch 64 (also the batch-independent baseline for E3)", "e2_source", source)
    for method, overrides in methods:
        add("E2", f"{method}, batch 64", f"e2_{method}", overrides)
    if not has_modified:
        note("E2", no_modified)

    for batch in ints(args.batch_sizes):
        for method, overrides in methods:
            add("E3", f"{method}, batch {batch}", f"e3_{method}_bs{batch}", [*overrides, f"data.batch_size={batch}"])
    if not has_modified:
        note("E3", no_modified)

    for batch in ints(args.profile_batches):
        for method, overrides in ([] if args.modified_only else [("source", source)]) + methods:
            add(
                "E4",
                f"cost profile: {method}, batch {batch}",
                f"e4_{method}_bs{batch}",
                [*overrides, f"data.batch_size={batch}"],
                kind="profile",
            )

    small = ints(args.small_batches)
    if plan.has_batchnorm:
        for value in floats(args.alphas):
            for batch in small:
                blend = ["experiment.bn_stats=blend", f"experiment.bn_blend_alpha={value}", f"data.batch_size={batch}"]
                add(
                    "E5A",
                    f"TENT + blended statistics, alpha {value:g}, batch {batch}",
                    f"e5a_a{tag(value)}_bs{batch}",
                    [*tent, *blend],
                )
                # Control: the same blend with no gradient step. Without it, the gain from blending alone
                # would be credited to TENT's update.
                add(
                    "E5A",
                    f"control: Norm + blended statistics (no update), alpha {value:g}, batch {batch}",
                    f"e5a_norm_a{tag(value)}_bs{batch}",
                    [*norm, *blend],
                )
    else:
        note("E5A", f"skipped: {args.model} has no BatchNorm statistics to blend")

    for every in ints(args.ks):
        for batch in small:
            add(
                "E5B",
                f"TENT, update every {every} batches, batch {batch}",
                f"e5b_k{every}_bs{batch}",
                [*tent, f"experiment.adapt_every={every}", f"data.batch_size={batch}"],
            )

    tuning = ["data.skip_examples=10000", "data.num_examples=2000"]
    grid_alphas = [0.0, *floats(args.alphas)] if plan.has_batchnorm else [0.0]
    for value in grid_alphas:
        for every in [1, *ints(args.ks)]:
            for batch in ints(args.tune_batches):
                overrides = [*tent, f"experiment.adapt_every={every}", f"data.batch_size={batch}", *tuning]
                if value:
                    overrides += ["experiment.bn_stats=blend", f"experiment.bn_blend_alpha={value}"]
                add(
                    "E5C",
                    f"TUNING subset: alpha {value:g}, k {every}, batch {batch}",
                    f"e5c_a{tag(value)}_k{every}_bs{batch}",
                    overrides,
                )
    note("E5C", f"then: python scripts/choose_modified.py --model {prefix}")

    note("E6", "no new runs: analysis/qualitative.py and analysis/plots.py use E2/E3's saved predictions")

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

    if "B" in wanted:
        out.append("# B: OPTIONAL (plan section 8A, Option B)")
    if plan.has_batchnorm:
        for stage in plan.swap_stages:
            add(
                "B",
                f"stage swap: Norm at batch 1 with {stage} on training statistics",
                f"b_swap_{stage.replace('.', '')}_bs1",
                [*norm, "data.batch_size=1", f"experiment.bn_source_prefixes=[{stage}]"],
            )
    selections: list[tuple[str, list[str]]] = [
        ("last", [f"experiment.trainable_prefixes=[{','.join(plan.last_stage)}]"]),
        ("notlast", [f"experiment.frozen_prefixes=[{','.join(plan.last_stage)}]"]),
        ("first", [f"experiment.trainable_prefixes=[{','.join(plan.first_stage)}]"]),
    ]
    if plan.final_norm:
        selections.append(("nofinal", [f"experiment.frozen_prefixes=[{plan.final_norm}]"]))
    for label, overrides in selections:
        for batch in small:
            add(
                "B",
                f"which layers to adapt: {label}, batch {batch}",
                f"b_layers_{label}_bs{batch}",
                [*tent, *overrides, f"data.batch_size={batch}"],
            )
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
