"""Print the experiment commands for one model, one per line (comments start with '#').

    python scripts/plan.py --model levit | bash                  # everything for LeViT, in order
    python scripts/plan.py --model resnet50 --only I2 | bash     # one experiment
    CUDA_VISIBLE_DEVICES=1 python scripts/plan.py --model edgenext --only I1,I6 | bash

Experiment IDs follow COME_edge_project_plan.md (§6). The adapted method is COME
(``experiment.objective=come``, set in the model configs) inside the TENT procedure.

  R1  ViT-B only: COME reproduction, severity 5, batch 64 (compare with the paper)
  I1  no adaptation / BatchNorm statistics only / COME at severities 5, 3, 1, batch 64
  I2  batch-size sweep (main result): BN statistics only and COME at batch 1, 2, 4, 16, 64,
      severity 5, subset, lr scaled by batch/64, 3 seeds; plus one no-adaptation run on the subset
  M1  models with BatchNorm after pooling (LeViT): COME at batch 2 without the pooled-BN fix
      (batch 1 without the fix crashes, so it is not run)
  I3  statistics vs update (includes M2): BN statistics {batch, source, ema} x {no update, COME}
      at a small batch; the batch/no-update, batch/COME and source/no-update cells come from I2
  I6  cost profile (includes M3): `profile` command for full COME and last-layers-only at batch 1
      and 64, plus last-layers-only accuracy runs at those batch sizes

Models without BatchNorm (EdgeNeXt, ViT-B) skip the BN-statistics-only runs, M1 and I3: for them
those settings are identical to no adaptation.
"""

from __future__ import annotations

import argparse
import shlex
from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPlan:
    config: str
    last_layers: tuple[str, ...]  # M3: normalization layers under these prefixes are trained
    has_batchnorm: bool = True
    has_pooled_batchnorm: bool = False
    reproduction_only: bool = False


MODELS = {
    # last_layers ~ the final stage (+ heads): LeViT 48%, MobileViTv2 41%, EdgeNeXt 42%, ResNet-50 42%
    # of the adaptable normalization parameters.
    "levit": ModelPlan("cfgs/levit_weather.yaml", ("stages.2", "head", "head_dist"), has_pooled_batchnorm=True),
    "mobilevitv2": ModelPlan("cfgs/mobilevitv2_weather.yaml", ("stages.4",)),
    "edgenext": ModelPlan("cfgs/edgenext_weather.yaml", ("stages.3", "head"), has_batchnorm=False),
    "resnet50": ModelPlan("cfgs/resnet50_weather.yaml", ("layer4",)),
    "vitb": ModelPlan("cfgs/vitb_weather.yaml", (), has_batchnorm=False, reproduction_only=True),
}
ALL = ("R1", "I1", "I2", "M1", "I3", "I6")


def command(base: list[str], name: str, overrides: list[str]) -> str:
    parts = [*base, "--name", name]
    for item in overrides:
        parts += ["--set", item]
    return " ".join(shlex.quote(part) for part in parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--config", help="override the model's config file")
    parser.add_argument("--runner", default="uv run --no-sync python", help="how to launch python")
    parser.add_argument("--only", default="", help=f"comma list of {','.join(ALL)} (default: all)")
    parser.add_argument("--batch-sizes", default="1,2,4,16,64")
    parser.add_argument("--seeds", default="0,1,2", help="stream orders for I2")
    # 4992 = 78 x 64: divisible by every batch size, so drop_last never discards images and all
    # batch sizes see exactly the same images.
    parser.add_argument("--subset", type=int, default=4992, help="images per split for I2, I3, I6, M1")
    parser.add_argument("--i1-subset", type=int, default=0, help="images per split for I1 and R1 (0 = all)")
    parser.add_argument("--i3-batch", type=int, default=4, help="small batch size for I3 and M1's comparison")
    parser.add_argument("--prefix", help="run-name prefix (default: the model key)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--set", dest="extra", action="append", default=[], help="override added to every run")
    args = parser.parse_args()
    plan = MODELS[args.model]
    wanted = {item.strip().upper() for item in args.only.split(",") if item.strip()} or set(ALL)
    unknown = wanted - set(ALL)
    if unknown:
        parser.error(f"unknown experiments: {sorted(unknown)}")
    config = args.config or plan.config
    prefix = args.prefix or args.model
    runner = shlex.split(args.runner)
    run_base = [*runner, "-m", "tnt_pytorch.experiments", "run", "--config", config]
    profile_base = [*runner, "-m", "tnt_pytorch.experiments", "profile", "--config", config]
    if args.overwrite:
        run_base.append("--overwrite")
        profile_base.append("--overwrite")
    common = list(args.extra)
    out: list[str] = []

    def add(key: str, title: str, name: str, overrides: list[str], *, profile: bool = False) -> None:
        if key in wanted:
            out.append(f"# {key}: {title}")
            out.append(command(profile_base if profile else run_base, f"{prefix}_{name}", common + overrides))

    sev5 = ["data.severities=[5]"]
    subset = [f"data.num_examples={args.subset}"]
    full = [f"data.num_examples={args.i1_subset}"] if args.i1_subset else []
    come = ["adapt.method=tent", "experiment.objective=come"]
    norm = ["adapt.method=norm"]
    source = ["adapt.method=source"]
    sizes = [int(item) for item in args.batch_sizes.split(",")]
    seeds = [int(item) for item in args.seeds.split(",")]
    last = "experiment.trainable_prefixes=[" + ",".join(plan.last_layers) + "]"

    if plan.reproduction_only:
        add("R1", "no adaptation, severity 5, batch 64", "r1_source", [*source, *sev5, *full])
        add("R1", "COME, severity 5, batch 64 (compare with the paper)", "r1_come", [*come, *sev5, *full])
        print("\n".join(out))
        return 0

    i1 = ["data.severities=[5,3,1]", *full]
    add("I1", "no adaptation, severities 5/3/1, batch 64", "i1_source", [*source, *i1])
    if plan.has_batchnorm:
        add("I1", "BatchNorm statistics only, severities 5/3/1, batch 64", "i1_norm", [*norm, *i1])
    add("I1", "COME, severities 5/3/1, batch 64; also gives layer-wise change (I7)", "i1_come", [*come, *i1])

    add("I2", "no adaptation on the sweep subset (independent of batch size)", "i2_source", [*source, *sev5, *subset])
    for seed in seeds:
        for batch in sizes:
            sweep = [*sev5, *subset, f"data.batch_size={batch}", f"runtime.seed={seed}"]
            if plan.has_batchnorm:
                add(
                    "I2",
                    f"BN statistics only, batch {batch}, seed {seed}",
                    f"i2_norm_bs{batch}_s{seed}",
                    [*norm, *sweep],
                )
            add(
                "I2",
                f"COME, batch {batch}, seed {seed}, lr scaled by batch/64",
                f"i2_come_bs{batch}_s{seed}",
                [*come, *sweep, "experiment.lr_scale_batch=true"],
            )

    small = [*sev5, *subset, f"data.batch_size={args.i3_batch}"]
    if plan.has_pooled_batchnorm:
        pooled_off = "experiment.freeze_pooled_bn=false"
        m1 = [*come, *sev5, *subset, "data.batch_size=2", "experiment.lr_scale_batch=true", pooled_off]
        add("M1", "COME at batch 2 WITHOUT the pooled-BN fix (compare with i2_come_bs2_s0)", "m1_come_bs2_nofix", m1)
    if plan.has_batchnorm:
        lr_small = "experiment.lr_scale_batch=true"
        add(
            "I3",
            f"BN statistics: EMA, no update, batch {args.i3_batch}",
            "i3_norm_ema",
            [*norm, *small, "experiment.bn_stats=ema"],
        )
        add(
            "I3",
            f"BN statistics: training (source), COME update, batch {args.i3_batch}",
            "i3_come_source",
            [*come, *small, lr_small, "experiment.bn_stats=source"],
        )
        add(
            "I3",
            f"BN statistics: EMA (M2), COME update, batch {args.i3_batch}",
            "i3_come_ema",
            [*come, *small, lr_small, "experiment.bn_stats=ema"],
        )

    for batch in (1, 64):
        timing = [*sev5, *subset, f"data.batch_size={batch}", "experiment.lr_scale_batch=true"]
        add("I6", f"profile: full COME, batch {batch}", f"i6_profile_come_bs{batch}", [*come, *timing], profile=True)
        add(
            "I6",
            f"profile: last layers only (M3), batch {batch}",
            f"i6_profile_last_bs{batch}",
            [*come, *timing, last],
            profile=True,
        )
        add("I6", f"accuracy: last layers only (M3), batch {batch}", f"i6_last_bs{batch}", [*come, *timing, last])
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
