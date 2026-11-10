"""Build the report tables from ``outputs/`` and write ``outputs/summary.md``.

    python analysis/summarize.py [--outputs outputs] [--models levit,mobilevitv2,edgenext,resnet50]

Run names follow scripts/plan.py: ``<model>_r1_*`` (ViT-B), ``_i1_*``, ``_i2_*``, ``_m1_*``, ``_i3_*``,
``_i6_*``. Errors are top-1 error rates. Tables that need runs which are missing are skipped with a
note. The "saved-data" sections (A1-A4, I7) only read what the runs already wrote (predictions and
layer change); they need no extra GPU time.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common import (
    auroc,
    distinct_per_window,
    expected_calibration_error,
    load_layer_change,
    load_metrics,
    load_predictions,
    load_profiles,
    mean,
    pct,
    per_class_accuracy,
    seed_spread,
    select,
)

CORRUPTIONS = ("snow", "frost", "fog", "brightness")


def table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def error_of(rows: list[dict[str, Any]], run: str, **where: Any) -> float:
    return mean([r["error"] for r in select(rows, run=run, **where)])


def pm(values: list[float]) -> str:
    if not values:
        return "-"
    average, spread = seed_spread(values)
    return pct(average) if len(values) == 1 else f"{100 * average:.1f} ± {100 * spread:.1f}%"


def r1_table(rows: list[dict[str, Any]]) -> str:
    source, come = "vitb_r1_source", "vitb_r1_come"
    if not select(rows, run=source) and not select(rows, run=come):
        return "_no R1 runs (vitb_r1_*) found_"
    body = [
        [c, pct(error_of(rows, source, corruption=c)), pct(error_of(rows, come, corruption=c)), "(fill in)"]
        for c in CORRUPTIONS
    ]
    body.append(["(mean)", pct(error_of(rows, source)), pct(error_of(rows, come)), "(fill in)"])
    return table(["corruption (severity 5)", "no adaptation", "COME (ours)", "COME (paper)"], body)


def i1_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for severity in (5, 3, 1):
            cells = [m, str(severity)]
            for method in ("source", "norm", "come"):
                run = f"{m}_i1_{method}"
                chosen = select(rows, run=run, severity=severity)
                cells.append(pct(mean([r["error"] for r in chosen])) if chosen else "-")
            if any(cell != "-" for cell in cells[2:]):
                body.append(cells)
    return table(["model", "severity", "no adaptation", "BN statistics only", "COME"], body) if body else "_no I1 runs_"


def i2_runs(rows: list[dict[str, Any]], m: str, method: str, batch: int) -> list[str]:
    return sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_i2_{method}_bs{batch}_s")})


def batch_sizes(rows: list[dict[str, Any]], m: str) -> list[int]:
    return sorted({r["batch_size"] for r in rows if r["run"].startswith(f"{m}_i2_") and "_bs" in r["run"]})


def i2_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    parts = []
    for m in models:
        sizes = batch_sizes(rows, m)
        if not sizes:
            continue
        source = error_of(rows, f"{m}_i2_source")
        body = [["no adaptation (any batch size)", *[pct(source)] * len(sizes)]]
        for method, label in (("norm", "BN statistics only"), ("come", "COME")):
            cells = [label]
            for b in sizes:
                cells.append(pm([error_of(rows, run) for run in i2_runs(rows, m, method, b)]))
            if any(cell != "-" for cell in cells[1:]):
                body.append(cells)
        gains = ["COME gain over no adaptation (points)"]
        for b in sizes:
            runs = i2_runs(rows, m, "come", b)
            gains.append(f"{100 * (source - mean([error_of(rows, run) for run in runs])):+.1f}" if runs else "-")
        body.append(gains)
        parts.append(f"**{m}** (severity 5, error, mean ± std over seeds)\n\n" + table(["", *map(str, sizes)], body))
    return "\n\n".join(parts) if parts else "_no I2 runs_"


def m1_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        nofix = f"{m}_m1_come_bs2_nofix"
        if not select(rows, run=nofix):
            continue
        fixed = error_of(rows, f"{m}_i2_come_bs2_s0")
        body.append([m, pct(error_of(rows, nofix)), pct(fixed), "crashes (one value per channel)", "runs"])
    header = ["model", "batch 2, no fix", "batch 2, pooled-BN fix", "batch 1, no fix", "batch 1, fix"]
    return table(header, body) if body else "_no M1 runs_"


def i3_table(rows: list[dict[str, Any]], models: list[str], batch: int) -> str:
    parts = []
    for m in models:
        cells = {
            ("batch", "none"): f"{m}_i2_norm_bs{batch}_s0",
            ("batch", "come"): f"{m}_i2_come_bs{batch}_s0",
            ("source", "none"): f"{m}_i2_source",
            ("source", "come"): f"{m}_i3_come_source",
            ("ema", "none"): f"{m}_i3_norm_ema",
            ("ema", "come"): f"{m}_i3_come_ema",
        }
        if not select(rows, run=cells[("ema", "come")]) and not select(rows, run=cells[("source", "come")]):
            continue
        body = []
        for stats, label in (
            ("batch", "current batch"),
            ("source", "training (source)"),
            ("ema", "running average (M2)"),
        ):
            body.append(
                [
                    label,
                    *[
                        pct(error_of(rows, cells[(stats, upd)])) if select(rows, run=cells[(stats, upd)]) else "-"
                        for upd in ("none", "come")
                    ],
                ]
            )
        parts.append(
            f"**{m}** (batch {batch}, severity 5, error)\n\n"
            + table(["BN statistics", "no update", "COME update"], body)
        )
    return "\n\n".join(parts) if parts else "_no I3 runs_"


def i6_table(rows: list[dict[str, Any]], profiles: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        source = error_of(rows, f"{m}_i2_source")
        for batch in (1, 64):
            full_error = mean([error_of(rows, run) for run in i2_runs(rows, m, "come", batch)])
            for kind, label in (("come", "full COME"), ("last", "last layers (M3)")):
                prof = [p for p in profiles if p["run"] == f"{m}_i6_profile_{kind}_bs{batch}"]
                if not prof:
                    continue
                p = prof[0]
                error = full_error if kind == "come" else error_of(rows, f"{m}_i6_last_bs{batch}")
                gain_kept = (
                    (source - error) / (source - full_error)
                    if source == source and source != full_error
                    else float("nan")
                )
                total = p.get("step_total_ms", p["adapt_total_ms"]) or 1.0
                body.append(
                    [
                        m,
                        str(batch),
                        label,
                        f"{p['plain_ms']:.2f}",
                        f"{p['adaptive_prediction_ms']:.2f}",
                        f"{p['adapt_total_ms']:.2f}",
                        f"{p['adapt_p95_ms']:.2f}",
                        f"{100 * p.get('backward_ms', 0.0) / total:.0f}%",
                        f"{p['adapt_activation_mb']:.0f}",
                        f"{p['optimizer_state_mb']:.2f}",
                        f"{p.get('adapt_gpu_kernels', 0.0):.0f}",
                        pct(error),
                        pct(gain_kept),
                    ]
                )
    header = [
        "model",
        "batch",
        "setting",
        "plain ms",
        "adaptive prediction ms",
        "prediction + update ms",
        "p95 ms",
        "backward share",
        "activation MB",
        "optimizer MB",
        "GPU kernels",
        "error",
        "gain kept",
    ]
    return table(header, body) if body else "_no I6 profiles_"


def saved_data_sections(outputs: Path, rows: list[dict[str, Any]], models: list[str]) -> str:
    """A1 calibration, A2 collapse, A3 confidence vs correctness, A4 per-corruption/class, I7 layer change."""
    a1, a2, a4, i7 = [], [], [], []
    for m in models:
        for batch in batch_sizes(rows, m):
            for method in ("source", "come"):
                run = f"{m}_i2_source" if method == "source" else f"{m}_i2_come_bs{batch}_s0"
                eces, aurocs, windows = [], [], []
                for c in CORRUPTIONS:
                    pred = load_predictions(outputs, run, c, 5)
                    if pred is None:
                        continue
                    correct = pred["preds"] == pred["labels"]
                    eces.append(expected_calibration_error(pred["confidence"], correct))
                    aurocs.append(auroc(pred["confidence"], correct))
                    windows += distinct_per_window(pred["preds"])
                if not eces or (method == "source" and batch != batch_sizes(rows, m)[0]):
                    continue
                label = "no adaptation" if method == "source" else f"COME, batch {batch}"
                a1.append([m, label, f"{100 * mean(eces):.1f}%", f"{mean(aurocs):.3f}"])
                a2.append([m, label, str(min(windows)) if windows else "-", f"{mean(windows):.0f}" if windows else "-"])
        source_run, come_run = f"{m}_i1_source", f"{m}_i1_come"
        for c in CORRUPTIONS:
            before, after = load_predictions(outputs, source_run, c, 5), load_predictions(outputs, come_run, c, 5)
            if before is None or after is None:
                continue
            acc_before = per_class_accuracy(before["labels"], before["preds"])
            acc_after = per_class_accuracy(after["labels"], after["preds"])
            helped = sum(1 for k in acc_before if acc_after.get(k, (0, 0))[0] > acc_before[k][0])
            hurt = sum(1 for k in acc_before if acc_after.get(k, (0, 0))[0] < acc_before[k][0])
            a4.append(
                [
                    m,
                    c,
                    pct(error_of(rows, source_run, corruption=c, severity=5)),
                    pct(error_of(rows, come_run, corruption=c, severity=5)),
                    str(helped),
                    str(hurt),
                ]
            )
        change = [r for r in load_layer_change(outputs, come_run) if r["severity"] == 5]
        if change:
            total = sum(r["rel_change"] for r in change) or 1.0
            thirds = [
                sum(r["rel_change"] for r in change if lo <= r["depth"] < hi) / total
                for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1.01))
            ]
            i7.append([m, *[pct(share) for share in thirds]])
    sections = [
        "### A1 / A3 Calibration and confidence vs correctness (severity 5, seed 0)\n\n"
        + (table(["model", "setting", "ECE", "AUROC (confidence flags correct)"], a1) if a1 else "_no predictions_"),
        "### A2 Collapse check: distinct predicted classes per 500-image window\n\n"
        + (table(["model", "setting", "min", "mean"], a2) if a2 else "_no predictions_"),
        "### A4 Per corruption (I1, severity 5): error and number of classes helped / hurt by COME\n\n"
        + (
            table(["model", "corruption", "no adaptation", "COME", "classes helped", "classes hurt"], a4)
            if a4
            else "_no I1 predictions_"
        ),
        "### I7 Share of relative γ/β change by network depth (I1 COME, severity 5)\n\n"
        + (table(["model", "first third", "middle third", "last third"], i7) if i7 else "_no layer_change.csv_"),
    ]
    return "\n\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--models", default="levit,mobilevitv2,edgenext,resnet50")
    parser.add_argument("--i3-batch", type=int, default=4)
    args = parser.parse_args()
    rows = load_metrics(args.outputs)
    profiles = load_profiles(args.outputs)
    if not rows and not profiles:
        raise SystemExit(f"no metrics.csv or profile.csv files under {args.outputs}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    text = "\n\n".join(
        [
            "# Results summary",
            "## R1 Reproduction: ViT-B, severity 5, batch 64\n\n" + r1_table(rows),
            "## I1 COME across severities (mean error over the four corruptions)\n\n" + i1_table(rows, models),
            "## I2 Batch-size sweep (main result)\n\n" + i2_table(rows, models),
            "## M1 Pooled-BatchNorm fix\n\n" + m1_table(rows, models),
            "## I3 / M2 Statistics vs update\n\n" + i3_table(rows, models, args.i3_batch),
            "## I6 / M3 Cost profile (severity 5)\n\n" + i6_table(rows, profiles, models),
            "## Analysis from saved data\n\n" + saved_data_sections(args.outputs, rows, models),
        ]
    )
    args.outputs.mkdir(parents=True, exist_ok=True)
    (args.outputs / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
