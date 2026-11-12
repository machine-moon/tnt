"""Build the report tables from ``outputs/`` and write ``outputs/summary.md``.

    python analysis/summarize.py [--outputs outputs] [--models levit,mobilenetv2,edgenext]

Run names follow scripts/plan.py (``<model>_e1_*`` ... ``<model>_e7_bnstats``, ``<model>_b_*``).
Accuracies are top-1, averaged over the corruptions unless a table lists them. Tables whose runs are
missing are skipped with a note, so this can be run at any point.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import (
    collapse_per_window,
    has_run,
    load_bn_stats,
    load_metrics,
    load_predictions,
    load_profiles,
    mean,
    mean_accuracy,
    pct,
    select,
)

CORRUPTIONS = ("snow", "frost", "fog", "brightness")
METHODS = ("source", "norm", "tent", "modified")
LABELS = {"source": "No adaptation", "norm": "Norm", "tent": "TENT", "modified": "Modified TENT"}


def table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def missing(what: str) -> str:
    return f"_No {what} runs found yet._"


def accuracy_cell(rows: list[dict[str, Any]], run: str, corruption: str | None = None) -> str:
    picked = [r["accuracy"] for r in rows if r["run"] == run and (corruption is None or r["corruption"] == corruption)]
    return pct(mean(picked)) if picked else "-"


def e1_check(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        source = f"{m}_e1_source"
        if not has_run(rows, source):
            continue
        for method in ("norm", "tent"):
            run = f"{m}_e1_{method}"
            if not has_run(rows, run):
                continue
            beats = all(
                mean(r["accuracy"] for r in select(rows, run=run, corruption=c))
                > mean(r["accuracy"] for r in select(rows, run=source, corruption=c))
                for c in ("snow", "frost", "fog")
                if select(rows, run=run, corruption=c)
            )
            body.append(
                [m, LABELS[method]]
                + [f"{accuracy_cell(rows, source, c)} → {accuracy_cell(rows, run, c)}" for c in CORRUPTIONS]
                + ["pass" if beats else "**CHECK**"]
            )
    if not body:
        return missing("E1")
    note = "\n\nPass = beats no adaptation on snow, frost and fog. Brightness is expected to barely change."
    return table(["model", "method", *CORRUPTIONS, "beats source on snow/frost/fog"], body) + note


def e2_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for method in METHODS:
            run = f"{m}_e2_{method}"
            if has_run(rows, run):
                body.append(
                    [m, LABELS[method], *[accuracy_cell(rows, run, c) for c in CORRUPTIONS], accuracy_cell(rows, run)]
                )
    return table(["model", "method", *CORRUPTIONS, "mean"], body) if body else missing("E2")


def e3_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    pattern = re.compile(r"_e3_(?P<method>\w+?)_bs(?P<batch>\d+)$")
    found: dict[str, dict[str, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
    sizes: set[int] = set()
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e3_")}):
            match = pattern.search(run)
            if not match:
                continue
            batch = int(match["batch"])
            sizes.add(batch)
            collapse = mean(r["collapse_rate"] for r in rows if r["run"] == run)
            found[m][match["method"]][batch] = f"{accuracy_cell(rows, run)} ({pct(collapse)})"
    if not found:
        return missing("E3")
    ordered = sorted(sizes)
    body = []
    for m in models:
        if m not in found:
            continue
        source = accuracy_cell(rows, f"{m}_e2_source")
        body.append([m, LABELS["source"], *[source for _ in ordered]])
        for method in METHODS[1:]:
            if method in found[m]:
                body.append([m, LABELS[method], *[found[m][method].get(b, "-") for b in ordered]])
    note = "\n\nCells: mean accuracy (collapse rate: share of predictions in the most common class)."
    return table(["model", "method", *[f"bs {b}" for b in ordered]], body) + note


def e4_method(run: str) -> str:
    return run.split("_e4_", 1)[1].rsplit("_bs", 1)[0]


def method_rank(run: str) -> int:
    method = e4_method(run)
    return METHODS.index(method) if method in METHODS else len(METHODS)


def e4_table(profiles: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for row in sorted(
            (p for p in profiles if str(p["run"]).startswith(f"{m}_e4_")),
            key=lambda p: (p["batch_size"], method_rank(p["run"])),
        ):
            method = e4_method(row["run"])
            body.append(
                [
                    m,
                    LABELS.get(method, method),
                    f"{row['batch_size']:.0f}",
                    f"{row['plain_ms']:.2f}",
                    f"{row['adaptive_prediction_ms']:.2f}",
                    f"{row['adapt_total_ms']:.2f}",
                    " / ".join(f"{row.get(f'{phase}_ms', 0.0):.2f}" for phase in ("forward", "backward", "step")),
                    f"{row['images_per_s_adapt']:.0f}",
                    f"{row['adapt_peak_mb']:.0f}",
                    f"{row['adapt_activation_mb']:.0f}",
                ]
            )
    header = [
        "model",
        "method",
        "batch",
        "plain ms",
        "prediction ms",
        "total ms",
        "fwd / bwd / step ms",
        "images/s",
        "peak MB",
        "activation MB",
    ]
    return table(header, body) if body else missing("E4 (profile)")


def sweep_table(rows: list[dict[str, Any]], models: list[str], key: str, tag: str, title: str) -> str:
    """E5A (alpha) or E5B (k): accuracy and throughput per setting and batch size."""
    pattern = re.compile(rf"_{key}_{tag}(?P<value>[0-9p.]+)_bs(?P<batch>\d+)$")
    cells: dict[str, dict[str, dict[int, str]]] = defaultdict(lambda: defaultdict(dict))
    sizes: set[int] = set()
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_{key}_")}):
            match = pattern.search(run)
            if not match:
                continue
            batch = int(match["batch"])
            sizes.add(batch)
            speed = mean(r["images_per_s"] for r in rows if r["run"] == run)
            cells[m][match["value"].replace("p", ".")][batch] = f"{accuracy_cell(rows, run)} ({speed:.0f}/s)"
    if not cells:
        return missing(key.upper())
    columns = sorted(sizes)
    body = [
        [m, value, *[cells[m][value].get(b, "-") for b in columns]]
        for m in models
        if m in cells
        for value in sorted(cells[m], key=float)
    ]
    note = "\n\nCells: mean accuracy (images per second including updates). The plain-TENT reference is E3."
    return table(["model", title, *[f"bs {b}" for b in columns]], body) + note


def e5a_control(rows: list[dict[str, Any]], models: list[str]) -> str:
    """E5A control: TENT + blend vs Norm + blend (same statistics, no gradient step)."""
    pattern = re.compile(r"_e5a_norm_a(?P<value>[0-9p]+)_bs(?P<batch>\d+)$")
    body = []
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e5a_norm_")}):
            match = pattern.search(run)
            tent = f"{m}_e5a_a{match['value']}_bs{match['batch']}" if match else ""
            if not match or not has_run(rows, tent):
                continue
            gain = mean_accuracy(rows, tent) - mean_accuracy(rows, run)
            body.append(
                [
                    m,
                    match["value"].replace("p", "."),
                    match["batch"],
                    accuracy_cell(rows, run),
                    accuracy_cell(rows, tent),
                    f"{100 * gain:+.1f}",
                ]
            )
    if not body:
        return missing("E5A control (Norm + blend)")
    note = (
        "\n\nGradient gain = TENT + blend minus Norm + blend, in accuracy points. Near 0 means the gain over "
        "plain TENT comes from the blended statistics, not from TENT's update."
    )
    return table(["model", "alpha", "batch", "Norm + blend", "TENT + blend", "gradient gain"], body) + note


def e6_stream(outputs: Path, rows: list[dict[str, Any]], models: list[str], window: int = 500) -> str:
    """Collapse over the stream and the confidence-shortcut log, from E3's saved predictions."""
    parts = []
    body = []
    for m in models:
        for method in ("tent", "modified"):
            run = f"{m}_e3_{method}_bs1"
            if not has_run(rows, run):
                continue
            for corruption in CORRUPTIONS:
                data = load_predictions(outputs, run, corruption, 5)
                if data is None:
                    continue
                windows = collapse_per_window(data["preds"], window)
                if windows:
                    body.append([m, LABELS[method], corruption, pct(windows[0]), pct(windows[-1]), pct(max(windows))])
    if body:
        parts.append(
            f"Collapse at batch 1 over the stream (share of the most common class per {window}-image window)\n\n"
            + table(["model", "method", "corruption", "first window", "last window", "max"], body)
        )
    shortcut = []
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e3_tent_bs") and r.get("track_norm")}):
            for r in select(rows, run=run):
                shortcut.append(
                    [
                        m,
                        r["track_norm"],
                        str(r["batch_size"]),
                        r["corruption"],
                        f"{r['probe_first']:.4f} → {r['probe_last']:.4f}",
                        pct(r["mean_confidence"]),
                        pct(r["accuracy"]),
                    ]
                )
    if shortcut:
        parts.append(
            "Confidence shortcut (final norm layer's mean |scale| over the stream; it is a shortcut if scale and "
            "confidence rise while accuracy doesn't)\n\n"
            + table(
                ["model", "layer", "batch", "corruption", "scale first → last", "mean confidence", "accuracy"], shortcut
            )
        )
    parts.append(
        "Failure-case images (Figure 3): `python analysis/qualitative.py --source-dir outputs/<model>_e2_source "
        "--adapted-dir outputs/<model>_e2_tent` (or an `_e3_tent_bs1` run)."
    )
    return "\n\n".join(parts)


def e7_table(outputs: Path, models: list[str]) -> str:
    body = []
    for m in models:
        stats = load_bn_stats(outputs, f"{m}_e7_bnstats")
        if not stats:
            continue
        sizes = sorted({int(key.split("_b")[-1]) for key in stats[0] if key.startswith("noise_mean_b")})
        by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in stats:
            by_stage[row["stage"]].append(row)
        for stage in sorted(by_stage, key=lambda s: min(r["depth"] for r in by_stage[s])):
            group = by_stage[stage]
            body.append(
                [
                    m,
                    stage,
                    str(len({r["layer"] for r in group})),
                    f"{mean(r['shift_mean'] for r in group):.3f}",
                    *[f"{mean(r[f'noise_mean_b{b}'] for r in group):.3f}" for b in sizes],
                ]
            )
        columns = sizes
    if not body:
        return missing("E7 (bnstats)")
    note = (
        "\n\nMean distance in units of the training standard deviation, averaged over the stage's layers and the "
        "corruptions. Shift = training vs weather statistics; noise = batch vs weather statistics. "
        "Figure 4 (analysis/plots.py) shows it layer by layer, with the variance distance too."
    )
    return table(["model", "stage", "layers", "shift", *[f"noise bs {b}" for b in columns]], body) + note


def option_b(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_b_")}):
            first = select(rows, run=run)[0]
            body.append(
                [
                    m,
                    run.split("_b_", 1)[1],
                    first["variant"],
                    accuracy_cell(rows, run),
                    f"{mean(r['images_per_s'] for r in select(rows, run=run)):.0f}",
                ]
            )
    return (
        table(["model", "run", "variant", "mean accuracy", "images/s"], body) if body else missing("optional Option B")
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--models", default="levit,mobilenetv2,edgenext,vitb")
    args = parser.parse_args()
    rows = load_metrics(args.outputs)
    profiles = load_profiles(args.outputs)
    if not rows and not profiles:
        raise SystemExit(f"no metrics.csv or profile.csv files under {args.outputs}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sections = [
        "# Results summary",
        "## E1 Correctness check (batch 64, check slice)\n\n" + e1_check(rows, models),
        "## E2 Main comparison, batch 64 (Table 1)\n\n" + e2_table(rows, models),
        "## E3 Batch-size sweep (Figure 1)\n\n" + e3_table(rows, models),
        "## E4 Cost (Table 2)\n\n" + e4_table(profiles, models),
        "## E5A Blended BatchNorm statistics (Figure 2a)\n\n" + sweep_table(rows, models, "e5a", "a", "alpha"),
        "### E5A control: does the gain need TENT's update?\n\n" + e5a_control(rows, models),
        "## E5B Update every k batches (Figure 2b)\n\n" + sweep_table(rows, models, "e5b", "k", "k"),
        "## E5C Modified TENT choice\n\nRun `python scripts/choose_modified.py --model <model>` (tuning subset).",
        "## E6 Failure cases\n\n" + e6_stream(args.outputs, rows, models),
        "## E7 BatchNorm statistics by stage (Figure 4)\n\n" + e7_table(args.outputs, models),
        "## Optional: Option B (stage swap, which layers to adapt)\n\n" + option_b(rows, models),
    ]
    text = "\n\n".join(sections)
    args.outputs.mkdir(parents=True, exist_ok=True)
    (args.outputs / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
