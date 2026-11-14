"""Build the report tables from ``outputs/`` and write ``outputs/summary.md``.

    python analysis/summarize.py [--outputs outputs] [--models levit] [--stream-window 500]

Run names follow scripts/plan.py (``<model>_e1_*`` ... ``<model>_e13_*``, ``<model>_a_*``). Accuracies are
top-1, averaged over the corruptions unless a table lists them. Tables whose runs are missing are skipped
with a note, so this can be run at any point. TENT is studied as published: the methods are no
adaptation, Norm (TENT's first half) and TENT.
"""

from __future__ import annotations

import argparse
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from common import (
    DEFAULT_STREAM_WINDOW,
    classification_metrics,
    collapse_per_window,
    has_run,
    load_bn_stats,
    load_metrics,
    load_predictions,
    load_profiles,
    load_results,
    mean,
    mean_accuracy,
    pct,
    select,
    stream_windows,
)

CORRUPTIONS = ("snow", "frost", "fog", "brightness")
METHODS = ("source", "norm", "tent")
LABELS = {"source": "No adaptation", "norm": "Norm", "tent": "TENT"}


def table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


def missing(what: str) -> str:
    return f"_No {what} runs found yet._"


def accuracy_cell(rows: list[dict[str, Any]], run: str, corruption: str | None = None) -> str:
    picked = [r["accuracy"] for r in rows if r["run"] == run and (corruption is None or r["corruption"] == corruption)]
    return pct(mean(picked)) if picked else "-"


def points(value: float) -> str:
    return "n/a" if value != value else f"{100 * value:+.1f}"


def e1_check(outputs: Path, rows: list[dict[str, Any]], models: list[str]) -> str:
    import numpy as np

    body = []
    for m in models:
        source = f"{m}_e1_source"
        if not has_run(rows, source):
            continue
        for method in ("norm", "tent"):
            run = f"{m}_e1_{method}"
            if not has_run(rows, run):
                continue
            pairs = [
                (load_predictions(outputs, source, c, 5), load_predictions(outputs, run, c, 5)) for c in CORRUPTIONS
            ]
            if any(a is None or b is None for a, b in pairs):
                check = "unverified"
            else:
                valid = all(
                    a is not None
                    and b is not None
                    and len(a["indices"]) > 0
                    and np.array_equal(a["indices"], b["indices"])
                    and np.array_equal(a["labels"], b["labels"])
                    and np.isfinite(a["entropy"]).all()
                    and np.isfinite(b["entropy"]).all()
                    for a, b in pairs
                )
                check = "pass" if valid else "**CHECK**"
            body.append(
                [m, LABELS[method]]
                + [f"{accuracy_cell(rows, source, c)} → {accuracy_cell(rows, run, c)}" for c in CORRUPTIONS]
                + [check]
            )
    if not body:
        return missing("E1")
    note = "\n\nPass requires matching image order and labels plus finite per-image entropy on all four corruptions."
    return table(["model", "method", *CORRUPTIONS, "paired predictions"], body) + note


def e2_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        source = mean_accuracy(rows, f"{m}_e2_source")
        norm = mean_accuracy(rows, f"{m}_e2_norm")
        for method in METHODS:
            run = f"{m}_e2_{method}"
            if not has_run(rows, run):
                continue
            acc = mean_accuracy(rows, run)
            body.append(
                [
                    m,
                    LABELS[method],
                    *[accuracy_cell(rows, run, c) for c in CORRUPTIONS],
                    accuracy_cell(rows, run),
                    points(acc - source) if method != "source" else "",
                    points(acc - norm) if method == "tent" else "",
                    pct(mean(r["collapse_rate"] for r in select(rows, run=run))),
                    pct(mean(r["mean_confidence"] for r in select(rows, run=run))),
                    f"{mean(r['entropy'] for r in select(rows, run=run)):.2f}",
                ]
            )
    if not body:
        return missing("E2")
    header = ["model", "method", *CORRUPTIONS, "mean", "gain vs no adapt.", "gain vs Norm", "collapse", "confidence"]
    note = (
        "\n\nGains in accuracy points. Collapse rate = share of predictions in the single most common class "
        "(healthy is about 1% or less). Entropy = mean prediction entropy (TENT's loss; max ln 1000 = 6.91)."
    )
    return table([*header, "entropy"], body) + note


def classification_table(outputs: Path, rows: list[dict[str, Any]], models: list[str]) -> str:
    """Macro precision, recall and F1 per run and corruption, computed from E2's saved predictions."""
    body = []
    for m in models:
        source = {r["corruption"]: r["accuracy"] for r in select(rows, run=f"{m}_e2_source")}
        for method in METHODS:
            run = f"{m}_e2_{method}"
            for r in select(rows, run=run):
                data = load_predictions(outputs, run, r["corruption"], r["severity"])
                if data is None:
                    continue
                scores = classification_metrics(data["labels"], data["preds"])
                body.append(
                    [
                        m,
                        LABELS[method],
                        r["corruption"],
                        pct(scores["accuracy"]),
                        pct(r["error"]),
                        points(scores["accuracy"] - source.get(r["corruption"], float("nan")))
                        if method != "source"
                        else "",
                        pct(scores["macro_precision"]),
                        pct(scores["macro_recall"]),
                        pct(scores["macro_f1"]),
                        f"{r['entropy']:.3f}",
                        pct(r["mean_confidence"]),
                        pct(r["collapse_rate"]),
                    ]
                )
    if not body:
        return missing("E2 prediction")
    note = (
        "\n\nMacro = per class, averaged over the classes present. Recall tracks accuracy here (about 10 "
        "images per class); precision drops when predictions pile onto a few classes."
    )
    header = [
        "model",
        "method",
        "corruption",
        "accuracy",
        "error",
        "gain vs no adapt. (pp)",
        "precision",
        "recall",
        "F1",
        "entropy (nats)",
        "confidence",
        "collapse",
    ]
    return table(header, body) + note


def model_size_table(outputs: Path, models: list[str]) -> str:
    body = []
    for m in models:
        results = load_results(outputs, f"{m}_e2_tent") or load_results(outputs, f"{m}_e1_tent")
        if not results:
            continue
        adaptation = results.get("adaptation", {})
        size = adaptation.get("model_size", {})
        total = size.get("total_parameters") or adaptation.get("total_parameters")
        adapted = adaptation.get("adaptable_parameters")
        by_type = size.get("norm_layers_by_type", {})
        body.append(
            [
                m,
                f"{total / 1e6:.1f}M" if total else "-",
                f"{adapted:,}" if adapted else "-",
                f"{100 * adapted / total:.2f}%" if adapted and total else "-",
                ", ".join(f"{count} {kind}" for kind, count in sorted(by_type.items())) or "-",
                f"{size['parameter_mb']:.0f}" if "parameter_mb" in size else "-",
            ]
        )
    if not body:
        return missing("E2 TENT (model size)")
    header = ["model", "parameters", "adapted by TENT", "share adapted", "normalization layers", "parameter MB"]
    return table(header, body)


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
    note = (
        "\n\nCells: mean accuracy (collapse rate). No adaptation does not depend on batch size (E2's run). All "
        "runs are TENT as published, except batch 1 on models with BatchNorm after pooling (LeViT), which needs the "
        "head fix."
    )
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
                    f"{row['plain_ms'] / row['batch_size']:.2f} / {row['adapt_total_ms'] / row['batch_size']:.2f}",
                    f"{row['adapt_p95_ms']:.2f}",
                    " / ".join(
                        f"{row.get(f'{phase}_ms', 0.0):.2f}" for phase in ("forward", "loss", "backward", "step")
                    ),
                    f"{row['images_per_s_plain']:.0f} / {row['images_per_s_adapt']:.0f}",
                    f"{row['plain_peak_mb']:.0f} / {row['adapt_peak_mb']:.0f}" if row["adapt_peak_mb"] > 0 else "—",
                    f"{row['adapt_activation_mb']:.0f}" if row["adapt_peak_mb"] > 0 else "—",
                    f"{row['param_mb']:.1f} / {row['optimizer_state_mb']:.2f}",
                ]
            )
    header = [
        "model",
        "method",
        "batch",
        "plain ms",
        "prediction ms",
        "total ms",
        "ms/image plain / run",
        "p95 ms",
        "forward / loss / backward / step ms",
        "images/s plain / adapt",
        "peak MB plain / adapt",
        "activation MB",
        "parameter / optimizer MB",
    ]
    return table(header, body) if body else missing("E4 (profile)")


def e6_stream(outputs: Path, rows: list[dict[str, Any]], models: list[str], window: int = DEFAULT_STREAM_WINDOW) -> str:
    """Accuracy, entropy and collapse over the stream, and the confidence-shortcut log."""
    parts = []
    stream = []
    for m in models:
        for method in METHODS:
            run = f"{m}_e2_{method}"
            for corruption in CORRUPTIONS:
                data = load_predictions(outputs, run, corruption, 5)
                if data is None:
                    continue
                correct = (data["labels"] == data["preds"]).astype(float)
                acc, ent = stream_windows(correct, window), stream_windows(data["entropy"], window)
                confidence = stream_windows(data["confidence"], window)
                coll = collapse_per_window(data["preds"], window)
                if acc:
                    stream.append(
                        [
                            m,
                            LABELS[method],
                            corruption,
                            f"{pct(acc[0])} → {pct(acc[-1])}",
                            f"{ent[0]:.2f} → {ent[-1]:.2f}",
                            f"{pct(confidence[0])} → {pct(confidence[-1])}",
                            f"{pct(coll[0])} → {pct(coll[-1])}",
                        ]
                    )
    if stream:
        parts.append(
            f"Over the batch-64 stream (E2), first → last full {window}-image window\n\n"
            + table(["model", "method", "corruption", "accuracy", "entropy", "confidence", "collapse"], stream)
        )
    small = []
    for m in models:
        run = f"{m}_e3_tent_bs1"
        for corruption in CORRUPTIONS:
            data = load_predictions(outputs, run, corruption, 5)
            if data is None:
                continue
            windows = collapse_per_window(data["preds"], window)
            if windows:
                small.append([m, corruption, pct(windows[0]), pct(windows[-1]), pct(max(windows))])
    if small:
        parts.append(
            f"Collapse at batch 1 (E3), per {window}-image window\n\n"
            + table(["model", "corruption", "first window", "last window", "max"], small)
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
            "Confidence shortcut (final norm's mean |scale| over the stream; a shortcut if scale and confidence "
            "rise while accuracy doesn't)\n\n"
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
    columns: list[int] = []
    for m in models:
        stats = load_bn_stats(outputs, f"{m}_e7_bnstats")
        if not stats:
            continue
        sizes = sorted({int(key.split("_b")[-1]) for key in stats[0] if key.startswith("noise_mean_b")})
        columns = sizes
        for corruption in CORRUPTIONS:
            by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in stats:
                if row["corruption"] == corruption:
                    by_stage[row["stage"]].append(row)
            for stage in sorted(by_stage, key=lambda s: min(r["depth"] for r in by_stage[s])):
                group = by_stage[stage]
                body.append(
                    [
                        m,
                        corruption,
                        stage,
                        str(len({r["layer"] for r in group})),
                        f"{mean(r['shift_mean'] for r in group):.3f}",
                        f"{mean(r['shift_var'] for r in group):.3f}",
                        *[f"{mean(r[f'noise_mean_b{b}'] for r in group):.3f}" for b in sizes],
                    ]
                )
    if not body:
        return missing("E7 (bnstats)")
    note = (
        "\n\nShift = distance between training and weather statistics (mean, and variance); noise = distance "
        "between one batch's statistics and the whole weather split's. Units: the training standard deviation, "
        "averaged over the stage's layers. Figure 4 (analysis/plots.py) shows it layer by layer."
    )
    header = ["model", "corruption", "stage", "layers", "shift mean", "shift var", *[f"noise bs {b}" for b in columns]]
    return table(header, body) + note


def e8_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        runs = sorted(
            {r["run"] for r in rows if r["run"].startswith(f"{m}_e8_")}, key=lambda run: select(rows, run=run)[0]["lr"]
        )
        source = mean_accuracy(rows, f"{m}_e2_source")
        norm = mean_accuracy(rows, f"{m}_e2_norm")
        for run in runs:
            lr = select(rows, run=run)[0]["lr"]
            acc = mean_accuracy(rows, run)
            body.append(
                [
                    m,
                    f"{lr:g}",
                    *[accuracy_cell(rows, run, c) for c in CORRUPTIONS],
                    accuracy_cell(rows, run),
                    points(acc - source),
                    points(acc - norm),
                    pct(mean(r["collapse_rate"] for r in select(rows, run=run))),
                ]
            )
    if not body:
        return missing("E8")
    note = "\n\nTENT at batch 64. Gains in accuracy points against E2's no adaptation and Norm."
    header = ["model", "lr", *CORRUPTIONS, "mean", "gain vs no adapt.", "gain vs Norm", "collapse"]
    return table(header, body) + note


def e9_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for r in select(rows, run=f"{m}_e9_tent_grad_bs64"):
            body.append(
                [
                    m,
                    r["corruption"],
                    f"{r['grad_norm_first']:.3g}",
                    f"{r['grad_norm_mean']:.3g}",
                    f"{r['grad_norm_max']:.3g}",
                    f"{r['update_norm_mean']:.3g}",
                    pct(r["accuracy"]),
                ]
            )
    if not body:
        return missing("E9")
    note = (
        "\n\nL2 norm over all adapted parameters: of the gradient before each step, and of the change each step "
        "made. Per-update values are in the run's predictions files (`grad_norm`, `update_norm`)."
    )
    header = ["model", "corruption", "grad first", "grad mean", "grad max", "update mean", "accuracy"]
    return table(header, body) + note


def e10_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    """Head fix ON (E10) vs TENT as published, head fix off (E3), per method and batch size."""
    pattern = re.compile(r"_e10_(?P<method>\w+?)_headfix_bs(?P<batch>\d+)$")
    body = []
    for m in models:
        found = sorted(
            (
                (match["method"], int(match["batch"]), run)
                for run in {r["run"] for r in rows}
                if (match := pattern.search(run)) and run.startswith(f"{m}_")
            ),
            key=lambda item: (METHODS.index(item[0]) if item[0] in METHODS else 9, item[1]),
        )
        for method, batch, run in found:
            published = f"{m}_e3_{method}_bs{batch}"
            body.append(
                [
                    m,
                    LABELS.get(method, method),
                    str(batch),
                    accuracy_cell(rows, published),
                    accuracy_cell(rows, run),
                    accuracy_cell(rows, published, "fog"),
                    accuracy_cell(rows, run, "fog"),
                ]
            )
    if not body:
        return missing("E10")
    note = (
        "\n\nAs published = E3 (head fix off). At batch 1 TENT cannot run without the head fix (PyTorch raises an "
        "error), so E3's batch-1 runs use it and there is nothing to compare."
    )
    header = ["model", "method", "batch", "as published", "head fix on", "fog, as published", "fog, head fix on"]
    return table(header, body) + note


def e11_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    pattern = re.compile(r"_e11_tent_nofinal_bs(?P<batch>\d+)$")
    body = []
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e11_")}):
            match = pattern.search(run)
            if not match:
                continue
            plain = f"{m}_e3_tent_bs{match['batch']}"
            for r in select(rows, run=run):
                ref = select(rows, run=plain, corruption=r["corruption"])
                p = ref[0] if ref else None
                body.append(
                    [
                        m,
                        match["batch"],
                        r["corruption"],
                        pct(p["accuracy"]) if p else "-",
                        f"{p['entropy']:.3f}" if p else "-",
                        pct(p["mean_confidence"]) if p else "-",
                        f"{p['probe_first']:.5f} → {p['probe_last']:.5f}" if p else "-",
                        pct(r["accuracy"]),
                        f"{r['entropy']:.3f}",
                        pct(r["mean_confidence"]),
                    ]
                )
    if not body:
        return missing("E11")
    header = [
        "model",
        "batch",
        "corruption",
        "TENT acc.",
        "TENT entropy",
        "TENT conf.",
        "final-norm scale",
        "frozen acc.",
        "frozen entropy",
        "frozen conf.",
    ]
    note = (
        "\n\nTENT (E3) adapts every normalization layer. Frozen (E11) holds the final LayerNorm scale and shift fixed. "
        "Compare entropy and confidence alongside accuracy to assess how final-layer adaptation affects predictions."
    )
    return table(header, body) + note


def e12_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    pattern = re.compile(r"_e12_(?P<method>\w+?)_s(?P<severity>\d)$")
    cells: dict[tuple[str, str], dict[int, str]] = defaultdict(dict)
    severities: set[int] = set()
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e12_")}):
            match = pattern.search(run)
            if not match:
                continue
            severity = int(match["severity"])
            severities.add(severity)
            cells[(m, match["method"])][severity] = accuracy_cell(rows, run)
        for method in METHODS:
            if (m, method) in cells and has_run(rows, f"{m}_e2_{method}"):
                cells[(m, method)][5] = accuracy_cell(rows, f"{m}_e2_{method}")
                severities.add(5)
    if not cells:
        return missing("optional E12")
    ordered = sorted(severities)
    body = [
        [m, LABELS[method], *[cells[(m, method)].get(s, "-") for s in ordered]]
        for m in models
        for method in METHODS
        if (m, method) in cells
    ]
    return table(["model", "method", *[f"severity {s}" for s in ordered]], body) + "\n\nSeverity 5 is E2."


def e13_table(rows: list[dict[str, Any]], models: list[str]) -> str:
    pattern = re.compile(r"_e13_(?P<method>\w+?)_seed(?P<seed>\d+)$")
    by: dict[tuple[str, str], list[float]] = defaultdict(list)
    for m in models:
        for method in METHODS:
            if has_run(rows, f"{m}_e2_{method}"):
                by[(m, method)].append(mean_accuracy(rows, f"{m}_e2_{method}"))
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_e13_")}):
            match = pattern.search(run)
            if match:
                by[(m, match["method"])].append(mean_accuracy(rows, run))
    body = []
    for (m, method), values in by.items():
        if len(values) < 2:
            continue
        spread = statistics.stdev(values)
        body.append(
            [m, LABELS[method], str(len(values)), f"{100 * statistics.fmean(values):.1f}%", f"{100 * spread:.2f}"]
        )
    if not body:
        return missing("optional E13")
    note = "\n\nMean accuracy over seeds (seed 0 = E2); std in accuracy points. Use it as the noise threshold."
    return table(["model", "method", "seeds", "mean accuracy", "std (points)"], body) + note


def option_a(rows: list[dict[str, Any]], models: list[str]) -> str:
    body = []
    for m in models:
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{m}_a_")}):
            first = select(rows, run=run)[0]
            body.append(
                [
                    m,
                    run.split("_a_", 1)[1],
                    first["variant"],
                    accuracy_cell(rows, run),
                    f"{mean(r['images_per_s'] for r in select(rows, run=run)):.0f}",
                ]
            )
    return table(["model", "run", "variant", "mean accuracy", "images/s"], body) if body else missing("optional A")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--models", default="resnet50,convnext,vitb,levit")
    parser.add_argument(
        "--stream-window", type=int, default=DEFAULT_STREAM_WINDOW, help="images per E6 window (default: %(default)s)"
    )
    args = parser.parse_args()
    if args.stream_window < 1:
        parser.error("--stream-window must be positive")
    rows = load_metrics(args.outputs)
    profiles = load_profiles(args.outputs)
    if not rows and not profiles:
        raise SystemExit(f"no metrics.csv or profile.csv files under {args.outputs}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sections = [
        "# Results summary",
        "## E1 Pipeline check (batch 64, check slice)\n\n" + e1_check(args.outputs, rows, models),
        "## E2 Main comparison, batch 64 (Table 1)\n\n" + e2_table(rows, models),
        "### E2 Classification metrics (macro precision, recall, F1)\n\n"
        + classification_table(args.outputs, rows, models),
        "### Model size\n\n" + model_size_table(args.outputs, models),
        "## E3 Batch-size sweep (Figure 1)\n\n" + e3_table(rows, models),
        "## E4 Cost (Table 2)\n\n" + e4_table(profiles, models),
        "## E6 Failure cases\n\n" + e6_stream(args.outputs, rows, models, window=args.stream_window),
        "## E7 BatchNorm statistics by stage (Figure 4)\n\n" + e7_table(args.outputs, models),
        "## E8 Learning-rate sensitivity (Figure 5)\n\n" + e8_table(rows, models),
        "## E9 Gradient size per update\n\n" + e9_table(rows, models),
        "## E10 Head-fix ablation\n\n" + e10_table(rows, models),
        "## E11 Confidence-shortcut test\n\n" + e11_table(rows, models),
        "## Optional: E12 Severity sweep\n\n" + e12_table(rows, models),
        "## Optional: E13 Seed repeats\n\n" + e13_table(rows, models),
        "## Optional: A Which layers matter\n\n" + option_a(rows, models),
    ]
    text = "\n\n".join(sections)
    args.outputs.mkdir(parents=True, exist_ok=True)
    (args.outputs / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
