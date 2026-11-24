"""Draw the four-model ImageNet-C report from the recorded experiments.

From the repository root, run: python3 tnt-pytorch/scripts/four_model_report.py
Add --packet --out report-output for the report PNGs, PDFs, tables, and ZIP.
Requires Matplotlib and NumPy. Source refs can be branch names or commit hashes.
Fetch origin/master and origin/tarek first if they are missing. Git reads the
summaries and traces directly, without switching branches or rerunning models.
"""

import argparse
import csv
import io
import json
import subprocess
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("ResNet-50", "ViT-B/16", "LeViT-256", "ConvNeXt V2-Huge")
WEATHER = {"fog": "#2469a2", "brightness": "#a36209", "snow": "#bb4d4e", "frost": "#248575"}
MARKERS = ("o", "s", "^", "D", "P")  # Severities 1–5, shared by every scatter panel.
SEEDS = (46, 67, 1101)
METHODS = {"without-tnt": 0, "source": 0, "with-tnt": 1, "tent": 1}
IMAGES = 50_000
BATCH_SIZE = 64
STREAM_STEPS = np.arange(0, IMAGES, BATCH_SIZE)
BATCH_COUNTS = np.minimum(BATCH_SIZE, IMAGES - STREAM_STEPS)


def git(*arguments):
    result = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return result.stdout


def read_csv(ref, path):
    return csv.DictReader(io.StringIO(git("show", f"{ref}:{path}")))


def timing_per_image(row, source):
    """Convert the native timing scope for each log to milliseconds per image."""
    if source == "tarek":
        return 1_000 * float(row["seconds"]) / IMAGES
    if source == "ashwin":
        intervals = int(row["batches"]) - 1
        mean_ms = float(row["latency_ms_mean"])
    else:
        intervals = int(row["timed_batches"])
        mean_ms = float(row["mean_batch_ms"])
    if intervals != len(STREAM_STEPS) - 1:
        raise ValueError(f"Unexpected interval count {intervals} in {source} run: {row}")
    # The timestamps start on completion of batch 1 and include the final partial batch.
    return mean_ms * intervals / int(BATCH_COUNTS[1:].sum())


def load_runs(args, *, include_latency=False):
    # Dimensions: model, weather, severity, seed, method, metric.
    # Metrics: accuracy %, entropy, loss, and optionally ms/image.
    metric_count = 4 if include_latency else 3
    runs = np.full((len(MODELS), len(WEATHER), 5, len(SEEDS), 2, metric_count), np.nan)
    sources = (
        ("ashwin", args.ashwin_ref, "ashwin-experiments/figures/runs.csv", None, "accuracy", "images", 1),
        (
            "ishar", args.ishar_ref, "ishar-experiments/report/run_metrics.csv",
            "ViT-B/16", "accuracy_pct", "examples", 1,
        ),
        ("tarek", args.tarek_ref, "tarek-experiments/summary.csv", "ConvNeXt V2-Huge", "accuracy", "examples", 100),
    )
    for source_kind, ref, path, fixed_model, accuracy_key, count_key, scale in sources:
        source = f"{ref}:{path}"
        for row in read_csv(ref, path):
            model = fixed_model or {"resnet50": "ResNet-50", "levit": "LeViT-256"}[row["model"]]
            severity = int(row["severity"])
            index = (MODELS.index(model), tuple(WEATHER).index(row["corruption"]),
                     severity - 1, SEEDS.index(int(row["seed"])), METHODS[row["method"]])
            values = (scale * float(row[accuracy_key]), float(row["entropy"]), float(row["loss"]))
            if not 1 <= severity <= 5 or int(row[count_key]) != IMAGES:
                raise ValueError(f"Unexpected severity or image count in {source}: {row}")
            if include_latency:
                latency = timing_per_image(row, source_kind)
                if latency <= 0:
                    raise ValueError(f"Nonpositive latency in {source}: {row}")
                values += (latency,)
            if not np.isfinite(values).all() or not 0 <= values[0] <= 100:
                raise ValueError(f"Invalid metrics in {source}: {row}")
            if np.isfinite(runs[index]).any():
                raise ValueError(f"Duplicate run in {source}: {index}")
            runs[index] = values
    if np.isnan(runs).any():
        raise ValueError(f"Incomplete grid: found {np.isfinite(runs[..., 0]).sum()} of 480 runs.")
    return runs


def load_streams(args, runs):
    """Read the severity-5 batch traces and check them against the run summaries."""
    streams = np.empty((len(MODELS), len(WEATHER), len(SEEDS), 2, len(STREAM_STEPS), 2))
    folders = {
        "ResNet-50": (args.ashwin_ref, "ashwin-experiments/resnet50"),
        "LeViT-256": (args.ashwin_ref, "ashwin-experiments/levit"),
        "ViT-B/16": (args.ishar_ref, "ishar-experiments"),
        "ConvNeXt V2-Huge": (args.tarek_ref, "tarek-experiments"),
    }
    for m, w, s, method in product(range(len(MODELS)), range(len(WEATHER)), range(len(SEEDS)), range(2)):
        model = MODELS[m]
        ref, root = folders[model]
        weather = tuple(WEATHER)[w]
        suffix = f"seed-{SEEDS[s]}/{weather}/severity-5"
        if model == "ConvNeXt V2-Huge":
            mode, filename = ("With-tnt", "Trace.csv") if method else ("Without-tnt", "batches.csv")
            scale = 100
        else:
            mode = "with-tnt" if method else "without-tnt"
            filename = "trace.csv"
            scale = 1
        path = f"{root}/{mode}/{suffix}/{filename}"
        rows = list(read_csv(ref, path))
        if not np.array_equal([int(row["step"]) for row in rows], STREAM_STEPS):
            raise ValueError(f"Incomplete or out-of-order stream: {ref}:{path}")
        values = np.array([[scale * float(row["acc"]), float(row["entropy"])] for row in rows])
        aggregate = np.average(values, axis=0, weights=BATCH_COUNTS)
        if not np.allclose(aggregate, runs[m, w, 4, s, method, :2], rtol=0, atol=0.0001):
            raise ValueError(f"Trace accuracy or entropy differs from the run summary: {ref}:{path}")
        streams[m, w, s, method] = values
    return streams


def load_parameters(args):
    counts = {}
    for model, folder in (("ResNet-50", "resnet50"), ("LeViT-256", "levit")):
        stats = json.loads(git("show", f"{args.ashwin_ref}:ashwin-experiments/{folder}/adapted_params.json"))
        counts[model] = (stats["adapted_parameters"], stats["total_parameters"])
    stats = json.loads(git("show", f"{args.ishar_ref}:ishar-experiments/adapted_parameters.json"))
    counts["ViT-B/16"] = (stats["adaptable_parameters"], stats["total_parameters"])
    # Exact counts from tarek:latext/short_report/main.tex; the run summary gives the fraction.
    updated, total = 110_528, 660_289_640
    shares = [
        float(row["adapted_parameter_share"])
        for row in read_csv(args.tarek_ref, "tarek-experiments/summary.csv")
        if row["method"] == "tent"
    ]
    if not shares or not np.allclose(shares, updated / total, rtol=1e-9, atol=0):
        raise ValueError("ConvNeXt parameter fraction differs from the recorded checkpoint.")
    counts["ConvNeXt V2-Huge"] = (updated, total)
    return np.array([counts[model] for model in MODELS])


def accuracy_table(change, out):
    with (out / "accuracy_change_pp.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["weather", "model", *(f"severity_{s}" for s in range(1, 6))])
        for w, weather in enumerate(WEATHER):
            for m, model in enumerate(MODELS):
                writer.writerow([weather, model, *(f"{v:.5f}" for v in change[m, w])])

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), layout="constrained")
    fig.suptitle("Change in top-1 accuracy with TENT", fontsize=16, weight="bold")
    limit = max(5, 5 * np.ceil(np.abs(change).max() / 5))
    cmap = LinearSegmentedColormap.from_list("accuracy", ["#934321", "#fffaf3", "#166b67"])
    for w, (ax, weather) in enumerate(zip(axes.flat, WEATHER)):
        values = change[:, w]
        im = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(weather.capitalize(), color=WEATHER[weather], weight="bold", loc="left")
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(4), MODELS if w % 2 == 0 else [])
        ax.tick_params(length=0)
        if w >= 2:
            ax.set_xlabel("Corruption severity")
        for m, s in np.ndindex(values.shape):
            value = values[m, s]
            ax.text(s, m, f"{value:+.1f}", ha="center", va="center",
                    color="white" if abs(value) > 0.65 * limit else "#162b37")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), location="bottom", shrink=.65, aspect=40)
    cb.set_label("TENT minus baseline (percentage points), averaged across three shuffled image orders")
    fig.savefig(out / "accuracy_change_pp.png", dpi=240)
    plt.close(fig)


def baseline_scatter(metrics, out):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.7))
    fig.suptitle("Predictive entropy and loss without TENT", x=.06, y=.98, ha="left", fontsize=16, weight="bold")
    fig.subplots_adjust(left=.11, right=.97, bottom=.13, top=.757, wspace=.22, hspace=.4)
    weather_key = [Line2D([], [], marker="o", ls="", color=c, label=w.capitalize()) for w, c in WEATHER.items()]
    severity_key = [Line2D([], [], marker=symbol, ls="", color="#4d5961", label=str(s))
                    for s, symbol in enumerate(MARKERS, 1)]
    for handles, label, y in [(weather_key, "Weather", .925), (severity_key, "Severity", .87)]:
        fig.text(.06, y, label, va="center", weight="bold")
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.15, y),
                   ncol=len(handles), frameon=False, handletextpad=.3, columnspacing=1.3)
    for m, (ax, model) in enumerate(zip(axes.flat, MODELS)):
        ax.set_title(model, loc="left", weight="bold", fontsize=11)
        ax.grid(alpha=.18)
        for w, s in product(range(len(WEATHER)), range(len(MARKERS))):
            entropy, loss = metrics[m, w, s]
            ax.scatter(entropy, loss, color=tuple(WEATHER.values())[w], marker=MARKERS[s],
                       s=43, linewidth=.5, edgecolor="white", zorder=3)
        ax.margins(.09)
    fig.supxlabel("Mean predictive entropy (nats)", y=.062, fontsize=10)
    fig.supylabel("Mean cross-entropy loss (nats)", x=.016, fontsize=10)
    fig.text(.06, .02, "Each point averages three shuffled image orders. Axis ranges vary by model.", fontsize=8)
    fig.savefig(out / "entropy_vs_loss_baseline.png", dpi=240)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ashwin-ref", default="origin/master")
    parser.add_argument("--ishar-ref", default="ishar-ViT-B")
    parser.add_argument("--tarek-ref", default="origin/tarek")
    parser.add_argument("--out", type=Path, default=ROOT / "docs/results/four_model_report")
    parser.add_argument("--packet", action="store_true", help="Export the complete figure and table packet.")
    args = parser.parse_args()
    if args.packet:
        from four_model_report_packet import write_packet

        # Match the row and panel order used in the report.
        order = [MODELS.index(model) for model in ("ResNet-50", "LeViT-256", "ViT-B/16", "ConvNeXt V2-Huge")]
        revisions = {
            label: git("rev-parse", "--verify", f"{ref}^{{commit}}").strip()
            for label, ref in (
                ("ResNet-50 and LeViT-256", args.ashwin_ref),
                ("ViT-B/16", args.ishar_ref),
                ("ConvNeXt V2-Huge", args.tarek_ref),
            )
        }
        # Resolve each ref once so every read uses the recorded revision.
        args.ashwin_ref, args.ishar_ref, args.tarek_ref = revisions.values()
        runs = load_runs(args, include_latency=True)
        write_packet(
            args.out, tuple(MODELS[index] for index in order), runs[order],
            load_streams(args, runs)[order], load_parameters(args)[order], BATCH_COUNTS, revisions,
        )
        print(f"Wrote the report figures, cost tables, PDF and ZIP to {args.out}")
        return
    runs = load_runs(args)
    baseline_metrics = runs[..., 0, 1:].mean(axis=3)
    accuracy_change = (runs[..., 1, 0] - runs[..., 0, 0]).mean(axis=3)
    args.out.mkdir(parents=True, exist_ok=True)
    accuracy_table(accuracy_change, args.out)
    baseline_scatter(baseline_metrics, args.out)
    print(f"Wrote the accuracy table, heatmap and baseline scatterplot to {args.out}")


if __name__ == "__main__":
    main()
