"""Check the completed ViT-B weather grid and render its figures and tables."""

from __future__ import annotations

import argparse
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import correlation, mean, stdev
from zipfile import ZipFile

import numpy as np
from vitb_weather_grid import (
    BATCH_SIZE,
    CORRUPTIONS,
    IMAGES_PER_SPLIT,
    METHODS,
    PROJECT,
    SEEDS,
    SEVERITIES,
    TRACE_FIELDS,
    run_directory,
)

LABELS = {"without-tnt": "Without TENT", "with-tnt": "With TENT"}
COLORS = dict(zip(CORRUPTIONS, ("#176d92", "#9a6730", "#7154a2", "#238263"), strict=True))
MARKERS = dict(zip(SEVERITIES, ("o", "s", "^", "D", "P"), strict=True))
STREAM_COLORS = {"without-tnt": "#566478", "with-tnt": "#087e91"}
STREAM_STYLES = {"without-tnt": "--", "with-tnt": "-"}
SMOOTHING_BATCHES = 16


def read_run(root: Path, method: str, seed: int, corruption: str, severity: int) -> tuple[dict, dict[str, list[float]]]:
    directory = run_directory(root, method, seed, corruption, severity)
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    with (directory / "trace.csv").open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(TRACE_FIELDS):
            raise ValueError(f"unexpected trace fields in {directory}")
        trace = list(reader)
    steps = list(range(0, IMAGES_PER_SPLIT, BATCH_SIZE))
    if [int(row["step"]) for row in trace] != steps or metrics["examples"] != IMAGES_PER_SPLIT:
        raise ValueError(f"wrong number of batches or images in {directory}")
    sizes = [min(BATCH_SIZE, IMAGES_PER_SPLIT - step) for step in steps]
    values = {key: [float(row[key]) for row in trace] for key in TRACE_FIELDS[1:]}
    if any(not math.isfinite(value) for column in values.values() for value in column):
        raise ValueError(f"non-finite trace value in {directory}")
    counts = [round(accuracy * size / 100) for accuracy, size in zip(values["acc"], sizes, strict=True)]
    if sum(counts) != metrics["correct"] or any(
        not math.isclose(accuracy, 100 * count / size, abs_tol=1e-8) or not 0 <= count <= size
        for accuracy, count, size in zip(values["acc"], counts, sizes, strict=True)
    ):
        raise ValueError(f"inconsistent trace accuracy in {directory}")
    for key in ("entropy", "loss"):
        weighted_mean = (
            math.fsum(value * size for value, size in zip(values[key], sizes, strict=True)) / IMAGES_PER_SPLIT
        )
        if not math.isclose(weighted_mean, metrics[key], abs_tol=1e-8):
            raise ValueError(f"inconsistent trace {key} in {directory}")
    elapsed_ms = [(later - earlier) * 1000 for earlier, later in zip(values["time"], values["time"][1:])]
    if any(delta < 0 for delta in elapsed_ms):
        raise ValueError(f"timestamps go backward in {directory}")

    checkpoint = directory / "best.pt"
    if method == "with-tnt":
        with ZipFile(checkpoint) as archive:
            if not any(name.endswith("/data.pkl") for name in archive.namelist()):
                raise ValueError(f"missing model metadata in {checkpoint}")
    elif checkpoint.exists():
        raise ValueError(f"unexpected checkpoint in {directory}")
    summary = {
        "method": method,
        "seed": seed,
        "corruption": corruption,
        "severity": severity,
        "examples": IMAGES_PER_SPLIT,
        "correct": sum(counts),
        "accuracy_pct": 100 * sum(counts) / IMAGES_PER_SPLIT,
        "entropy": metrics["entropy"],
        "loss": metrics["loss"],
        "mean_batch_ms": mean(elapsed_ms),
        "timed_batches": len(elapsed_ms),
        "manifest": metrics["manifest"],
    }
    return summary, {"acc": values["acc"], "entropy": values["entropy"]}


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_figures(report: Path, splits: dict, traces: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(7.6, 5.4), layout="constrained")
    for corruption, severity in product(CORRUPTIONS, SEVERITIES):
        point = splits[corruption, severity, "without-tnt"]
        color = tuple(1 - (1 - component) * (0.34 + severity * 0.13) for component in to_rgb(COLORS[corruption]))
        ax.scatter(
            point["mean_entropy"],
            point["mean_loss"],
            s=60,
            marker=MARKERS[severity],
            c=[color],
            edgecolor=COLORS[corruption],
            linewidth=0.8,
        )
    ax.set(
        title="ViT-B/16 entropy and loss without TENT", xlabel="Mean entropy (nats)", ylabel="Mean cross-entropy (nats)"
    )
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    corruptions = ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=COLORS[corruption], label=corruption.title())
            for corruption in CORRUPTIONS
        ],
        loc="upper left",
        frameon=False,
    )
    ax.add_artist(corruptions)
    ax.legend(
        handles=[
            Line2D([], [], marker=MARKERS[severity], linestyle="", color="#464646", label=str(severity))
            for severity in SEVERITIES
        ],
        loc="lower right",
        ncol=5,
        title="Severity",
        frameon=False,
    )
    fig.savefig(report / "entropy_vs_loss.png", dpi=180)
    plt.close(fig)

    for corruption in CORRUPTIONS:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), layout="constrained")
        for method, offset, alpha in zip(METHODS, (-0.18, 0.18), (0.40, 1.0), strict=True):
            values = [splits[corruption, severity, method] for severity in SEVERITIES]
            ax.bar(
                [severity + offset for severity in SEVERITIES],
                [row["mean_accuracy_pct"] for row in values],
                yerr=[row["accuracy_sd_pp"] for row in values],
                capsize=2,
                width=0.34,
                color=COLORS[corruption],
                alpha=alpha,
                label=LABELS[method],
            )
        ax.set(
            title=f"ViT-B/16 accuracy on {corruption}",
            xlabel="Severity",
            ylabel="Accuracy (%)",
            xticks=SEVERITIES,
            ylim=(0, 100),
        )
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="upper right", frameon=False)
        fig.savefig(report / f"accuracy_{corruption}.png", dpi=180)
        plt.close(fig)

    steps = np.arange(0, IMAGES_PER_SPLIT, BATCH_SIZE)
    batch_sizes = np.minimum(BATCH_SIZE, IMAGES_PER_SPLIT - steps)
    totals = np.arange(1, len(steps) + 1)
    starts = np.maximum(0, totals - SMOOTHING_BATCHES)
    cumulative_sizes = np.concatenate(([0], batch_sizes.cumsum()))
    window_sizes = cumulative_sizes[totals] - cumulative_sizes[starts]
    stream_handles = [
        Line2D([], [], color=STREAM_COLORS[method], linestyle=STREAM_STYLES[method], label=LABELS[method])
        for method in METHODS
    ]
    for field, filename, title in (
        ("acc", "chunked_accuracy.png", "Chunked accuracy (%)"),
        ("entropy", "live_entropy.png", "Live entropy (nats)"),
    ):
        series = {
            (corruption, severity, method): np.mean(
                [traces[corruption, severity, method, seed][field] for seed in SEEDS], axis=0
            )
            for corruption, severity, method in product(CORRUPTIONS, SEVERITIES, METHODS)
        }
        y_max = 100 if field == "acc" else math.ceil(2 * max(curve.max() + 0.08 for curve in series.values())) / 2
        fig, axes = plt.subplots(
            len(CORRUPTIONS), len(SEVERITIES), figsize=(15.2, 9.2), sharex=True, sharey=True, squeeze=False
        )
        fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.10, wspace=0.12, hspace=0.23)
        fig.text(0.08, 0.955, f"ViT-B/16 · {title}", fontsize=21, fontweight="bold", va="top")
        fig.text(
            0.08,
            0.912,
            f"Faint lines show batch means across {len(SEEDS)} seeds. "
            f"Bold lines show a trailing average over {SMOOTHING_BATCHES} batches.",
            fontsize=11,
            color="#536071",
            va="top",
        )
        fig.legend(handles=stream_handles, loc="upper right", bbox_to_anchor=(0.98, 0.952), ncol=2, frameon=False)
        fig.supxlabel("Images processed before batch", x=0.53, y=0.045, fontsize=11)
        for row, corruption in enumerate(CORRUPTIONS):
            axes[row, 0].text(
                -0.30,
                0.50,
                corruption.title(),
                transform=axes[row, 0].transAxes,
                rotation=90,
                ha="center",
                va="center",
                fontweight="bold",
            )
            for column, severity in enumerate(SEVERITIES):
                ax = axes[row, column]
                if row == 0:
                    ax.set_title(f"Severity {severity}", fontsize=11, pad=8)
                for method in METHODS:
                    values = series[corruption, severity, method]
                    cumulative = np.concatenate(([0], (values * batch_sizes).cumsum()))
                    smoothed = (cumulative[totals] - cumulative[starts]) / window_sizes
                    color = STREAM_COLORS[method]
                    ax.plot(steps, values, color=color, alpha=0.19, linewidth=0.55)
                    ax.plot(steps, smoothed, color=color, linestyle=STREAM_STYLES[method], linewidth=1.35)
                ax.set(xlim=(0, IMAGES_PER_SPLIT), ylim=(0, y_max))
                ax.set_xticks((0, 25_000, 50_000), labels=("0", "25k", "50k"))
                ax.tick_params(length=0, labelsize=9, colors="#536071")
                ax.set_axisbelow(True)
                ax.grid(color="#e5e9ee", linewidth=0.75)
                for spine in ax.spines.values():
                    spine.set_color("#d5dce4")
        axes[0, 0].set_yticks(np.arange(0, y_max + 0.1, 20 if field == "acc" else 1))
        fig.savefig(report / filename, dpi=180)
        plt.close(fig)


def report(root: Path) -> None:
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["smoke"] or protocol["images_per_run"] != IMAGES_PER_SPLIT:
        raise ValueError("the report requires the complete full-stream grid")
    records = [
        read_run(root, method, seed, corruption, severity)
        for seed, corruption, severity, method in product(SEEDS, CORRUPTIONS, SEVERITIES, METHODS)
    ]
    runs = [summary for summary, _ in records]
    traces = {
        (summary["corruption"], summary["severity"], summary["method"], summary["seed"]): trace
        for summary, trace in records
    }
    for baseline, tent in zip(runs[::2], runs[1::2], strict=True):
        if baseline["manifest"] != tent["manifest"]:
            raise ValueError(f"unpaired stream at seed {tent['seed']} {tent['corruption']}/{tent['severity']}")

    splits = {}
    for corruption, severity, method in product(CORRUPTIONS, SEVERITIES, METHODS):
        group = [
            row for row in runs if (row["corruption"], row["severity"], row["method"]) == (corruption, severity, method)
        ]
        accuracies = [row["accuracy_pct"] for row in group]
        splits[corruption, severity, method] = {
            "corruption": corruption,
            "severity": severity,
            "method": method,
            "mean_accuracy_pct": mean(accuracies),
            "accuracy_sd_pp": stdev(accuracies),
            "mean_entropy": mean(row["entropy"] for row in group),
            "mean_loss": mean(row["loss"] for row in group),
        }
    destination = root / "report"
    destination.mkdir(exist_ok=True)
    write_rows(destination / "run_metrics.csv", runs)
    write_rows(destination / "seed_means.csv", list(splits.values()))
    draw_figures(destination, splits, traces)

    params = json.loads((root / "adapted_parameters.json").read_text(encoding="utf-8"))
    device = protocol["device"]["name"]
    baseline_splits = [row for row in splits.values() if row["method"] == "without-tnt"]
    entropy_loss_correlation = correlation(
        [row["mean_entropy"] for row in baseline_splits],
        [row["mean_loss"] for row in baseline_splits],
        method="ranked",
    )
    lines = [
        "# ViT-B/16 weather experiment",
        "",
        f"Completed {len(runs)} runs on {device}, each covering {IMAGES_PER_SPLIT:,} images at batch {BATCH_SIZE}. "
        "Both methods used the same shuffled stream for each seed, corruption and severity. "
        "Accuracy, entropy and cross-entropy weight each image equally. Bars average over the three seeds "
        "and show one sample standard deviation.",
        "",
        "## Entropy and loss",
        "",
        f"Spearman correlation across the {len(baseline_splits)} baseline corruption and severity means "
        f"was {entropy_loss_correlation:.3f}.",
        "",
        "## Accuracy",
        "",
        "Each row averages over the five severities and three seeds.",
        "",
        "| Corruption | Without TENT | With TENT | Change (pp) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for corruption in CORRUPTIONS:
        without, with_tent = (
            mean(splits[corruption, severity, method]["mean_accuracy_pct"] for severity in SEVERITIES)
            for method in METHODS
        )
        lines.append(f"| {corruption.title()} | {without:.2f}% | {with_tent:.2f}% | {with_tent - without:+.2f} |")
    lines += [
        "",
        "## Over the stream",
        "",
        "[Chunked accuracy](chunked_accuracy.png) and [live entropy](live_entropy.png) show batch means across "
        f"the three seeds. The darker lines average over the last {SMOOTHING_BATCHES} batches, weighted by batch size.",
        "",
        "## Adapted parameters",
        "",
        "| Model | Adapted parameters | Total parameters | Adapted share |",
        "| --- | ---: | ---: | ---: |",
        f"| ViT-B/16 | {params['adaptable_parameters']:,} | {params['total_parameters']:,} "
        f"| {params['fraction']:.4%} |",
        "",
        "## Latency",
        "",
        "Latency is the time between consecutive batch completions, including data loading, metric logging "
        "and any update. The first batch of each run has no preceding timestamp.",
        "",
        "| Method | Mean ms per batch | Timed batches |",
        "| --- | ---: | ---: |",
    ]
    for method in METHODS:
        group = [row for row in runs if row["method"] == method]
        lines.append(
            f"| {LABELS[method]} | {mean(row['mean_batch_ms'] for row in group):.2f} "
            f"| {sum(row['timed_batches'] for row in group):,} |"
        )
    (destination / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote verified results to {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/ishar-experiments")
    report(parser.parse_args().output)
