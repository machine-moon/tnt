"""Report figures from ``outputs/``: needs matplotlib.

    uv run --no-sync --with matplotlib python analysis/plots.py [--outputs outputs] \\
        [--models resnet50,convnext,vitb,levit] [--stream-window 500]

Figure 1  e3_batch_size_sweep.png   accuracy vs batch size, one line per method, one panel per model
Figure 3b e6_stream.png             accuracy and entropy over the batch-64 stream, per corruption (E2)
Figure 4  e7_bn_statistics.png      per-layer noise (batch vs weather statistics) vs depth, per batch size
Figure 5  e8_learning_rate.png      accuracy vs TENT's learning rate, one line per corruption, Norm dashed
Extra     e9_gradient_norm.png      size of every TENT update over the stream, one line per corruption

Figure 3 (failure-case images) comes from analysis/qualitative.py. Every figure has a table version in
``outputs/summary.md`` (python analysis/summarize.py). Colors are fixed categorical slots in a fixed
order; each line also carries a distinct marker so color is never the only cue.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from common import (  # noqa: E402
    DEFAULT_STREAM_WINDOW,
    accuracy_per_window,
    has_run,
    load_bn_stats,
    load_metrics,
    load_predictions,
    mean,
)

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7b5cd6"]  # fixed order, never cycled
MARKERS = ["o", "s", "^", "D", "v"]
METHODS = (("source", "No adaptation"), ("norm", "Norm"), ("tent", "TENT"))
CORRUPTIONS = ("snow", "frost", "fog", "brightness")


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "legend.frameon": False,
        }
    )


def line(ax: Any, x: list[float], y: list[float], slot: int, label: str, **kwargs: Any) -> None:
    ax.plot(
        x,
        y,
        color=SERIES[slot],
        lw=1.8,
        marker=MARKERS[slot],
        ms=6,
        mec=SURFACE,
        mew=1.2,
        label=label,
        zorder=3,
        **kwargs,
    )


def save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def panels(count: int, width: float = 3.4, height: float = 3.0) -> tuple[Any, list[Any]]:
    fig, axes = plt.subplots(1, count, figsize=(width * count, height), squeeze=False)
    return fig, list(axes[0])


def batch_axis(ax: Any, sizes: list[int]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("batch size")


def runs_matching(rows: list[dict[str, Any]], pattern: str) -> dict[str, re.Match[str]]:
    compiled = re.compile(pattern)
    out = {}
    for run in sorted({r["run"] for r in rows}):
        match = compiled.search(run)
        if match:
            out[run] = match
    return out


def accuracy(rows: list[dict[str, Any]], run: str) -> float:
    return 100 * mean(r["accuracy"] for r in rows if r["run"] == run)


def fig_batch(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Figure 1: accuracy vs batch size, one panel per model."""
    shown = [m for m in models if runs_matching(rows, rf"^{m}_e3_")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        found = runs_matching(rows, rf"^{m}_e3_(?P<method>\w+?)_bs(?P<batch>\d+)$")
        sizes = sorted({int(match["batch"]) for match in found.values()})
        for slot, (method, label) in enumerate(METHODS):
            if method == "source":
                if has_run(rows, f"{m}_e2_source"):
                    ax.axhline(accuracy(rows, f"{m}_e2_source"), color=INK_2, lw=1.0, ls=(0, (4, 3)), label=label)
                continue
            points = sorted(
                (int(match["batch"]), accuracy(rows, run)) for run, match in found.items() if match["method"] == method
            )
            if points:
                line(ax, [p[0] for p in points], [p[1] for p in points], slot, label)
        batch_axis(ax, sizes)
        ax.set_title(m, loc="left")
        ax.set_ylabel("top-1 accuracy (%)")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Accuracy vs batch size (ImageNet-C weather, severity 5)", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e3_batch_size_sweep.png")


def fig_stream(
    outputs: Path, rows: list[dict[str, Any]], models: list[str], out: Path, window: int = DEFAULT_STREAM_WINDOW
) -> None:
    """Figure 3b (experiment 6): accuracy and entropy over the batch-64 stream (E2), one column per
    corruption; one row of panels per model pair (accuracy on top, entropy below)."""
    shown = [m for m in models if has_run(rows, f"{m}_e2_tent")]
    if not shown:
        return
    fig, axes = plt.subplots(
        2 * len(shown), len(CORRUPTIONS), figsize=(3.0 * len(CORRUPTIONS), 4.6 * len(shown)), squeeze=False
    )
    for block, m in enumerate(shown):
        for column, corruption in enumerate(CORRUPTIONS):
            top, bottom = axes[2 * block][column], axes[2 * block + 1][column]
            for slot, (method, label) in enumerate(METHODS):
                data = load_predictions(outputs, f"{m}_e2_{method}", corruption, 5)
                if data is None:
                    continue
                acc = accuracy_per_window(data["labels"], data["preds"], window)
                ent = [mean(data["entropy"][i : i + window]) for i in range(0, len(acc) * window, window)]
                xs = [window * (i + 1) for i in range(len(acc))]
                line(top, xs, [100 * a for a in acc], slot, label, markevery=max(1, len(xs) // 6))
                line(bottom, xs, ent, slot, label, markevery=max(1, len(xs) // 6))
            top.set_title(f"{m}: {corruption}", loc="left")
            bottom.axhline(6.9078, color=INK_2, lw=0.6, ls=":")  # ln 1000: a uniform prediction
            bottom.set_xlabel("images seen")
            if column == 0:
                top.set_ylabel(f"accuracy per {window} images (%)")
                bottom.set_ylabel("mean entropy (nats)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Over the stream, batch 64 (dotted: uniform prediction)", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e6_stream.png")


def fig_lr(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Figure 5 (experiment 8): accuracy vs TENT's learning rate, one line per corruption."""
    shown = [m for m in models if runs_matching(rows, rf"^{m}_e8_")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        runs = list(runs_matching(rows, rf"^{m}_e8_"))
        for slot, corruption in enumerate(CORRUPTIONS):
            pts = sorted(
                (r["lr"], 100 * r["accuracy"])
                for run in runs
                for r in rows
                if r["run"] == run and r["corruption"] == corruption
            )
            if pts:
                line(ax, [p[0] for p in pts], [p[1] for p in pts], slot, corruption)
                baseline = next(
                    (
                        r
                        for method in ("norm", "source")
                        for r in rows
                        if r["run"] == f"{m}_e2_{method}" and r["corruption"] == corruption
                    ),
                    None,
                )
                if baseline is not None:
                    ax.axhline(100 * baseline["accuracy"], color=SERIES[slot], lw=1.0, ls=(0, (4, 3)), alpha=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("TENT learning rate (batch 64)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle(
        "Learning-rate sensitivity (dashed: Norm where available, otherwise no adaptation)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    save(fig, out / "e8_learning_rate.png")


def fig_grad(outputs: Path, rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Extra (experiment 9): gradient norm of every TENT update over the stream, one line per corruption."""
    shown = [m for m in models if has_run(rows, f"{m}_e9_tent_grad_bs64")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        for slot, corruption in enumerate(CORRUPTIONS):
            data = load_predictions(outputs, f"{m}_e9_tent_grad_bs64", corruption, 5)
            if data is None or "grad_norm" not in data:
                continue
            ys = list(data["grad_norm"])
            line(ax, list(range(1, len(ys) + 1)), ys, slot, corruption, markevery=max(1, len(ys) // 8))
        ax.set_yscale("log")
        ax.set_xlabel("update (batch of 64)")
        ax.set_ylabel("gradient norm (adapted parameters)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Size of TENT's updates over the stream", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e9_gradient_norm.png")


def fig_bn(outputs: Path, models: list[str], out: Path) -> None:
    """Figure 4: per-layer noise of batch statistics vs depth, one line per batch size, plus the shift."""
    shown = [(m, load_bn_stats(outputs, f"{m}_e7_bnstats")) for m in models]
    shown = [(m, stats) for m, stats in shown if stats]
    if not shown:
        return
    fig, axes = panels(len(shown), width=3.8)
    for ax, (m, stats) in zip(axes, shown):
        by_layer: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in stats:
            by_layer[row["layer"]].append(row)
        layers = sorted(by_layer, key=lambda name: by_layer[name][0]["depth"])
        depth = [by_layer[name][0]["depth"] for name in layers]
        sizes = sorted({int(key.split("_b")[-1]) for key in stats[0] if key.startswith("noise_mean_b")})
        for slot, size in enumerate(sizes):
            ys = [mean(r[f"noise_mean_b{size}"] for r in by_layer[name]) for name in layers]
            line(ax, depth, ys, slot % len(SERIES), f"noise, batch {size}", markevery=max(1, len(depth) // 12))
        shift = [mean(r["shift_mean"] for r in by_layer[name]) for name in layers]
        ax.plot(depth, shift, color=INK, lw=1.4, ls=(0, (4, 3)), label="weather shift")
        pooled = [d for name, d in zip(layers, depth) if by_layer[name][0]["pooled"]]
        for d in pooled:
            ax.axvline(d, color=INK_2, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_xlabel("relative depth (0 = first BatchNorm, 1 = last)")
        ax.set_ylabel("mean distance (training std units)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("BatchNorm statistics: weather shift vs small-batch noise, by layer", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e7_bn_statistics.png")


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
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    style()
    out = args.outputs / "figures"
    fig_batch(rows, models, out)
    fig_stream(args.outputs, rows, models, out, window=args.stream_window)
    fig_bn(args.outputs, models, out)
    fig_lr(rows, models, out)
    fig_grad(args.outputs, rows, models, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
