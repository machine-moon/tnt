"""Report figures from ``outputs/``: needs matplotlib.

    uv run --no-sync --with matplotlib python analysis/plots.py [--outputs outputs] \\
        [--models levit,mobilenetv2,edgenext]

Figure 1  e3_batch_size_sweep.png   accuracy vs batch size, one line per method, one panel per model
Figure 2a e5a_blend_alpha.png       accuracy vs alpha, one line per batch size, dashed Norm + blend control
Figure 2b e5b_update_every_k.png    accuracy vs throughput for k = 1, 2, 5, 10, one line per batch size
Figure 2c e5c_modified_vs_tent.png  accuracy vs throughput: Modified TENT vs plain TENT, per batch size
Figure 4  e7_bn_statistics.png      per-layer noise (batch vs weather statistics) vs depth, per batch size
Extra     e6_stream.png             accuracy and collapse over the stream at batch 1 (TENT, Modified TENT)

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
    accuracy_per_window,
    collapse_per_window,
    has_run,
    load_bn_stats,
    load_metrics,
    load_predictions,
    mean,
)

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7b5cd6"]  # fixed order, never cycled
MARKERS = ["o", "s", "^", "D", "v"]
METHODS = (("source", "No adaptation"), ("norm", "Norm"), ("tent", "TENT"), ("modified", "Modified TENT"))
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


def throughput(rows: list[dict[str, Any]], run: str) -> float:
    return mean(r["images_per_s"] for r in rows if r["run"] == run)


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


def fig_alpha(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Figure 2a: accuracy vs alpha, one line per batch size; alpha 0 is E3's plain TENT. Dashed: the
    Norm + blend control (no gradient step)."""
    shown = [m for m in models if runs_matching(rows, rf"^{m}_e5a_")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        found = runs_matching(rows, rf"^{m}_e5a_a(?P<alpha>[0-9p]+)_bs(?P<batch>\d+)$")
        by_batch: dict[int, list[tuple[float, float]]] = defaultdict(list)
        for run, match in found.items():
            by_batch[int(match["batch"])].append((float(match["alpha"].replace("p", ".")), accuracy(rows, run)))
        for slot, batch in enumerate(sorted(by_batch)):
            points = sorted(by_batch[batch])
            if has_run(rows, f"{m}_e3_tent_bs{batch}"):
                points = [(0.0, accuracy(rows, f"{m}_e3_tent_bs{batch}")), *points]
            line(ax, [p[0] for p in points], [p[1] for p in points], slot % len(SERIES), f"batch {batch}")
            control = sorted(
                (float(match["alpha"].replace("p", ".")), accuracy(rows, run))
                for run, match in runs_matching(rows, rf"^{m}_e5a_norm_a(?P<alpha>[0-9p]+)_bs{batch}$").items()
            )
            if control:
                line(
                    ax,
                    [c[0] for c in control],
                    [c[1] for c in control],
                    slot % len(SERIES),
                    f"batch {batch}, Norm + blend",
                    ls="--",
                    alpha=0.8,
                )
        ax.set_xlabel("alpha (weight on training statistics)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Blended BatchNorm statistics (Modification 1)", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e5a_blend_alpha.png")


def fig_k(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Figure 2b: accuracy vs throughput for update every k, one line per batch size (k = 1 is E3)."""
    shown = [m for m in models if runs_matching(rows, rf"^{m}_e5b_")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        found = runs_matching(rows, rf"^{m}_e5b_k(?P<k>\d+)_bs(?P<batch>\d+)$")
        by_batch: dict[int, list[tuple[int, str]]] = defaultdict(list)
        for run, match in found.items():
            by_batch[int(match["batch"])].append((int(match["k"]), run))
        for slot, batch in enumerate(sorted(by_batch)):
            entries = sorted(by_batch[batch])
            if has_run(rows, f"{m}_e3_tent_bs{batch}"):
                entries = [(1, f"{m}_e3_tent_bs{batch}"), *entries]
            xs = [throughput(rows, run) for _, run in entries]
            ys = [accuracy(rows, run) for _, run in entries]
            line(ax, xs, ys, slot % len(SERIES), f"batch {batch}")
            for (k, _), x, y in zip(entries, xs, ys):
                ax.annotate(f"k={k}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        ax.set_xscale("log")
        ax.set_xlabel("throughput (images/s, incl. updates)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Update every k batches (Modification 2)", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e5b_update_every_k.png")


def fig_modified(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Figure 2c: Modified TENT vs plain TENT in accuracy and throughput, at each E3 batch size."""
    shown = [m for m in models if runs_matching(rows, rf"^{m}_e3_modified_bs")]
    if not shown:
        return
    fig, axes = panels(len(shown))
    for ax, m in zip(axes, shown):
        for slot, (method, label) in ((2, ("tent", "TENT")), (3, ("modified", "Modified TENT"))):
            found = runs_matching(rows, rf"^{m}_e3_{method}_bs(?P<batch>\d+)$")
            entries = sorted((int(match["batch"]), run) for run, match in found.items())
            xs = [throughput(rows, run) for _, run in entries]
            ys = [accuracy(rows, run) for _, run in entries]
            line(ax, xs, ys, slot, label)
            for (batch, _), x, y in zip(entries, xs, ys):
                ax.annotate(f"bs{batch}", (x, y), xytext=(4, -9), textcoords="offset points", fontsize=7, color=INK_2)
        ax.set_xscale("log")
        ax.set_xlabel("throughput (images/s, incl. updates)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title(m, loc="left")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Modified TENT vs TENT", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e5c_modified_vs_tent.png")


def fig_stream(outputs: Path, rows: list[dict[str, Any]], models: list[str], out: Path, window: int = 500) -> None:
    """Extra (experiment 6): accuracy and collapse over the stream at batch 1, fog."""
    shown = [m for m in models if has_run(rows, f"{m}_e3_tent_bs1")]
    if not shown:
        return
    fig, axes = plt.subplots(2, len(shown), figsize=(3.4 * len(shown), 4.8), squeeze=False)
    for column, m in enumerate(shown):
        for slot, (method, label) in ((2, ("tent", "TENT")), (3, ("modified", "Modified TENT"))):
            data = load_predictions(outputs, f"{m}_e3_{method}_bs1", "fog", 5)
            if data is None:
                continue
            acc = accuracy_per_window(data["labels"], data["preds"], window)
            collapse = collapse_per_window(data["preds"], window)
            xs = [window * (i + 1) for i in range(len(acc))]
            line(axes[0][column], xs, [100 * a for a in acc], slot, label)
            line(axes[1][column], xs, [100 * c for c in collapse], slot, label)
        axes[0][column].set_title(f"{m} (fog, batch 1)", loc="left")
        axes[0][column].set_ylabel(f"accuracy per {window} images (%)")
        axes[1][column].set_ylabel("most common class (%)")
        axes[1][column].set_xlabel("images seen")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save(fig, out / "e6_stream.png")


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
    parser.add_argument("--models", default="levit,mobilenetv2,edgenext,vitb")
    args = parser.parse_args()
    rows = load_metrics(args.outputs)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    style()
    out = args.outputs / "figures"
    fig_batch(rows, models, out)
    fig_alpha(rows, models, out)
    fig_k(rows, models, out)
    fig_modified(rows, models, out)
    fig_stream(args.outputs, rows, models, out)
    fig_bn(args.outputs, models, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
