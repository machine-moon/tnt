"""Report figures from ``outputs/``: needs matplotlib.

    uv run --no-sync --with matplotlib python analysis/plots.py [--outputs outputs] [--prefix levit]

Every figure has a table version in ``outputs/summary.md`` (python analysis/summarize.py). Colors are
the validated categorical slots 1-4; the aqua and yellow slots are below 3:1 contrast on the light
surface, so each line also carries a direct label and a distinct marker.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from common import load_layer_change, load_metrics, mean, select  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow (fixed order)
MARKERS = ["o", "s", "^", "D"]
METHODS = {"source": 0, "norm": 1, "tent": 2}  # a method keeps its color on every figure
LABELS = {"source": "source", "norm": "BN stats only", "tent": "TENT"}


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


def line(ax: Any, x: list[float], y: list[float], slot: int, label: str, *, label_end: bool = True) -> None:
    ax.plot(x, y, color=SERIES[slot], lw=1.8, marker=MARKERS[slot], ms=6, mec=SURFACE, mew=1.2, label=label, zorder=3)
    if label_end and x:
        ax.annotate(
            label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK_2, fontsize=8
        )


def save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def fig_methods(rows: list[dict[str, Any]], p: str, out: Path) -> None:
    runs = {"source": f"{p}_e1_source", "norm": f"{p}_e2_norm", "tent": f"{p}_e3_tent"}
    corruptions = sorted({r["corruption"] for r in select(rows, run=runs["tent"])} or {r["corruption"] for r in rows})
    if not corruptions:
        return
    fig, axes = plt.subplots(1, len(corruptions), figsize=(3.1 * len(corruptions), 3.0), sharey=True, squeeze=False)
    for ax, corruption in zip(axes[0], corruptions):
        for method, run in runs.items():
            chosen = select(rows, run=run, corruption=corruption)
            by_severity = defaultdict(list)
            for r in chosen:
                by_severity[r["severity"]].append(100 * r["error"])
            xs = sorted(by_severity)
            if xs:
                line(ax, xs, [mean(by_severity[x]) for x in xs], METHODS[method], LABELS[method], label_end=False)
        ax.set_title(corruption, loc="left", color=INK_2)
        ax.set_xlabel("severity")
        ax.set_xticks([1, 2, 3, 4, 5])
    axes[0][0].set_ylabel("top-1 error (%)")
    axes[0][0].legend(loc="upper left")
    fig.suptitle("Error by weather corruption and severity", x=0.01, ha="left", fontsize=11)
    save(fig, out / "methods_by_severity.png")


def fig_batch(rows: list[dict[str, Any]], p: str, out: Path) -> None:
    sweep = [r for r in rows if r["run"].startswith(f"{p}_e4_")]
    source = select(rows, run=f"{p}_e7_ref_source") or select(rows, run=f"{p}_e1_source", severity=5)
    if not sweep:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    sizes = sorted({r["batch_size"] for r in sweep})
    for method in ("norm", "tent"):
        ys = [mean([100 * r["error"] for r in sweep if r["method"] == method and r["batch_size"] == s]) for s in sizes]
        line(ax, sizes, ys, METHODS[method], LABELS[method])
    if source:
        level = 100 * mean([r["error"] for r in source])
        ax.axhline(level, color=SERIES[0], lw=1.2, ls=(0, (4, 3)))
        ax.annotate("source", (sizes[0], level), xytext=(0, 5), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_xlabel("batch size")
    ax.set_ylabel("top-1 error (%), severity 5")
    ax.set_title("Batch size and test-time adaptation", loc="left")
    ax.set_xlim(right=max(sizes) * 2.2)
    save(fig, out / "batch_size_sweep.png")


def fig_tradeoff(rows: list[dict[str, Any]], p: str, out: Path) -> None:
    def sev5(run: str) -> list[dict[str, Any]]:
        return select(rows, run=run, severity=5, loop=0)

    points = [("source", sev5(f"{p}_e1_source")), ("full TENT", sev5(f"{p}_e3_tent"))]
    points += [
        (run.removeprefix(f"{p}_e5_"), sev5(run))
        for run in sorted({r["run"] for r in rows if r["run"].startswith(f"{p}_e5_")})
    ]
    points = [(label, chosen) for label, chosen in points if chosen]
    if len(points) < 2:
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for label, chosen in points:
        x, y = mean([r["mean_batch_ms"] for r in chosen]), 100 * mean([r["error"] for r in chosen])
        ax.scatter([x], [y], s=46, color=SERIES[0], edgecolor=SURFACE, linewidth=1.2, zorder=3)
        ax.annotate(label, (x, y), xytext=(6, 4), textcoords="offset points", color=INK_2, fontsize=8)
    ax.set_xlabel("time per batch (ms)")
    ax.set_ylabel("top-1 error (%), severity 5")
    ax.set_title("Accuracy versus adaptation cost", loc="left")
    ax.margins(x=0.18)
    save(fig, out / "accuracy_vs_cost.png")


def fig_layers(outputs: Path, p: str, out: Path) -> None:
    changes = [r for r in load_layer_change(outputs, f"{p}_e3_tent") if r["severity"] == 5]
    if not changes:
        return
    corruptions = list(dict.fromkeys(r["corruption"] for r in changes))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for ax, (param, column, title) in zip(
        axes, (("weight", "rel_change", "scale γ: relative change"), ("bias", "abs_change", "shift β: absolute change"))
    ):
        for slot, corruption in enumerate(corruptions[: len(SERIES)]):
            chosen = sorted(
                (r for r in changes if r["corruption"] == corruption and r["param"] == param), key=lambda r: r["depth"]
            )
            line(ax, [r["depth"] for r in chosen], [r[column] for r in chosen], slot, corruption, label_end=False)
        ax.set_xlabel("depth (0 = input, 1 = classifier)")
        ax.set_title(title, loc="left", color=INK_2)
    axes[0].legend(loc="upper left")
    fig.suptitle("Where TENT changes LeViT's normalization layers", x=0.01, ha="left", fontsize=11)
    save(fig, out / "layer_change.png")


def fig_continual(rows: list[dict[str, Any]], p: str, out: Path) -> None:
    stream = select(rows, run=f"{p}_e7_continual")
    if not stream:
        return
    corruptions = list(dict.fromkeys(r["corruption"] for r in stream))
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    loops = sorted({r["loop"] for r in stream})
    for slot, corruption in enumerate(corruptions[: len(SERIES)]):
        ys = [
            mean([100 * r["error"] for r in stream if r["loop"] == loop and r["corruption"] == corruption])
            for loop in loops
        ]
        line(ax, [loop + 1 for loop in loops], ys, slot, corruption)
        reference = select(rows, run=f"{p}_e7_ref_tent", corruption=corruption)
        if reference:
            ax.axhline(
                100 * mean([r["error"] for r in reference]), color=SERIES[slot], lw=1.0, ls=(0, (2, 3)), alpha=0.8
            )
    ax.set_xlabel("pass through the four corruptions (no resets)")
    ax.set_ylabel("top-1 error (%), severity 5")
    ax.set_xticks([loop + 1 for loop in loops])
    ax.set_title("Continual adaptation (dotted: episodic TENT)", loc="left")
    ax.set_xlim(right=max(loops) + 2.6)
    save(fig, out / "continual.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--prefix", default="levit")
    args = parser.parse_args()
    rows = load_metrics(args.outputs)
    if not rows:
        raise SystemExit(f"no metrics.csv files under {args.outputs}")
    style()
    out = args.outputs / "figures"
    fig_methods(rows, args.prefix, out)
    fig_batch(rows, args.prefix, out)
    fig_tradeoff(rows, args.prefix, out)
    fig_layers(args.outputs, args.prefix, out)
    fig_continual(rows, args.prefix, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
