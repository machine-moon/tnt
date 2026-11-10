"""Report figures from ``outputs/``: needs matplotlib.

    uv run --no-sync --with matplotlib python analysis/plots.py [--outputs outputs] \
        [--models levit,mobilevitv2,edgenext,resnet50]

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
from common import load_layer_change, load_metrics, load_profiles, mean, seed_spread, select  # noqa: E402

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # blue, orange, aqua, yellow (fixed order)
MARKERS = ["o", "s", "^", "D"]
# a model keeps its color slot on every figure (fixed order, never cycled)
MODEL_SLOTS = {"levit": 0, "mobilevitv2": 1, "edgenext": 2, "resnet50": 3}
PHASE_SHADES = {"forward": 1.0, "loss": 0.75, "backward": 0.5, "step": 0.3}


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


def slot_of(model: str) -> int:
    return MODEL_SLOTS.get(model, 0) % len(SERIES)


def fig_batch(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """I2 main figure: COME's gain over no adaptation vs batch size (solid), BN-only gain (dashed)."""
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    drawn = False
    for m in models:
        sweep = [r for r in rows if r["run"].startswith(f"{m}_i2_") and "_bs" in r["run"]]
        source = select(rows, run=f"{m}_i2_source")
        if not sweep or not source:
            continue
        base = 100 * mean([r["error"] for r in source])
        sizes = sorted({r["batch_size"] for r in sweep})
        for method, style_ in (("come", "-"), ("norm", (0, (4, 3)))):
            xs, ys, errs = [], [], []
            for size in sizes:
                per_seed: dict[str, list[float]] = defaultdict(list)
                for r in sweep:
                    if r["run"].startswith(f"{m}_i2_{method}_bs{size}_s"):
                        per_seed[r["run"]].append(100 * r["error"])
                if per_seed:
                    gains = [base - mean(values) for values in per_seed.values()]
                    average, spread = seed_spread(gains)
                    xs.append(size)
                    ys.append(average)
                    errs.append(spread)
            if not xs:
                continue
            slot = slot_of(m)
            label = m if method == "come" else f"{m} (BN stats only)"
            ax.errorbar(
                xs,
                ys,
                yerr=errs,
                color=SERIES[slot],
                ls=style_,
                lw=1.8 if method == "come" else 1.2,
                marker=MARKERS[slot],
                ms=5,
                mec=SURFACE,
                mew=1.0,
                capsize=2,
                label=label,
                zorder=3,
            )
            drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xscale("log", base=2)
    ticks = sorted({r["batch_size"] for r in rows if "_i2_" in r["run"] and "_bs" in r["run"]})
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlabel("batch size")
    ax.set_ylabel("accuracy gain over no adaptation (points)")
    ax.set_title("COME on edge models: gain vs batch size (severity 5)", loc="left")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    save(fig, out / "i2_batch_size_sweep.png")


def fig_cost(profiles: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """I6 figure: time per batch split into phases, plain inference as a marker, per model and setting."""
    for batch in (1, 64):
        bars = []
        for m in models:
            for kind, label in (("come", "full"), ("last", "last layers")):
                found = [p for p in profiles if p["run"] == f"{m}_i6_profile_{kind}_bs{batch}"]
                if found:
                    bars.append((m, f"{m} · {label}", found[0]))
        if not bars:
            continue
        fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(bars) + 1.2))
        for row, (m, label, p) in enumerate(bars):
            left = 0.0
            for phase, shade in PHASE_SHADES.items():
                width = p.get(f"{phase}_ms", 0.0)
                ax.barh(
                    row,
                    width,
                    left=left,
                    height=0.62,
                    color=SERIES[slot_of(m)],
                    alpha=shade,
                    edgecolor=SURFACE,
                    linewidth=2,
                    label=phase if row == 0 else None,
                )
                left += width
            ax.plot(
                [p["plain_ms"]],
                [row],
                marker="|",
                ms=14,
                mew=2,
                color=INK,
                zorder=4,
                label="plain inference" if row == 0 else None,
            )
            ax.annotate(
                f"total {p['adapt_total_ms']:.1f} ms",
                (left, row),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        ax.set_yticks(range(len(bars)))
        ax.set_yticklabels([label for _, label, _ in bars])
        ax.invert_yaxis()
        ax.set_xlabel("time per batch (ms), device synchronized")
        ax.set_title(f"Where adaptation time goes, batch {batch}", loc="left")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=5, fontsize=8)
        ax.margins(x=0.15)
        save(fig, out / f"i6_cost_bs{batch}.png")


def fig_layers(outputs: Path, models: list[str], out: Path) -> None:
    """I7 (saved data): relative change of normalization scale γ by depth, per model."""
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    drawn = False
    for m in models:
        change = [
            r for r in load_layer_change(outputs, f"{m}_i1_come") if r["severity"] == 5 and r["param"] == "weight"
        ]
        if not change:
            continue
        by_depth: dict[float, list[float]] = defaultdict(list)
        for r in change:
            by_depth[r["depth"]].append(r["rel_change"])
        xs = sorted(by_depth)
        line(ax, xs, [mean(by_depth[x]) for x in xs], slot_of(m), m, label_end=False)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    ax.set_xlabel("depth (0 = input, 1 = classifier)")
    ax.set_ylabel("relative change of γ")
    ax.set_title("Where COME changes the normalization layers (severity 5)", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out / "i7_layer_change.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--models", default="levit,mobilevitv2,edgenext,resnet50")
    args = parser.parse_args()
    rows = load_metrics(args.outputs)
    profiles = load_profiles(args.outputs)
    if not rows and not profiles:
        raise SystemExit(f"no metrics.csv or profile.csv files under {args.outputs}")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    style()
    out = args.outputs / "figures"
    fig_batch(rows, models, out)
    fig_cost(profiles, models, out)
    fig_layers(args.outputs, models, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
