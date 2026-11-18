"""Report figures from ``outputs/``: needs matplotlib.

    uv run --no-sync --with matplotlib python analysis/plots.py [--outputs outputs] \\
        [--models resnet50,convnext,vitb,levit] [--stream-window 500]

Main      e2_corruptions.png        accuracy per corruption and mean, one bar per method, one panel per model (E2)
Main      e12_severity.png          accuracy against severity 1-5 (E12 and E2): mean of the corruptions, and fog alone
Figure 1  e3_batch_size_sweep.png   accuracy vs batch size, one line per method, one panel per model
Figure 3b e6_stream.png             accuracy and entropy over the batch-64 stream, per corruption (E2)
Figure 4  e7_bn_statistics.png      per-layer noise (batch vs weather statistics) vs depth, per batch size
Figure 5  e8_learning_rate.png      accuracy vs TENT's learning rate, one line per corruption, Norm dashed
Extra     e9_gradient_norm.png      size of every TENT update over the stream, one line per corruption
Figure 2  raw_entropy_loss_sets.png no adaptation: mean entropy vs mean cross-entropy loss, one point per corruption
                                    and severity, Spearman rank correlation per model (as Figure 2 of the TENT paper)
Extra     raw_entropy_loss_<model>.png  no adaptation: every image's entropy vs loss, one panel per corruption and
                                    severity
Both entropy-loss figures need no-adaptation runs saved with the per-image loss: `<model>_raw_source` (all
severities in one run), else `<model>_e12_source_s<N>` / `<model>_e2_source` made after the loss was recorded.

`--stream-window N` sets the chunk of the stream (in images) for the accuracy/entropy figure; the default keeps
`e6_stream.png`, any other value writes `e6_stream_w<N>.png` (e.g. 640 = 10 batches of 64, or 5000).

Figure 3 (failure-case images) comes from analysis/qualitative.py. Every figure has a table version in
``outputs/summary.md`` (python analysis/summarize.py). Colors are fixed categorical slots in a fixed
order; each line also carries a distinct marker so color is never the only cue.
"""

from __future__ import annotations

import argparse
import math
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
    spearman,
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
    fig, axes = plt.subplots(1, count, figsize=(width * count, height), squeeze=False, layout="constrained")
    return fig, list(axes[0])


def legend_right(fig: Any, axes: Any) -> None:
    """One legend for the whole figure, right of the panels, with every series from any panel (a series
    missing from the last panel, such as Norm on LayerNorm models, still appears)."""
    seen: dict[str, Any] = {}
    for ax in axes:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, handle)
    if seen:
        fig.legend(list(seen.values()), list(seen), loc="outside right center", fontsize=8)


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


def fig_corruptions(rows: list[dict[str, Any]], models: list[str], out: Path) -> None:
    """Accuracy per corruption and mean accuracy (E2, severity 5, batch 64), one panel per model, one bar per
    method. The number above each TENT bar is TENT minus Norm, or minus no adaptation for models without
    BatchNorm (where Norm is the same as no adaptation)."""
    shown = [m for m in models if has_run(rows, f"{m}_e2_tent")]
    if not shown:
        return
    groups = [*CORRUPTIONS, "mean"]
    fig, axes = plt.subplots(1, len(shown), figsize=(3.7 * len(shown), 3.6), squeeze=False, layout="constrained")
    axes = list(axes[0])
    width = 0.27
    for ax, m in zip(axes, shown):
        present = [
            (slot, method, label) for slot, (method, label) in enumerate(METHODS) if has_run(rows, f"{m}_e2_{method}")
        ]
        values: dict[str, list[float]] = {}
        for slot, method, label in present:
            run = f"{m}_e2_{method}"
            values[method] = [
                100 * mean(r["accuracy"] for r in rows if r["run"] == run and r["corruption"] == c) for c in CORRUPTIONS
            ] + [accuracy(rows, run)]
        offsets = {method: (k - (len(present) - 1) / 2) * width for k, (_, method, _) in enumerate(present)}
        for slot, method, label in present:
            xs = [g + offsets[method] for g in range(len(groups))]
            ax.bar(xs, values[method], width=width - 0.03, color=SERIES[slot], label=label, zorder=3)
        reference = "norm" if "norm" in values else "source"
        for g in range(len(groups)):
            delta = values["tent"][g] - values[reference][g]
            ax.annotate(
                f"{delta:+.1f}".replace("-", "\u2212"),
                (g + offsets["tent"], values["tent"][g]),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=7,
                color=INK if delta < 0 else INK_2,
                fontweight="bold" if delta < 0 else "normal",
            )
        ax.axvline(len(CORRUPTIONS) - 0.5, color=GRID, lw=1.0)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
        ax.set_title(m, loc="left")
    axes[0].set_ylabel("top-1 accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8.5)
    fig.suptitle(
        "Accuracy per corruption, severity 5, batch 64\n"
        "Numbers above the TENT bars: TENT minus Norm (minus no adaptation for models without BatchNorm)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    save(fig, out / "e2_corruptions.png")


def fig_severity(rows: list[dict[str, Any]], models: list[str], out: Path, focus: str = "fog") -> None:
    """Accuracy against corruption severity (E12 for severities 1-4, E2 for severity 5), one column per model.
    Top row: mean accuracy over the four corruptions. Bottom row: the `focus` corruption alone."""
    pattern = re.compile(r"_e12_(?P<method>\w+?)_s(?P<severity>\d)$")
    shown = [m for m in models if any(r["run"].startswith(f"{m}_e12_") for r in rows)]
    if not shown:
        return
    fig, axes = plt.subplots(
        2, len(shown), figsize=(3.4 * len(shown) + 1.2, 6.0), squeeze=False, sharey=True, layout="constrained"
    )
    for k, m in enumerate(shown):
        for slot, (method, label) in enumerate(METHODS):
            runs = {5: f"{m}_e2_{method}"} if has_run(rows, f"{m}_e2_{method}") else {}
            for run in {r["run"] for r in rows if r["run"].startswith(f"{m}_e12_{method}_")}:
                match = pattern.search(run)
                if match and match["method"] == method:
                    runs[int(match["severity"])] = run
            if not runs:
                continue
            severities = sorted(runs)
            means = [accuracy(rows, runs[v]) for v in severities]
            line(axes[0][k], severities, means, slot, label)
            focused = [
                [100 * r["accuracy"] for r in rows if r["run"] == runs[v] and r["corruption"] == focus]
                for v in severities
            ]
            pairs = [(v, f[0]) for v, f in zip(severities, focused) if f]
            if pairs:
                line(axes[1][k], [p[0] for p in pairs], [p[1] for p in pairs], slot, label)
        axes[0][k].set_title(m, loc="left")
        for row in (0, 1):
            axes[row][k].set_xticks([1, 2, 3, 4, 5])
            axes[row][k].set_ylim(0, 100)
        axes[1][k].set_xlabel("corruption severity")
    axes[0][0].set_ylabel("mean top-1 accuracy (%)")
    axes[1][0].set_ylabel(f"{focus} accuracy (%)")
    legend_right(fig, [ax for row in axes for ax in row])
    fig.suptitle(
        f"Accuracy against severity, batch 64 (top: mean of the four corruptions; bottom: {focus} only)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    save(fig, out / "e12_severity.png")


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
        ax.set_ylim(0, 100)
        ax.set_title(m, loc="left")
        ax.set_ylabel("mean top-1 accuracy (%)")
    legend_right(fig, axes)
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
        2 * len(shown),
        len(CORRUPTIONS),
        figsize=(3.0 * len(CORRUPTIONS) + 1.4, 4.4 * len(shown)),
        squeeze=False,
        layout="constrained",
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
    legend_right(fig, [ax for row in axes for ax in row])
    noise = 100 * math.sqrt(0.25 / window)  # one std of a window's accuracy near 50%, from sampling alone
    fig.suptitle(
        f"Over the stream, batch 64, windows of {window} images (sampling noise about ±{noise:.1f} points; "
        "dotted: uniform prediction)",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    name = "e6_stream.png" if window == DEFAULT_STREAM_WINDOW else f"e6_stream_w{window}.png"
    save(fig, out / name)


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
        ax.set_ylim(0, 100)
        ax.set_xlabel("TENT learning rate (batch 64)")
        ax.set_ylabel("top-1 accuracy (%)")
        ax.set_title(m, loc="left")
    legend_right(fig, axes)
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
    legend_right(fig, axes)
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
    legend_right(fig, axes)
    fig.suptitle("BatchNorm statistics: weather shift vs small-batch noise, by layer", x=0.01, ha="left", fontsize=10)
    save(fig, out / "e7_bn_statistics.png")


def raw_split(outputs: Path, model: str, corruption: str, severity: int) -> dict[str, Any] | None:
    """No-adaptation predictions of one split that include the per-image loss: `<model>_raw_source` first,
    then E12's or E2's source run if it was made after the loss was recorded."""
    for run in (f"{model}_raw_source", f"{model}_e12_source_s{severity}", f"{model}_e2_source"):
        data = load_predictions(outputs, run, corruption, severity)
        if data is not None and "loss" in data:
            return data
    return None


def fig_entropy_loss(
    outputs: Path, models: list[str], out: Path, severities: tuple[int, ...] = (1, 2, 3, 4, 5), max_points: int = 1500
) -> None:
    """Raw data without TENT: one dot per image, entropy (x) against cross-entropy loss with the true label (y),
    correct predictions as circles and wrong ones as crosses. One figure per model: corruptions in columns,
    severities in rows, shared axes. Each panel's title gives accuracy, mean entropy and mean loss over every
    image; at most `max_points` dots are drawn per panel."""
    import numpy as np

    rng = np.random.default_rng(0)
    for model in models:
        grid = {
            (s, c): d for s in severities for c in CORRUPTIONS if (d := raw_split(outputs, model, c, s)) is not None
        }
        if not grid:
            continue
        rows_s = sorted({s for s, _ in grid})
        cols_c = [c for c in CORRUPTIONS if any((s, c) in grid for s in rows_s)]
        fig, axes = plt.subplots(
            len(rows_s),
            len(cols_c),
            figsize=(2.7 * len(cols_c) + 0.6, 2.25 * len(rows_s) + 0.9),
            sharex=True,
            sharey=True,
            squeeze=False,
            layout="constrained",
        )
        ymax = max(float(np.percentile(d["loss"], 99.5)) for d in grid.values())
        for r, severity in enumerate(rows_s):
            for k, corruption in enumerate(cols_c):
                ax = axes[r][k]
                data = grid.get((severity, corruption))
                if data is None:
                    ax.set_axis_off()
                    continue
                entropy, loss = data["entropy"], data["loss"]
                right = data["preds"] == data["labels"]
                inside = np.flatnonzero(loss <= ymax)  # the loss axis is clipped at the 99.5th percentile
                shown = rng.choice(inside, size=min(max_points, len(inside)), replace=False)
                for slot, mask, label, marker in ((0, right, "correct", "o"), (1, ~right, "wrong", "x")):
                    pick = shown[mask[shown]]
                    ax.scatter(
                        entropy[pick],
                        loss[pick],
                        s=7,
                        color=SERIES[slot],
                        marker=marker,
                        alpha=0.5,
                        linewidths=0.8 if marker == "x" else 0,
                        label=label,
                        rasterized=True,
                        zorder=3,
                    )
                ax.axvline(math.log(1000), color=INK_2, lw=0.6, ls=":")  # uniform prediction
                ax.set_title(
                    f"acc {100 * right.mean():.1f}%   H {entropy.mean():.2f}   loss {loss.mean():.2f}",
                    loc="left",
                    fontsize=8,
                    color=INK_2,
                )
                if r == 0:
                    ax.annotate(
                        corruption,
                        xy=(0.5, 1.0),
                        xytext=(0, 18),
                        xycoords="axes fraction",
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=10.5,
                        color=INK,
                    )
                if k == 0:
                    ax.set_ylabel(f"severity {severity}", fontsize=10, color=INK)
        axes[0][0].set_xlim(0, math.log(1000) + 0.2)
        axes[0][0].set_ylim(0, ymax)
        fig.supxlabel("entropy (nats)", fontsize=9, color=INK_2)
        fig.supylabel("cross-entropy loss with the true label", fontsize=9, color=INK_2)
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right", ncol=2, fontsize=8, markerscale=2)
        fig.suptitle(
            f"{model}, no adaptation: entropy vs loss per image\n"
            f"Panel titles use all images; at most {max_points} dots drawn per panel; loss axis clipped at the 99.5th "
            "percentile; dotted line: ln 1000 (uniform prediction).",
            x=0.01,
            ha="left",
            fontsize=10,
        )
        save(fig, out / f"raw_entropy_loss_{model}.png")


def fig_entropy_loss_sets(
    outputs: Path, models: list[str], out: Path, severities: tuple[int, ...] = (1, 2, 3, 4, 5)
) -> None:
    """Figure 2 (as in the TENT paper): no adaptation, one point per corruption and severity at that split's
    mean entropy (x, needs no labels) and mean cross-entropy loss (y, needs labels). One panel per model with
    the Spearman rank correlation over its points. A line joins each corruption's severities in order; marker
    size grows with severity, and only the mildest and strongest severities are numbered, to keep the
    crowded low-severity corner readable."""
    found = []
    for model in models:
        points = {
            (c, s): (float(d["entropy"].mean()), float(d["loss"].mean()))
            for c in CORRUPTIONS
            for s in severities
            if (d := raw_split(outputs, model, c, s)) is not None
        }
        if points:
            found.append((model, points))
    if not found:
        return
    fig, axes = plt.subplots(1, len(found), figsize=(3.9 * len(found), 3.9), squeeze=False, layout="constrained")
    axes = list(axes[0])
    low, high = min(severities), max(severities)
    for ax, (model, points) in zip(axes, found):
        for slot, corruption in enumerate(CORRUPTIONS):
            mine = sorted((s, xy) for (c, s), xy in points.items() if c == corruption)
            if not mine:
                continue
            xs = [xy[0] for _, xy in mine]
            ys = [xy[1] for _, xy in mine]
            ax.plot(xs, ys, color=SERIES[slot], lw=1.2, alpha=0.7, zorder=2)
            ax.scatter(
                xs,
                ys,
                s=[14 + 12 * (s - low) for s, _ in mine],
                color=SERIES[slot],
                marker=MARKERS[slot],
                edgecolors=SURFACE,
                linewidths=1.0,
                label=corruption,
                zorder=3,
            )
            for severity, (x, y) in mine:
                if severity in (low, high):
                    ax.annotate(
                        str(severity),
                        (x, y),
                        textcoords="offset points",
                        xytext=(6, -2) if severity == high else (-9, 3),
                        fontsize=7.5,
                        color=SERIES[slot],
                        fontweight="bold",
                    )
        values = list(points.values())
        rho = spearman([v[0] for v in values], [v[1] for v in values])
        rho_text = f"Spearman ρ = {rho:.2f}" if math.isfinite(rho) else "ρ: too few points"
        ax.set_title(f"{model}", loc="left", fontsize=11, color=INK)
        ax.text(
            0.03,
            0.97,
            f"{rho_text}\nn = {len(values)} splits",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            color=INK_2,
        )
        ax.set_xlabel("mean entropy (nats)")
        ax.margins(0.08)
    axes[0].set_ylabel("mean cross-entropy loss")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(labels), fontsize=8.5, markerscale=1.0)
    fig.suptitle(
        "No adaptation: mean entropy vs mean loss, one point per corruption and severity\n"
        f"Lines join severities {low} to {high} of each corruption (larger marker = stronger); "
        f"numbers mark severities {low} and {high}.",
        x=0.01,
        ha="left",
        fontsize=10,
    )
    save(fig, out / "raw_entropy_loss_sets.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=Path, default=Path("outputs"))
    parser.add_argument("--models", default="resnet50,convnext,vitb,levit")
    parser.add_argument(
        "--stream-window", type=int, default=DEFAULT_STREAM_WINDOW, help="images per E6 window (default: %(default)s)"
    )
    parser.add_argument("--severities", default="1,2,3,4,5", help="severities in the entropy-loss figures")
    args = parser.parse_args()
    if args.stream_window < 1:
        parser.error("--stream-window must be positive")
    rows = load_metrics(args.outputs)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    style()
    out = args.outputs / "figures"
    fig_batch(rows, models, out)
    fig_corruptions(rows, models, out)
    fig_severity(rows, models, out)
    fig_stream(args.outputs, rows, models, out, window=args.stream_window)
    severities = tuple(int(s) for s in args.severities.split(",") if s.strip())
    fig_entropy_loss_sets(args.outputs, models, out, severities)
    fig_entropy_loss(args.outputs, models, out, severities)
    fig_bn(args.outputs, models, out)
    fig_lr(rows, models, out)
    fig_grad(args.outputs, rows, models, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
