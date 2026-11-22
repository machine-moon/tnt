"""Figures F1-F8 and tables T1-T2 of the COMP 4102 TENT experiment plan, from the trace.csv files.

Each model is a folder that holds ``without-tnt/`` and ``with-tnt/`` (``seed-*/<corruption>/severity-*/
trace.csv``). By default every model under ``../ashwin-experiments`` is used; teammates' folders can be
added with ``--model name=path`` (their folders have no model level, so point straight at them):

    python analysis/figures.py
    python analysis/figures.py --model resnet50=../ashwin-experiments/resnet50 \\
        --model levit=../ashwin-experiments/levit --model vitb=../../ishar-experiments
    python analysis/figures.py --smooth 32            # wider trailing average on the stream figures

Run-level numbers weight every batch by its size, so they are averages over images (plan section 4). A
trace does not store the size of its last batch, so it is ``--images`` (default 50,000, every image of an
ImageNet-C split) minus the last ``step``; pass ``--images`` if the runs used a subset.

Outputs (``--out``, default ``../ashwin-experiments/figures``):
    F1-F4  entropy_vs_loss_<model>.png    without TENT, mean over seeds, one point per corruption x severity
    F5-F8  accuracy_<corruption>.png      accuracy by severity, every model with and without TENT
    T1     adapted_params.csv / .md       from each model folder's adapted_params.json
    T2     latency.csv / .md              ms per batch = differences of consecutive trace times
    stream_accuracy_<model>.png / stream_entropy_<model>.png   chunked accuracy and live entropy over the
           stream (acc / entropy columns): rows = corruptions, columns = severities, mean across seeds per batch
           (faint) and a trailing average over --smooth batches (bold, default 16); --no-stream skips them
    runs.csv, entropy_loss.csv, accuracy.csv   the numbers behind the figures

Needs matplotlib: ``uv run --with matplotlib python analysis/figures.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

METHODS = (("without-tnt", "without TENT"), ("with-tnt", "with TENT"))
CORRUPTIONS = ("fog", "brightness", "snow", "frost")
SEVERITIES = (1, 2, 3, 4, 5)
# Fixed categorical order (colour follows the entity, never its position in a given plot).
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MODEL_ORDER = ("resnet50", "vitb", "levit", "convnext")
MODEL_LABELS = {"resnet50": "ResNet-50", "vitb": "ViT-B", "levit": "LeViT", "convnext": "ConvNeXt"}
CORRUPTION_STYLE = {
    "fog": (PALETTE[0], "o"),
    "brightness": (PALETTE[1], "s"),
    "snow": (PALETTE[2], "^"),
    "frost": (PALETTE[3], "D"),
}
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"


@dataclass(frozen=True)
class Run:
    model: str
    method: str
    seed: int
    corruption: str
    severity: int
    images: int
    batches: int
    accuracy: float  # %
    entropy: float
    loss: float
    latency_ms_mean: float
    latency_ms_median: float


def read_trace(path: Path, images: int) -> dict[str, float | int] | None:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return None
    steps = [int(row["step"]) for row in rows]
    batch = steps[1] - steps[0] if len(steps) > 1 else max(1, images)
    last = images - steps[-1]
    if not 0 < last <= batch:
        last = batch  # the run did not use ``images`` images; assume a full last batch
    weights = [b - a for a, b in zip(steps, steps[1:])] + [last]
    total = sum(weights)

    def mean(column: str) -> float:
        return sum(w * float(row[column]) for w, row in zip(weights, rows)) / total

    times = [float(row["time"]) for row in rows]
    gaps = [1000.0 * (b - a) for a, b in zip(times, times[1:])]
    return {
        "images": total,
        "batches": len(rows),
        "accuracy": mean("acc"),
        "entropy": mean("entropy"),
        "loss": mean("loss"),
        "latency_ms_mean": statistics.fmean(gaps) if gaps else float("nan"),
        "latency_ms_median": statistics.median(gaps) if gaps else float("nan"),
    }


def load_runs(model: str, root: Path, images: int) -> list[Run]:
    runs = []
    for method, _ in METHODS:
        for path in sorted((root / method).glob("seed-*/*/severity-*/trace.csv")):
            seed = re.fullmatch(r"seed-(\d+)", path.parents[2].name)
            severity = re.fullmatch(r"severity-(\d+)", path.parent.name)
            if seed is None or severity is None:
                continue
            numbers = read_trace(path, images)
            if numbers is not None:
                runs.append(
                    Run(model, method, int(seed.group(1)), path.parents[1].name, int(severity.group(1)), **numbers)
                )  # type: ignore[arg-type]
    return runs


def discover(root: Path) -> dict[str, Path]:
    found = (
        {
            path.name: path
            for path in sorted(root.iterdir())
            if path.is_dir() and any((path / method).is_dir() for method, _ in METHODS)
        }
        if root.is_dir()
        else {}
    )
    return dict(sorted(found.items(), key=lambda item: _model_rank(item[0])))


def _model_rank(name: str) -> tuple[int, str]:
    return (MODEL_ORDER.index(name), name) if name in MODEL_ORDER else (len(MODEL_ORDER), name)


def model_colors(models: Iterable[str]) -> dict[str, str]:
    colors: dict[str, str] = {}
    extra = len(MODEL_ORDER)
    for name in models:
        if name in MODEL_ORDER:
            colors[name] = PALETTE[MODEL_ORDER.index(name)]
        else:
            colors[name] = PALETTE[extra % len(PALETTE)]
            extra += 1
    return colors


def tint(hex_color: str, amount: float) -> str:
    """Mix a colour toward white (amount 0 = unchanged, 1 = white)."""
    rgb = [int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(c + (255 - c) * amount):02x}" for c in rgb)


def label(model: str) -> str:
    return MODEL_LABELS.get(model, model)


def grouped(runs: Sequence[Run], *keys: str) -> dict[tuple, list[Run]]:
    groups: dict[tuple, list[Run]] = defaultdict(list)
    for run in runs:
        groups[tuple(getattr(run, key) for key in keys)].append(run)
    return groups


def _std(values: Sequence[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    header = list(rows[0])
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(row[key]) for key in header) + " |" for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def entropy_vs_loss(runs: Sequence[Run], out: Path, plt) -> list[dict]:
    """F1-F4: one scatter per model, without TENT, averaged over seeds."""
    from matplotlib.lines import Line2D

    rows = []
    source = [run for run in runs if run.method == "without-tnt"]
    by_model = grouped(source, "model")
    for (model,), model_runs in sorted(by_model.items(), key=lambda item: _model_rank(item[0][0])):
        fig, ax = plt.subplots(figsize=(5.4, 4.2), dpi=160)
        _style(ax)
        for (corruption, severity), cell in sorted(grouped(model_runs, "corruption", "severity").items()):
            entropy = statistics.fmean(run.entropy for run in cell)
            loss = statistics.fmean(run.loss for run in cell)
            rows.append(
                {
                    "model": model,
                    "corruption": corruption,
                    "severity": severity,
                    "seeds": len(cell),
                    "mean_entropy": round(entropy, 6),
                    "mean_loss": round(loss, 6),
                }
            )
            color, marker = CORRUPTION_STYLE.get(corruption, (MUTED, "o"))
            ax.scatter(
                entropy,
                loss,
                s=64,
                marker=marker,
                color=tint(color, 0.16 * (5 - severity)),
                edgecolors="white",
                linewidths=1.0,
                zorder=3,
            )
        handles = [
            Line2D(
                [], [], linestyle="", marker=CORRUPTION_STYLE[c][1], color=CORRUPTION_STYLE[c][0], markersize=7, label=c
            )
            for c in CORRUPTIONS
            if any(r.corruption == c for r in model_runs)
        ]
        handles += [
            Line2D(
                [], [], linestyle="", marker="o", color=tint(MUTED, 0.16 * (5 - s)), markersize=7, label=f"severity {s}"
            )
            for s in (1, 3, 5)
        ]
        ax.legend(handles=handles, frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
        ax.set_xlabel("Mean entropy", color=INK)
        ax.set_ylabel("Mean loss (cross-entropy)", color=INK)
        ax.set_title(f"{label(model)}: entropy vs. loss, without TENT", color=INK, fontsize=11, loc="left")
        fig.text(
            0.01,
            0.005,
            "One point per corruption x severity, mean over seeds. Lighter = lower severity.",
            color=MUTED,
            fontsize=7,
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"entropy_vs_loss_{model}.png")
        plt.close(fig)
    return rows


def accuracy_bars(runs: Sequence[Run], out: Path, plt) -> list[dict]:
    """F5-F8: one grouped bar chart per corruption; groups = severity, bars = model x method."""
    from matplotlib.patches import Patch

    rows = []
    models = sorted({run.model for run in runs}, key=_model_rank)
    colors = model_colors(models)
    cells = grouped(runs, "model", "method", "corruption", "severity")
    for (model, method, corruption, severity), cell in sorted(cells.items()):
        values = [run.accuracy for run in cell]
        rows.append(
            {
                "model": model,
                "method": method,
                "corruption": corruption,
                "severity": severity,
                "seeds": len(cell),
                "accuracy_mean": round(statistics.fmean(values), 4),
                "accuracy_std": round(_std(values), 4),
            }
        )
    bars = [(model, method) for model in models for method, _ in METHODS]
    width = 0.8 / len(bars)
    for corruption in [c for c in CORRUPTIONS if any(run.corruption == c for run in runs)]:
        fig, ax = plt.subplots(figsize=(10, 4.2), dpi=160)
        _style(ax)
        ax.grid(False, axis="x")
        for index, (model, method) in enumerate(bars):
            xs, ys, errs = [], [], []
            for severity in SEVERITIES:
                cell = cells.get((model, method, corruption, severity))
                if cell:
                    values = [run.accuracy for run in cell]
                    xs.append(severity - 0.4 + width * (index + 0.5))
                    ys.append(statistics.fmean(values))
                    errs.append(_std(values))
            if not xs:
                continue
            without = method == "without-tnt"
            ax.bar(
                xs,
                ys,
                width=width * 0.92,
                color=tint(colors[model], 0.55) if without else colors[model],
                hatch="////" if without else None,
                edgecolor="white",
                linewidth=0.0,
                zorder=2,
            )
            if any(errs):
                ax.errorbar(xs, ys, yerr=errs, fmt="none", ecolor=INK, elinewidth=0.8, capsize=1.5, zorder=3)
        legend = []
        for model in models:
            legend.append(
                Patch(
                    facecolor=tint(colors[model], 0.55),
                    hatch="////",
                    edgecolor="white",
                    label=f"{label(model)} without TENT",
                )
            )
            legend.append(Patch(facecolor=colors[model], label=f"{label(model)} with TENT"))
        ax.legend(
            handles=legend,
            frameon=False,
            fontsize=8,
            ncol=len(models),
            labelcolor=INK,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.14),
        )
        ax.set_xticks(SEVERITIES, [f"severity {s}" for s in SEVERITIES])
        ax.set_ylabel("Accuracy (%)", color=INK)
        ax.set_ylim(0, 100)
        ax.set_title(f"{corruption.capitalize()}: accuracy with and without TENT", color=INK, fontsize=11, loc="left")
        fig.text(
            0.01, 0.005, "Bars: mean over seeds; error bars: standard deviation across seeds.", color=MUTED, fontsize=7
        )
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(out / f"accuracy_{corruption}.png")
        plt.close(fig)
    return rows


def params_table(model_dirs: dict[str, Path]) -> list[dict]:
    """T1, from each model folder's adapted_params.json (written by the experiment runner)."""
    rows = []
    for model, root in model_dirs.items():
        path = root / "adapted_params.json"
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        rows.append(
            {
                "model": label(model),
                "checkpoint": data["model"],
                "adapted_parameters": data["adapted_parameters"],
                "total_parameters": data["total_parameters"],
                "percent_of_total": round(data["percent_of_total"], 4),
                "norm_layers": data["norm_layers"],
            }
        )
    return rows


def latency_table(runs: Sequence[Run]) -> list[dict]:
    """T2: ms per batch (consecutive trace time differences), averaged over every run of the method."""
    rows = []
    for (model,), model_runs in sorted(grouped(runs, "model").items(), key=lambda item: _model_rank(item[0][0])):
        means = {}
        for method, _ in METHODS:
            values = [run.latency_ms_mean for run in model_runs if run.method == method and run.batches > 1]
            medians = [run.latency_ms_median for run in model_runs if run.method == method and run.batches > 1]
            if values:
                means[method] = statistics.fmean(values)
                rows.append(
                    {
                        "model": label(model),
                        "method": method,
                        "runs": len(values),
                        "ms_per_batch_mean": round(means[method], 2),
                        "ms_per_batch_median": round(statistics.median(medians), 2),
                        "slowdown": "",
                    }
                )
        if len(means) == 2 and means["without-tnt"] > 0:
            rows[-1]["slowdown"] = f"{means['with-tnt'] / means['without-tnt']:.2f}x"
    return rows


def moving_average(values: Sequence[float], window: int) -> list[float]:
    """Trailing mean over the last ``window`` batches (shorter at the start of the stream)."""
    out, total = [], 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        out.append(total / min(index + 1, window))
    return out


def seed_mean_stream(root: Path, method: str, corruption: str, severity: int, column: str) -> tuple[list, list]:
    """Per-batch mean of ``column`` across every seed's trace.csv for one cell, aligned by ``step``."""
    by_step: dict[int, list[float]] = defaultdict(list)
    for path in sorted((root / method).glob(f"seed-*/{corruption}/severity-{severity}/trace.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                by_step[int(row["step"])].append(float(row[column]))
    steps = sorted(by_step)
    return steps, [statistics.fmean(by_step[step]) for step in steps]


STREAM_METRICS = (
    ("acc", "accuracy", "Chunked accuracy (%)"),
    ("entropy", "entropy", "Live entropy (nats)"),
)
STREAM_STYLE = {"without-tnt": ("#2f3a4a", "--"), "with-tnt": ("#16879b", "-")}


def stream_grid(model: str, root: Path, out: Path, plt, window: int = 16) -> list[Path]:
    """Chunked accuracy and live entropy for one model: rows = corruptions, columns = severities.

    Faint lines: the per-batch value averaged over the seeds. Bold: a trailing average over ``window``
    batches of that seed mean (``window`` <= 1 draws the seed mean only).
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    cells = {
        (method, corruption, severity, column): seed_mean_stream(root, method, corruption, severity, column)
        for method, _ in METHODS
        for corruption in CORRUPTIONS
        for severity in SEVERITIES
        for column, _, _ in STREAM_METRICS
    }
    if not any(steps for steps, _ in cells.values()):
        return []
    written = []
    for column, file_tag, title in STREAM_METRICS:
        fig, axes = plt.subplots(
            len(CORRUPTIONS), len(SEVERITIES), figsize=(13, 8.2), dpi=160, sharex=True, sharey=True, squeeze=False
        )
        top = 0.0
        for row, corruption in enumerate(CORRUPTIONS):
            for col, severity in enumerate(SEVERITIES):
                ax = axes[row][col]
                _style(ax)
                for method, _ in METHODS:
                    steps, values = cells[(method, corruption, severity, column)]
                    if not steps:
                        continue
                    color, dash = STREAM_STYLE[method]
                    top = max(top, max(values))
                    if window > 1:
                        ax.plot(steps, values, color=color, linewidth=0.5, alpha=0.22, zorder=1)
                        ax.plot(
                            steps, moving_average(values, window), color=color, linewidth=1.6, linestyle=dash, zorder=2
                        )
                    else:
                        ax.plot(steps, values, color=color, linewidth=1.0, linestyle=dash, zorder=2)
                if row == 0:
                    ax.set_title(f"Severity {severity}", color=INK, fontsize=10)
                if col == 0:
                    ax.set_ylabel(corruption.capitalize(), color=INK, fontsize=10, fontweight="bold", labelpad=10)
                ax.tick_params(labelsize=7)
                ax.set_xticks([0, 25000, 50000])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:g}k" if x else "0"))
        if column == "acc":
            axes[0][0].set_ylim(0, 100)
        else:
            axes[0][0].set_ylim(0, max(top * 1.05, 0.1))
        fig.supxlabel("Images processed before batch", color=INK, fontsize=10)
        fig.suptitle(f"{label(model)} · {title}", color=INK, fontsize=15, fontweight="bold", x=0.01, ha="left", y=0.995)
        smooth = f" Bold lines show a trailing average over {window} batches." if window > 1 else ""
        fig.text(0.01, 0.945, f"Faint lines show batch means across seeds.{smooth}", color=MUTED, fontsize=9)
        handles = [
            Line2D(
                [],
                [],
                color=STREAM_STYLE[method][0],
                linestyle=STREAM_STYLE[method][1],
                linewidth=1.6,
                label=method_label,
            )
            for method, method_label in (("without-tnt", "Without TENT"), ("with-tnt", "With TENT"))
        ]
        fig.legend(
            handles=handles,
            frameon=False,
            fontsize=9,
            labelcolor=INK,
            ncol=2,
            loc="upper right",
            bbox_to_anchor=(0.995, 0.995),
        )
        fig.tight_layout(rect=(0, 0, 1, 0.955))
        path = out / f"stream_{file_tag}_{model}.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("../ashwin-experiments"),
        help="folder whose sub-folders are models (default: ../ashwin-experiments)",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="a model folder holding without-tnt/ and with-tnt/ (repeatable; replaces --root)",
    )
    parser.add_argument("--images", type=int, default=50000, help="images per run (to size the last batch)")
    parser.add_argument("--out", type=Path, help="output folder (default: <root>/figures)")
    parser.add_argument(
        "--smooth", type=int, default=16, help="trailing average for the stream figures, in batches (1 = none)"
    )
    parser.add_argument("--no-stream", action="store_true", help="skip the chunked accuracy / live entropy figures")
    args = parser.parse_args(argv)

    if args.model:
        model_dirs = {}
        for item in args.model:
            name, _, path = item.partition("=")
            model_dirs[name] = Path(path)
    else:
        model_dirs = discover(args.root)
    if not model_dirs:
        parser.error(f"no model folders found under {args.root}; pass --model name=path")
    out = args.out or (args.root / "figures")
    out.mkdir(parents=True, exist_ok=True)

    runs = [run for model, root in model_dirs.items() for run in load_runs(model, root, args.images)]
    print(f"{len(runs)} runs from {', '.join(f'{m} ({sum(r.model == m for r in runs)})' for m in model_dirs)}")
    write_csv(out / "runs.csv", [asdict(run) for run in runs])
    params = params_table(model_dirs)
    latency = latency_table(runs)
    for name, rows in (("adapted_params", params), ("latency", latency)):
        write_csv(out / f"{name}.csv", rows)
        write_markdown(out / f"{name}.md", rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    write_csv(out / "entropy_loss.csv", entropy_vs_loss(runs, out, plt))
    write_csv(out / "accuracy.csv", accuracy_bars(runs, out, plt))
    if not args.no_stream:
        for model, root in model_dirs.items():
            stream_grid(model, root, out, plt, args.smooth)
    print(f"figures and tables -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
