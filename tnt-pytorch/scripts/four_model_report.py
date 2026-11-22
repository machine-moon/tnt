"""Draw the four-model ImageNet-C report from the existing run summaries.

From the repository root, run: python3 tnt-pytorch/scripts/four_model_report.py
Requires Matplotlib and NumPy. Source refs can be branch names or commit hashes.
Git reads the CSVs directly, so generating figures does not switch branches.
"""

import argparse
import csv
import io
from itertools import product
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("ResNet-50", "ViT-B/16", "LeViT-256", "ConvNeXt V2-Huge")
WEATHER = {"fog": "#2469a2", "brightness": "#a36209", "snow": "#bb4d4e", "frost": "#248575"}
MARKERS = ("o", "s", "^", "D", "P")  # Severities 1–5, shared by every scatter panel.
SEEDS = (46, 67, 1101)
METHODS = {"without-tnt": 0, "source": 0, "with-tnt": 1, "tent": 1}


def load_runs(args):
    # Dimensions: model, weather, severity, seed, method, metric (accuracy %, entropy, loss).
    runs = np.full((4, 4, 5, 3, 2, 3), np.nan)
    sources = (
        (args.ashwin_ref, "ashwin-experiments/figures/runs.csv", None, "accuracy", "images", 1),
        (args.ishar_ref, "ishar-experiments/report/run_metrics.csv", "ViT-B/16", "accuracy_pct", "examples", 1),
        (args.tarek_ref, "tarek-experiments/summary.csv", "ConvNeXt V2-Huge", "accuracy", "examples", 100),
    )
    for ref, path, fixed_model, accuracy_key, count_key, scale in sources:
        source = f"{ref}:{path}"
        result = subprocess.run(["git", "show", source], cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Cannot read {source}. Check the branch refs supplied on the command line.")
        for row in csv.DictReader(io.StringIO(result.stdout)):
            model = fixed_model or {"resnet50": "ResNet-50", "levit": "LeViT-256"}[row["model"]]
            severity = int(row["severity"])
            index = (MODELS.index(model), tuple(WEATHER).index(row["corruption"]),
                     severity - 1, SEEDS.index(int(row["seed"])), METHODS[row["method"]])
            values = (scale * float(row[accuracy_key]), float(row["entropy"]), float(row["loss"]))
            if not 1 <= severity <= 5 or int(row[count_key]) != 50_000:
                raise ValueError(f"Unexpected severity or image count in {source}: {row}")
            if not np.isfinite(values).all() or not 0 <= values[0] <= 100:
                raise ValueError(f"Invalid metrics in {source}: {row}")
            if np.isfinite(runs[index]).any():
                raise ValueError(f"Duplicate run in {source}: {index}")
            runs[index] = values
    if np.isnan(runs).any():
        raise ValueError(f"Incomplete grid: found {np.isfinite(runs[..., 0]).sum()} of 480 runs.")
    return runs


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
    args = parser.parse_args()
    runs = load_runs(args)
    baseline_metrics = runs[..., 0, 1:].mean(axis=3)
    accuracy_change = (runs[..., 1, 0] - runs[..., 0, 0]).mean(axis=3)
    args.out.mkdir(parents=True, exist_ok=True)
    accuracy_table(accuracy_change, args.out)
    baseline_scatter(baseline_metrics, args.out)
    print(f"Wrote the accuracy table, heatmap and baseline scatterplot to {args.out}")


if __name__ == "__main__":
    main()
