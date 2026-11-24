"""Render the numbered figures, cost tables, and downloadable four-model report packet."""

import csv
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

NAMES = ("Fog", "Brightness", "Snow", "Frost")
METHODS = ("Without TENT", "With TENT")
INK = "#193142"
SECONDARY = "#496171"
GRID = "#dce6ed"
CORRUPTION = ("#1b63a2", "#9a5700", "#ac4663", "#157c70")
MARKERS = ("o", "s", "^", "D", "P")
BASE = "#5e7285"
TENT = "#007d78"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.color": SECONDARY, "ytick.color": SECONDARY,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": .6,
    "savefig.facecolor": "white", "svg.fonttype": "none",
}
SMOOTHING_BATCHES = 16
HEATMAP_NAME = "F5-F8_accuracy_change_heatmap"


def heading(fig, title, subtitle):
    fig.text(.085, .96, title, ha="left", va="top", fontsize=18, weight="bold")
    fig.text(.085, .904, subtitle, ha="left", va="top", fontsize=9, color=SECONDARY)


def scatter_keys(fig):
    for label, handles, x, anchor in (
        ("Corruption", [Line2D([], [], marker="o", ls="", color=c, label=n)
                        for c, n in zip(CORRUPTION, NAMES)], .085, .19),
        ("Severity", [Line2D([], [], marker=mark, ls="", color=BASE, label=str(i))
                      for i, mark in enumerate(MARKERS, 1)], .57, .65),
    ):
        fig.text(x, .846, label, va="center", fontsize=8, weight="bold")
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(anchor, .846),
                   ncol=len(handles), frameon=False, handletextpad=.20,
                   columnspacing=.65, borderaxespad=0, fontsize=8)


def scatter_panel(ax, values):
    for w, color in enumerate(CORRUPTION):
        for s, marker in enumerate(MARKERS):
            ax.scatter(*values[w, s], color=color, marker=marker, s=44,
                       edgecolor="white", linewidth=.45, zorder=3)
    ax.set_xlabel("Mean predictive entropy (nats)")
    ax.set_ylabel("Mean cross-entropy loss (nats)")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.grid()
    ax.margins(.15)


def scatter_figures(models, values, figures_dir):
    packed, axs = plt.subplots(2, 2, figsize=(10, 7.5))
    heading(
        packed, "F1–F4  Predictive entropy and cross-entropy before adaptation",
        "Each point is one corruption and severity, averaged across three shuffled image orders. "
        "Axis ranges vary by model.",
    )
    packed.subplots_adjust(left=.085, right=.977, top=.752, bottom=.085, wspace=.27, hspace=.56)
    scatter_keys(packed)
    for i, model in enumerate(models):
        ax = axs.flat[i]
        scatter_panel(ax, values[i])
        points = values[i].reshape(-1, 2)
        r = np.corrcoef(points.T)[0, 1]
        ax.set_title(f"F{i + 1}  {model}", loc="left", weight="bold", fontsize=12)
        ax.set_title(f"Pearson r = {r:.3f}", loc="right", fontsize=9, color=SECONDARY)
        single, axis = plt.subplots(figsize=(9, 5.2))
        heading(single, f"F{i+1}  {model} | Entropy and loss before adaptation",
                f"Twenty corruption–severity conditions. Mean of three seeds per point.  Pearson r = {r:.3f}.")
        scatter_keys(single)
        single.subplots_adjust(left=.105, right=.97, top=.77, bottom=.14)
        scatter_panel(axis, values[i])
        save(single, figures_dir, f"F{i+1}_baseline_entropy_loss")
        plt.close(single)
    return packed


def accuracy_heatmap(models, change, images):
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 6.15))
    figure.subplots_adjust(left=.196, right=.974, top=.772, bottom=.224, wspace=.61, hspace=.58)
    heading(
        figure,
        "F5–F8  Change in top-1 accuracy with TENT",
        "With TENT minus without TENT, averaged across three shuffled image orders.",
    )
    limit = max(5, 5 * np.ceil(np.abs(change).max() / 5))
    cmap = LinearSegmentedColormap.from_list(
        "accuracy_change", ("#963f1c", "#f9f8f1", "#116866")
    )

    for weather, axis in enumerate(axes.flat):
        values = change[:, weather]
        image = axis.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="none")
        axis.set_title(f"F{weather+5}  {NAMES[weather]}", loc="left", fontsize=12,
                       weight="bold", color=CORRUPTION[weather], pad=6)
        axis.set_xticks(np.arange(5), range(1, 6))
        axis.set_yticks(np.arange(4), models)
        axis.tick_params(axis="both", length=0, pad=6, labelsize=9)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for index in np.arange(.5, 4, 1):
            axis.axvline(index, color="white", lw=1)
        for index in np.arange(.5, 3, 1):
            axis.axhline(index, color="white", lw=1)
        for model, severity in np.ndindex(values.shape):
            value = values[model, severity]
            axis.text(severity, model, f"{value:+.1f}", ha="center", va="center",
                      color="white" if abs(value) >= 22 else INK, fontsize=10,
                      weight="semibold" if abs(value) >= 22 else "normal")

    figure.supxlabel("Corruption severity", x=.575, y=.134, fontsize=10)
    color_axis = figure.add_axes([.36, .079, .43, .020])
    colorbar = figure.colorbar(image, cax=color_axis, orientation="horizontal", ticks=[-limit, 0, limit])
    colorbar.outline.set_edgecolor("#b8c8d4")
    colorbar.ax.tick_params(length=2, labelsize=8, pad=2)
    colorbar.set_label("Top-1 accuracy change (percentage points)", fontsize=8, labelpad=1)
    figure.text(.085, .016, f"{images:,} images per run.", color=SECONDARY, fontsize=8)
    return figure


def weighted_trailing(values, batch_sizes):
    end = np.arange(1, len(batch_sizes) + 1)
    start = np.maximum(0, end - SMOOTHING_BATCHES)
    numerator = np.r_[0, np.cumsum(values * batch_sizes)]
    denominator = np.r_[0, np.cumsum(batch_sizes)]
    return (numerator[end] - numerator[start]) / (denominator[end] - denominator[start])


def stream_figure(models, streams, batch_sizes, metric):
    steps = np.r_[0, np.cumsum(batch_sizes[:-1])]
    series = streams.mean(axis=2)[..., metric]
    ylabel, title = (
        ("Top-1 accuracy (%)", "F9  Chunked accuracy over the severity-5 stream")
        if metric == 0 else ("Mean predictive entropy (nats)", "F10  Live entropy over the severity-5 stream")
    )
    fig, axs = plt.subplots(4, 4, figsize=(11.8, 8), sharex=True, sharey=True)
    heading(
        fig, title, "Faint traces are batch means across three seeds. "
        f"Dark traces are trailing {SMOOTHING_BATCHES}-batch means weighted by image count.",
    )
    colors = (BASE, TENT)
    styles = ((0, (3, 2)), "-")
    key = [Line2D([], [], color=c, ls=s, label=n) for c, s, n in zip(colors, styles, METHODS)]
    fig.legend(handles=key, bbox_to_anchor=(.98, .851), loc="center right", ncol=2, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.134, right=.982, top=.79, bottom=.10, hspace=.22, wspace=.16)
    ylimit = 100 if metric == 0 else np.ceil(series.max() * 2) / 2
    yticks = range(0, 101, 25) if metric == 0 else range(0, int(ylimit) + 1)
    for m, w in np.ndindex(axs.shape):
        ax = axs[m, w]
        if m == 0:
            ax.set_title(NAMES[w], loc="left", weight="bold", fontsize=11, color=CORRUPTION[w])
        if w == 0:
            ax.annotate(models[m].replace(" V2-Huge", "\nV2-Huge"), (0, .5),
                        xycoords="axes fraction", xytext=(-33, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=9, weight="bold")
        for method, (color, style) in enumerate(zip(colors, styles)):
            values = series[m, w, method]
            ax.plot(steps, values, color=color, lw=.40, alpha=.30, rasterized=True)
            ax.plot(steps, weighted_trailing(values, batch_sizes), color=color, ls=style, lw=1.40)
        ax.set(xlim=(0, 50_000), ylim=(0, ylimit), yticks=yticks,
               xticks=[0, 10_000, 20_000, 30_000, 40_000, 50_000],
               xticklabels=["0", "10k", "20k", "30k", "40k", "50k"])
        ax.grid()
        ax.tick_params(labelsize=8)
    fig.supxlabel("Images processed before batch", y=.029, fontsize=10)
    fig.supylabel(ylabel, x=.022, fontsize=10)
    return fig


def summary_tables(models, runs, params, tables_dir):
    latencies = runs[..., 3].mean(axis=(1, 2, 3))
    accuracy = runs[..., 0].mean(axis=(1, 2, 3))
    ratio = latencies[:, 1] / latencies[:, 0]
    gain = accuracy[:, 1] - accuracy[:, 0]
    t1 = [[m, f"{n:,}", f"{total:,}", f"{100*n/total:.3f}%"]
          for m, (n, total) in zip(models, params)]
    t2 = [[m, f"{l0:.2f}", f"{l1:.2f}", f"{s:.2f}×", f"{d:+.2f}"]
          for m, (l0, l1), s, d in zip(models, latencies, ratio, gain)]
    columns = [
        ("Model", "Updated parameters", "Total parameters", "Updated share"),
        (
            "Model", "Without TENT\n(ms/image)", "With TENT\n(ms/image)",
            "Slowdown", "Mean accuracy Δ\n(percentage points)",
        ),
    ]
    for name, header, rows in zip(("T1_adapted_parameters", "T2_latency_and_accuracy"), columns, (t1, t2)):
        with (tables_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([col.replace("\n", " ") for col in header])
            writer.writerows(rows)
    fig = plt.figure(figsize=(10, 6.7))
    heading(fig, "Cost of test-time adaptation", "Parameter count, measured latency and overall top-1 accuracy change.")
    boxes = [(0.085, .52, .835, .26), (0.085, .15, .835, .26)]
    for box, labels, cells, name, widths in zip(
        boxes, columns, (t1, t2), ("T1  Parameters updated by TENT", "T2  Per-image latency and mean accuracy change"),
        ((.24, .24, .24, .19), (.24, .15, .15, .12, .23)),
    ):
        ax = fig.add_axes(box)
        ax.axis("off")
        ax.set_title(name, loc="left", fontsize=12, weight="bold", pad=8)
        tab = ax.table(cellText=cells, colLabels=labels, colWidths=widths, bbox=[0, 0, 1, 1],
                       cellLoc="right", colLoc="right")
        tab.auto_set_font_size(False)
        tab.set_fontsize(9)
        for (row, col), cell in tab.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#e4edf4" if row == 0 else ("#f1f6f9" if row % 2 else "white"))
            cell.get_text().set_color(INK)
            if row == 0:
                cell.get_text().set_weight("bold")
                cell.set_height(cell.get_height() * 1.20)
            if col == 0:
                cell.set_text_props(ha="left")
    fig.text(.085, .095, "T2 averages four corruptions, five severities and three seeds. "
             "Hardware and timing scopes differ by model.", fontsize=8, color=SECONDARY)
    fig.text(.085, .061, "Use the slowdown for the within-model comparison in each recorded setup.",
             fontsize=8, color=SECONDARY)
    return fig


def save(fig, figures_dir, name):
    fig.savefig(figures_dir / f"{name}.png", dpi=260 if name == HEATMAP_NAME else 240)
    fig.savefig(figures_dir / f"{name}.pdf", dpi=240)


def write_packet(out, models, runs, streams, params, batch_sizes, revisions):
    figures_dir = out / "Figures"
    tables_dir = out / "Tables"
    for folder in (figures_dir, tables_dir):
        folder.mkdir(parents=True, exist_ok=True)

    baseline = runs[..., 0, 1:3].mean(axis=3)
    change = (runs[..., 1, 0] - runs[..., 0, 0]).mean(axis=3)
    images = int(batch_sizes.sum())
    pdf = out / "TENT_Figures_and_Tables.pdf"
    metadata = {"Title": "TENT on ImageNet-C Weather | Figures and Tables", "Author": ""}
    with plt.rc_context(STYLE), PdfPages(pdf, metadata=metadata) as packet:
        figures = (
            ("F1-F4_baseline_entropy_loss", scatter_figures(models, baseline, figures_dir)),
            (HEATMAP_NAME, accuracy_heatmap(models, change, images)),
            ("F9_chunked_accuracy", stream_figure(models, streams, batch_sizes, 0)),
            ("F10_live_entropy", stream_figure(models, streams, batch_sizes, 1)),
            ("T1-T2_cost_of_TENT", summary_tables(models, runs, params, tables_dir)),
        )
        for name, figure in figures:
            save(figure, figures_dir, name)
            packet.savefig(figure, dpi=170)
            plt.close(figure)

    provenance = out / "Source_revisions.txt"
    provenance.write_text(
        "".join(f"{model}: {revision}\n" for model, revision in revisions.items())
        + "Seeds: 46, 67, 1101. Each run has 50,000 images in batches of up to 64.\n"
        "T2: ResNet-50, LeViT-256 and ViT-B/16 use time between batch completions, divided by the\n"
        "49,936 images in those intervals. ConvNeXt V2-Huge uses the reported run duration divided by 50,000.\n"
        "The slowdown is calculated within each model's setup.\n",
        encoding="utf-8",
    )
    individual_figures = [figures_dir / f"{name}.{extension}" for name, _ in figures for extension in ("png", "pdf")]
    scatter_panels = [
        figures_dir / f"F{number}_baseline_entropy_loss.{extension}"
        for number in range(1, 5)
        for extension in ("png", "pdf")
    ]
    tables = [tables_dir / "T1_adapted_parameters.csv", tables_dir / "T2_latency_and_accuracy.csv"]
    with ZipFile(out / "TENT_Results_Packet.zip", "w", compression=ZIP_DEFLATED) as archive:
        for file in [pdf, provenance, *individual_figures, *scatter_panels, *tables]:
            archive.write(file, file.relative_to(out))
