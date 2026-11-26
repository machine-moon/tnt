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
INK = "#222222"
SECONDARY = "#505050"
CORRUPTION = ("#33658a", "#ab620a", "#975073", "#2c7969")
MARKERS = ("o", "s", "^", "D", "P")
BASE = "#474747"
TENT = "#215c89"
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 11,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#747474",
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6,
    "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.axisbelow": True, "grid.color": "#dedede", "grid.linewidth": .45,
    "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
}
SMOOTHING_BATCHES = 16
HEATMAP_NAME = "F5-F8_accuracy_change_heatmap"


def scatter_keys(fig):
    # A line swatch identifies a colour without implying a severity.
    weather = [Line2D([], [], color=c, lw=3, label=n) for c, n in zip(CORRUPTION, NAMES)]
    severity = [Line2D([], [], color=BASE, marker=m, ls="", markersize=5, label=str(i))
                for i, m in enumerate(MARKERS, 1)]
    for x, handles, title in ((.25, weather, "Corruption"), (.75, severity, "Severity")):
        fig.legend(handles=handles, title=title, loc="upper center", bbox_to_anchor=(x, .915),
                   ncol=len(handles), frameon=False, fontsize=10, title_fontsize=10,
                   handlelength=1, handletextpad=.4, columnspacing=.9, borderaxespad=0)


def scatter_panel(ax, values):
    for w, color in enumerate(CORRUPTION):
        for s, marker in enumerate(MARKERS):
            ax.scatter(*values[w, s], color=color, marker=marker, s=38,
                       edgecolor="white", linewidth=.45, zorder=3)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y")
    ax.margins(.10)


def scatter_figures(models, values, figures_dir):
    packed, axs = plt.subplots(2, 2, figsize=(8.4, 6.5))
    packed.suptitle("F1–F4. Predictive entropy and cross-entropy loss before adaptation", fontsize=16, y=.98)
    packed.subplots_adjust(left=.10, right=.97, top=.765, bottom=.15, wspace=.22, hspace=.50)
    packed.supxlabel("Mean predictive entropy (nats)", y=.078, fontsize=11)
    packed.supylabel("Mean cross-entropy loss (nats)", x=.02, y=.455, fontsize=11)
    note = "Each point averages three image orders for one corruption and severity."
    packed.text(.5, .024, note + " Axis ranges vary by model.", ha="center", fontsize=9)
    scatter_keys(packed)
    for i, model in enumerate(models):
        title = f"F{i + 1}. {model}"
        ax = axs.flat[i]
        scatter_panel(ax, values[i])
        r = np.corrcoef(values[i].reshape(-1, 2).T)[0, 1]
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_title(f"$r = {r:.3f}$", loc="right", fontsize=10)
        single, axis = plt.subplots(figsize=(7.2, 5.1))
        single.suptitle(f"{title}: Baseline entropy and loss", fontsize=15, y=.98)
        scatter_keys(single)
        single.subplots_adjust(left=.12, right=.96, top=.74, bottom=.19)
        scatter_panel(axis, values[i])
        axis.set(xlabel="Mean predictive entropy (nats)", ylabel="Mean cross-entropy loss (nats)")
        axis.set_title(f"Pearson $r = {r:.3f}$", loc="right", fontsize=10)
        single.text(.5, .035, note, ha="center", fontsize=9)
        save(single, figures_dir, f"F{i+1}_baseline_entropy_loss")
        plt.close(single)
    return packed


def accuracy_heatmap(models, change, images):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 5.4), sharex=True, sharey=True)
    fig.suptitle("F5–F8. Change in top-1 accuracy with TENT", fontsize=16, y=.98)
    left, right = .13, .985
    grid_center = (left + right) / 2
    fig.subplots_adjust(left=left, right=right, top=.85, bottom=.275, wspace=.085, hspace=.37)
    limit = max(5, 5 * np.ceil(np.abs(change).max() / 5))
    cmap = LinearSegmentedColormap.from_list("accuracy_change", ("#97442c", "#fbfaf7", "#285f86"))
    for w, ax in enumerate(axes.flat):
        values = change[:, w]
        im = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto", interpolation="none")
        ax.set_title(f"F{w+5}. {NAMES[w]}", loc="left", fontsize=12)
        ax.set_xticks(range(5), range(1, 6))
        ax.set_yticks(range(4), models)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        for m, s in np.ndindex(values.shape):
            value = values[m, s]
            ax.text(s, m, f"{value:+.1f}", ha="center", va="center", fontsize=11,
                    color="white" if abs(value) > .70 * limit else INK)
    fig.text(grid_center, .193, "Corruption severity", ha="center")
    bar_width = .39
    bar = fig.colorbar(im, cax=fig.add_axes([grid_center - bar_width / 2, .115, bar_width, .020]),
                       orientation="horizontal", ticks=np.linspace(-limit, limit, 5))
    bar.outline.set_linewidth(.4)
    bar.ax.tick_params(labelsize=9)
    fig.text(.5, .022, f"TENT minus baseline (percentage points). Mean of three image orders, {images:,} images per run.",
             ha="center", fontsize=9)
    return fig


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
        ("Top-1 accuracy (%)", "F9. Chunked accuracy over the severity-5 stream")
        if metric == 0 else ("Mean predictive entropy (nats)", "F10. Live entropy over the severity-5 stream")
    )
    fig, axs = plt.subplots(4, 4, figsize=(10, 6.75), sharex=True, sharey=True)
    fig.suptitle(title, fontsize=16, y=.985)
    colors = (BASE, TENT)
    styles = ((0, (4, 2)), "-")
    key = [Line2D([], [], color=c, ls=s, lw=1.5, label=n) for c, s, n in zip(colors, styles, METHODS)]
    fig.legend(handles=key, bbox_to_anchor=(.5, .935), loc="upper center", ncol=2, frameon=False,
               fontsize=10, borderaxespad=0)
    fig.subplots_adjust(left=.16, right=.98, top=.83, bottom=.16, hspace=.26, wspace=.13)
    ylimit = 100 if metric == 0 else np.ceil(series.max() * 2) / 2
    yticks = (0, 50, 100) if metric == 0 else range(0, int(ylimit) + 1)
    for m, w in np.ndindex(axs.shape):
        ax = axs[m, w]
        if m == 0:
            ax.set_title(NAMES[w], fontsize=12)
        if w == 0:
            ax.annotate(models[m].replace(" V2-Huge", "\nV2-Huge"), (0, .5),
                        xycoords="axes fraction", xytext=(-26, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=10)
        for method, (color, style) in enumerate(zip(colors, styles)):
            values = series[m, w, method]
            ax.plot(steps, values, color=color, lw=.35, alpha=.23, rasterized=True)
            ax.plot(steps, weighted_trailing(values, batch_sizes), color=color, ls=style, lw=1.25)
        ax.set(xlim=(0, batch_sizes.sum()), ylim=(0, ylimit), yticks=yticks,
               xticks=[0, 25_000, 50_000], xticklabels=["0", "25k", "50k"])
        ax.grid(axis="y")
        ax.tick_params(labelsize=9)
    fig.supxlabel("Images processed", x=.57, y=.082, fontsize=11)
    fig.supylabel(ylabel, x=.014, y=.49, fontsize=11)
    fig.text(.5, .023, f"Light lines show batch means across three seeds. Dark lines show image-weighted "
             f"means over the last {SMOOTHING_BATCHES} batches.", ha="center", fontsize=9)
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
    fig = plt.figure(figsize=(8.5, 5.8))
    fig.suptitle("T1–T2. Cost of test-time adaptation", fontsize=16, y=.98)
    boxes = [(.04, .57, .92, .27), (.04, .16, .92, .30)]
    for box, labels, cells, name, widths in zip(
        boxes, columns, (t1, t2), ("T1. Parameters updated by TENT", "T2. Per-image latency and mean top-1 accuracy change"),
        ((.26, .25, .26, .23), (.25, .18, .18, .14, .25)),
    ):
        ax = fig.add_axes(box)
        ax.axis("off")
        ax.set_title(name, loc="left", fontsize=14, pad=9)
        tab = ax.table(cellText=cells, colLabels=labels, colWidths=widths, bbox=[0, 0, 1, 1],
                       cellLoc="right", colLoc="right")
        tab.auto_set_font_size(False)
        tab.set_fontsize(11)
        for (row, col), cell in tab.get_celld().items():
            cell.visible_edges = "TB" if row == 0 else ("B" if row == len(cells) else "")
            cell.set_edgecolor(SECONDARY)
            cell.set_linewidth(.65)
            if row == 0:
                cell.set_height(cell.get_height() * 1.60)
            if col == 0:
                cell.set_text_props(ha="left")
    fig.text(.04, .082, "T2 averages four corruptions, five severities and three seeds.", fontsize=10)
    fig.text(.04, .046, "Hardware and timing methods differ across models. Slowdown compares runs within each model.",
             fontsize=10)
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
