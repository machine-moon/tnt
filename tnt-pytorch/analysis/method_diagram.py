"""Method figure for the report: TENT's online loop, and what it can adapt in BatchNorm and LayerNorm models.

    uv run --no-sync --with matplotlib python analysis/method_diagram.py [--out outputs/figures]

Writes ``tent_method.png`` and ``tent_method.pdf``. It draws no results, so it needs no runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from plots import GRID, INK, INK_2, SERIES, SURFACE, style  # noqa: E402

UPDATE = SERIES[1]  # the gradient path
FIXED = "#f1f0ec"  # frozen parts of the model


def box(ax, x, y, w, h, title, body="", fill=SURFACE, edge=GRID, title_color=INK, lw=1.2):
    ax.add_patch(
        FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=lw, zorder=2)
    )
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=9.5, color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=8, color=INK_2, zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=9.5, color=title_color, zorder=3)


def arrow(ax, start, end, color=INK_2, dashed=False, rad=0.0, lw=1.3):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=11,
            color=color,
            lw=lw,
            linestyle=(0, (4, 3)) if dashed else "-",
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def draw(out: Path) -> None:
    style()
    fig, ax = plt.subplots(figsize=(10.0, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    # --- top: the online loop for one test batch -------------------------------------------------------------
    ax.text(0.05, 5.0, "TENT, for each incoming test batch", fontsize=10.5, color=INK, va="center")
    box(ax, 0.1, 3.35, 1.6, 1.05, "Test batch $x_t$", "corrupted images,\nno labels")
    # the model: frozen weights with normalization layers inside
    box(ax, 2.2, 2.95, 3.0, 1.85, "", fill=FIXED)
    ax.text(3.7, 4.55, "Pretrained model (weights frozen)", ha="center", fontsize=9.5, color=INK)
    box(
        ax,
        2.45,
        3.1,
        2.5,
        1.15,
        "Normalization layers",
        "normalize the features\nadapted: scale $\\gamma$, shift $\\beta$",
        edge=UPDATE,
        lw=1.6,
    )
    box(ax, 5.7, 3.35, 1.4, 1.05, "Softmax", "probabilities $p$")
    box(ax, 7.6, 3.9, 2.25, 0.85, "1. Prediction", "recorded before the update")
    box(ax, 7.6, 2.75, 2.25, 0.85, "2. Entropy loss", "$H(p)=-\\sum_c p_c \\log p_c$", edge=UPDATE)
    arrow(ax, (1.7, 3.87), (2.2, 3.87))
    arrow(ax, (5.2, 3.87), (5.7, 3.87))
    arrow(ax, (7.1, 4.0), (7.6, 4.3))
    arrow(ax, (7.1, 3.7), (7.6, 3.2))
    arrow(ax, (8.7, 2.75), (3.7, 2.95), color=UPDATE, dashed=True, rad=-0.25, lw=1.6)
    ax.text(
        6.2,
        2.55,
        "3. Backpropagate $H$ and take one SGD step on $\\gamma$ and $\\beta$ only, then the next batch",
        ha="center",
        va="center",
        fontsize=8.5,
        color=INK,
        bbox={"boxstyle": "round,pad=0.25", "fc": SURFACE, "ec": "none"},
        zorder=4,
    )

    # --- bottom: what this means for each kind of normalization ------------------------------------------------
    ax.plot([0.1, 9.9], [1.75, 1.75], color=GRID, lw=1.0)
    box(
        ax,
        0.1,
        0.1,
        4.75,
        1.45,
        "BatchNorm models: ResNet-50, LeViT-256",
        "statistics are computed over the test batch, so both parts apply:\n"
        "Norm (new statistics) and TENT's update of $\\gamma$, $\\beta$",
    )
    box(
        ax,
        5.15,
        0.1,
        4.75,
        1.45,
        "LayerNorm models: ViT-B/16, ConvNeXt-Large",
        "statistics are computed per image, so there are no batch statistics:\n"
        "Norm = no adaptation, and only TENT's update of $\\gamma$, $\\beta$ applies",
    )

    out.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(out / f"tent_method.{suffix}", dpi=200, bbox_inches="tight")
        print(f"saved {out / f'tent_method.{suffix}'}")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs") / "figures")
    draw(parser.parse_args().out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
