"""Experiment 6 (failure cases): pick images adaptation fixes, breaks, and leaves wrong, and save them as
a labelled contact sheet (Figure 3).

    python analysis/qualitative.py --data-root data --corruption fog --severity 5 \
        --source-dir outputs/levit_e2_source --adapted-dir outputs/levit_e2_tent
    # small-batch failures: --adapted-dir outputs/levit_e3_tent_bs1 --label "TENT bs1"

"Broken" (right before adaptation, wrong after) is the group the plan's failure analysis is about.
Both runs must have used the same seed, so image indices refer to the same pictures. Pass another
model's two run directories to see its groups, then compare the saved index lists across models to
find images one architecture fixes and another does not (``--save-indices`` writes them as JSON).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tnt_pytorch.data import ImageNetC  # noqa: E402

GROUPS = ("fixed", "broken", "still_wrong")
THUMB = 224
CAPTION = 3 * 13 + 6


def class_names() -> list[str]:
    from torchvision.models import ResNet50_Weights

    return list(ResNet50_Weights.IMAGENET1K_V1.meta["categories"])


def load_predictions(run_dir: Path, corruption: str, severity: int) -> dict[int, tuple[int, int]]:
    """dataset index -> (label, prediction)"""
    path = run_dir / "predictions" / f"{corruption}_s{severity}.npz"
    data = np.load(path)
    return {int(i): (int(y), int(p)) for i, y, p in zip(data["indices"], data["labels"], data["preds"])}


def split_groups(source: dict[int, tuple[int, int]], adapted: dict[int, tuple[int, int]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {"fixed": [], "broken": [], "still_wrong": [], "both_right": []}
    for index in sorted(set(source) & set(adapted)):
        label, before = source[index]
        _, after = adapted[index]
        if before != label and after == label:
            groups["fixed"].append(index)
        elif before == label and after != label:
            groups["broken"].append(index)
        elif before != label:
            groups["still_wrong"].append(index)
        else:
            groups["both_right"].append(index)
    return groups


def shorten(text: str, limit: int = 30) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def contact_sheet(
    picks: dict[str, list[int]],
    dataset: ImageNetC,
    source: dict[int, tuple[int, int]],
    adapted: dict[int, tuple[int, int]],
    names: list[str],
    label: str = "TENT",
) -> Image.Image:
    columns = max((len(v) for v in picks.values()), default=1) or 1
    rows = len(picks)
    header = 22
    sheet = Image.new("RGB", (columns * THUMB, rows * (THUMB + CAPTION + header)), (252, 252, 251))
    draw = ImageDraw.Draw(sheet)
    for row, (title, indices) in enumerate(picks.items()):
        top = row * (THUMB + CAPTION + header)
        draw.text((6, top + 5), f"{title} ({len(indices)} shown)", fill=(11, 11, 11))
        for column, index in enumerate(indices):
            tensor, _ = dataset[index]
            array = (tensor.permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            thumb = Image.fromarray(array).resize((THUMB, THUMB))
            left = column * THUMB
            sheet.paste(thumb, (left, top + header))
            true_label, before = source[index]
            after = adapted[index][1]
            lines = (
                f"true:   {shorten(names[true_label])}",
                f"source: {shorten(names[before])}",
                f"{label}: {shorten(names[after])}",
            )
            for line_number, line in enumerate(lines):
                draw.text((left + 4, top + header + THUMB + 3 + 13 * line_number), line, fill=(82, 81, 78))
    return sheet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--corruption", default="fog")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--adapted-dir", type=Path, required=True)
    parser.add_argument("--per-group", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default="TENT", help="name of the adapted method in the captions")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--save-indices", type=Path, help="write the full index lists per group as JSON")
    args = parser.parse_args()
    source = load_predictions(args.source_dir, args.corruption, args.severity)
    adapted = load_predictions(args.adapted_dir, args.corruption, args.severity)
    groups = split_groups(source, adapted)
    total = len(set(source) & set(adapted))
    print(f"{args.corruption} severity {args.severity}: {total} images in common")
    for key, indices in groups.items():
        print(f"  {key:<12}{len(indices):>7}  ({100 * len(indices) / max(1, total):.1f}%)")
    if args.save_indices:
        args.save_indices.write_text(json.dumps(groups) + "\n", encoding="utf-8")
    rng = np.random.default_rng(args.seed)
    picks = {}
    titles = {
        "fixed": f"fixed by {args.label}",
        "broken": f"broken by {args.label}",
        "still_wrong": "still wrong",
    }
    for key in GROUPS:
        title = titles[key]
        pool = groups[key]
        chosen = rng.choice(pool, size=min(args.per_group, len(pool)), replace=False).tolist() if pool else []
        picks[title] = [int(i) for i in chosen]
    dataset = ImageNetC(args.data_root, args.corruption, args.severity)
    sheet = contact_sheet(picks, dataset, source, adapted, class_names(), args.label)
    out = args.out or args.adapted_dir.parent / "figures" / f"qualitative_{args.corruption}_s{args.severity}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
