"""Q1 failure-case figure: Grad-CAM heatmaps before and after COME for fixed / broken / still-wrong images.

    python analysis/gradcam.py --data-root data --corruption fog --severity 5 \\
        --source-dir outputs/levit_i1_source --adapted-dir outputs/levit_i1_come

Both runs must have used the same seed (so dataset indices refer to the same pictures). The adapted
model is the pretrained model with the normalization state saved by the adapted run at the end of the
split (``adapted_state/<corruption>_s<severity>_loop0.pt``), evaluated one image at a time in eval mode:

* γ/β are the adapted values;
* BatchNorm statistics are the adapted run's own when it used ``bn_stats=ema`` or ``source``; with the
  default ``batch`` statistics there is nothing to save (they belong to each batch), so the training
  statistics are used — an approximation, say so in the caption.

Each row shows the image, the no-adaptation heatmap and the adapted heatmap for the class each model
predicted. Grad-CAM is an illustration, not proof; LeViT's last stage is only a 4x4 grid.
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from qualitative import class_names, load_predictions, shorten, split_groups

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tnt_pytorch.data import ImageNetC  # noqa: E402
from tnt_pytorch.evaluate import split_dataset  # noqa: E402
from tnt_pytorch.experiments import load_experiment  # noqa: E402
from tnt_pytorch.gradcam import default_layer, grad_cam  # noqa: E402
from tnt_pytorch.models import build_model  # noqa: E402

THUMB = 160
CAPTION = 2 * 13 + 6
HEADER = 22


def overlay(image: np.ndarray, heat: np.ndarray) -> Image.Image:
    """Blend a [0, 1] heatmap onto an RGB uint8 image as a warm tint (opacity follows the heat)."""
    base = image.astype(np.float32)
    tint = np.stack([255 * heat, 120 * heat, 40 * np.ones_like(heat)], axis=-1)
    alpha = (0.65 * heat)[..., None]
    return Image.fromarray((base * (1 - alpha) + tint * alpha).clip(0, 255).astype(np.uint8))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--corruption", default="fog")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--adapted-dir", type=Path, required=True)
    parser.add_argument("--layer", help="target layer (default: the model family's last spatial stage)")
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    split = f"{args.corruption}_s{args.severity}_loop0"
    state_path = args.adapted_dir / "adapted_state" / f"{split}.pt"
    if not state_path.is_file():
        raise SystemExit(f"{state_path} not found: run the adapted experiment with experiment.save_adapted_state=true")
    config, exp = load_experiment(args.adapted_dir / "config.yaml")
    config.data.root = args.data_root
    device = torch.device(args.device)
    model, spec = build_model(config.model)
    source = model.to(device).eval()
    adapted = copy.deepcopy(source)
    missing, unexpected = adapted.load_state_dict(torch.load(state_path, weights_only=True), strict=False)
    if unexpected:
        raise SystemExit(f"adapted state has keys the model does not: {unexpected[:5]}")
    adapted.eval()
    layer = args.layer or default_layer(spec.name.split(".")[0])
    approx = exp.bn_stats == "batch" and any(key.endswith("running_mean") for key in missing)

    predictions_source = load_predictions(args.source_dir, args.corruption, args.severity)
    predictions_adapted = load_predictions(args.adapted_dir, args.corruption, args.severity)
    groups = split_groups(predictions_source, predictions_adapted)
    rng = np.random.default_rng(args.seed)
    titles = {"fixed": "fixed by COME", "broken": "broken by COME", "still_wrong": "still wrong"}
    picks: dict[str, list[int]] = {}
    for key, title in titles.items():
        pool = groups[key]
        chosen = rng.choice(pool, size=min(args.per_group, len(pool)), replace=False) if pool else []
        picks[title] = [int(i) for i in chosen]
    model_input = split_dataset(config, spec, args.corruption, args.severity).dataset  # preprocessed, by dataset index
    display = ImageNetC(args.data_root, args.corruption, args.severity)  # raw pixels for the picture
    names = class_names()

    columns = 3 * max(1, max(len(v) for v in picks.values()))
    sheet = Image.new("RGB", (columns * THUMB, len(picks) * (THUMB + CAPTION + HEADER)), (252, 252, 251))
    draw = ImageDraw.Draw(sheet)
    for row, (title, indices) in enumerate(picks.items()):
        top = row * (THUMB + CAPTION + HEADER)
        draw.text((6, top + 5), f"{title}: image | no adaptation | COME ({layer})", fill=(11, 11, 11))
        for slot, index in enumerate(indices):
            x = model_input[index][0].unsqueeze(0).to(device)
            raw = (display[index][0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
            raw = np.asarray(Image.fromarray(raw).resize((THUMB, THUMB)))
            label = predictions_source[index][0]
            tiles = [Image.fromarray(raw)]
            captions = [f"true: {shorten(names[label], 22)}"]
            for net, tag in ((source, "src"), (adapted, "COME")):
                cam, logits = grad_cam(net, x, layer, logits_fn=spec.logits_fn)
                heat = np.asarray(Image.fromarray((cam[0].cpu().numpy() * 255).astype(np.uint8)).resize((THUMB, THUMB)))
                tiles.append(overlay(raw, heat / 255.0))
                captions.append(f"{tag}: {shorten(names[int(logits.argmax())], 20)}")
            for k, (tile, caption) in enumerate(zip(tiles, captions)):
                left = (3 * slot + k) * THUMB
                sheet.paste(tile, (left, top + HEADER))
                draw.text((left + 4, top + HEADER + THUMB + 4), caption, fill=(82, 81, 78))
    out = args.out or args.adapted_dir.parent / "figures" / f"gradcam_{args.adapted_dir.name}_{split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"saved {out}")
    if approx:
        print("note: the adapted run used batch statistics; heatmaps use training statistics with adapted γ/β")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
