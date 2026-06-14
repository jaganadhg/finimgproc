#!/usr/bin/env python3
"""
Run the trained ResNet-50 cheque field regressor on one or more images.

Usage:
    # Single image
    .venv/bin/python3.12 predict.py --image "../300/Cheque 083654.tif"

    # Whole directory
    .venv/bin/python3.12 predict.py --image-dir ../300 --output-dir predictions/

    # Different model / threshold
    .venv/bin/python3.12 predict.py --image <path> --model-dir models/resnet_cheque
"""

import argparse
import json
import os
from glob import glob
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import torch
import torchvision.transforms.v2 as T
from PIL import Image

from cheque_det import build_model, NUM_FIELDS, ID2LABEL, FIELD_NAMES
from cheque_det.config import Config

# ── Colour per field ──────────────────────────────────────────────────────────
COLORS = {
    "date":   "#e6194b",
    "amount": "#3cb44b",
    "ifsc":   "#4363d8",
    "acno":   "#f58231",
    "sign":   "#911eb4",
    "name":   "#42d4f4",
}

_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(model_dir: str, device: torch.device) -> torch.nn.Module:
    weights_path = os.path.join(model_dir, "best_model.pth")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"No weights at {weights_path}. Run train_resnet.py first."
        )
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_image(
    model:      torch.nn.Module,
    img_path:   str,
    device:     torch.device,
    img_width:  int = 800,
    img_height: int = 400,
) -> dict:
    """Return detected fields with absolute pixel coordinates.

    Returns:
        dict with 'fields' list: [{name, box_norm, box_abs, ...}, ...]
    """
    img = Image.open(img_path).convert("RGB")
    orig_w, orig_h = img.size

    preprocess = T.Compose([
        T.Resize((img_height, img_width)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=_MEAN, std=_STD),
    ])
    img_t  = preprocess(img).unsqueeze(0).to(device)   # [1, 3, H, W]
    preds  = model(img_t)[0].cpu().numpy()              # [6, 4]  normalised

    fields = []
    for f_idx, field_name in enumerate(FIELD_NAMES):
        xmin_n, ymin_n, xmax_n, ymax_n = preds[f_idx].tolist()
        fields.append({
            "field":    field_name,
            "box_norm": [round(v, 4) for v in [xmin_n, ymin_n, xmax_n, ymax_n]],
            "box_abs":  [
                round(xmin_n * orig_w),
                round(ymin_n * orig_h),
                round(xmax_n * orig_w),
                round(ymax_n * orig_h),
            ],
        })

    return {"image_path": img_path, "orig_size": [orig_w, orig_h], "fields": fields}


def visualise(result: dict, save_path: str | None = None) -> None:
    img = Image.open(result["image_path"]).convert("RGB")
    fig, ax = plt.subplots(1, figsize=(16, 8))
    ax.imshow(img)
    ax.axis("off")

    legend_patches = []
    for field_info in result["fields"]:
        name  = field_info["field"]
        x1, y1, x2, y2 = field_info["box_abs"]
        color = COLORS.get(name, "#ffffff")
        rect  = mpatches.FancyBboxPatch(
            (x1, y1), x2 - x1, y2 - y1,
            boxstyle="square,pad=0", linewidth=2,
            edgecolor=color, facecolor="none",
        )
        ax.add_patch(rect)
        ax.text(
            x1, max(y1 - 4, 0), name,
            color=color, fontsize=9, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.4, pad=1, boxstyle="round"),
        )
        legend_patches.append(mpatches.Patch(color=color, label=name))

    ax.legend(handles=legend_patches, loc="upper right", fontsize=9)
    ax.set_title(Path(result["image_path"]).name, fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  saved → {save_path}")
    else:
        plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cheque field detection – inference")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image",     type=str)
    g.add_argument("--image-dir", type=str)
    p.add_argument("--model-dir",  type=str, default="models/resnet_cheque")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def main():
    args   = parse_args()
    cfg    = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.model_dir} …")
    model = load_model(args.model_dir, device)

    if args.image:
        image_paths = [args.image]
    else:
        image_paths = sorted(
            glob(os.path.join(args.image_dir, "*.tif")) +
            glob(os.path.join(args.image_dir, "*.jpg")) +
            glob(os.path.join(args.image_dir, "*.png"))
        )
        print(f"Found {len(image_paths)} images in {args.image_dir}")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)

    all_results = []
    for img_path in image_paths:
        result = predict_image(
            model, img_path, device,
            img_width=cfg.img_width, img_height=cfg.img_height,
        )
        all_results.append(result)

        field_summary = {f["field"]: f["box_abs"] for f in result["fields"]}
        print(f"{Path(img_path).name}")
        for name, box in field_summary.items():
            print(f"  {name:<8s}  {box}")

        if args.output_dir:
            stem     = Path(img_path).stem
            out_path = os.path.join(args.output_dir, f"{stem}_pred.png")
            visualise(result, save_path=out_path)

    if args.output_dir:
        json_path = os.path.join(args.output_dir, "predictions.json")
        with open(json_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSummary → {json_path}")


if __name__ == "__main__":
    main()
