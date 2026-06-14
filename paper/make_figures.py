#!/usr/bin/env python3
"""
Generate the figures for the arXiv paper.

Fig 1  fig1_field_layout.png   – synthetic cheque with the 6 annotated boxes
Fig 2  fig2_pipeline.png       – cut-paste pipeline: canvas / source+boxes / composite
                                 (source panel uses a real IDRBT cheque — see
                                 PAPER_PLAN.md redistribution note)

Usage:  .venv/bin/python paper/make_figures.py
Run from the repo root (finimgproc/).
"""

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd
from PIL import Image

FIELDS = ["date", "amount", "ifsc", "acno", "sign", "name"]
COLORS = {
    "date":   "tab:red",
    "amount": "tab:blue",
    "ifsc":   "tab:green",
    "acno":   "tab:orange",
    "sign":   "tab:purple",
    "name":   "tab:brown",
}

DPI     = 150   # arXiv-friendly: keeps each figure a few hundred KB
QUALITY = 90    # JPEG quality — cheque scans are photographic content

PARQUET    = "hf_cheque_synthetic/data/train-00000-of-00001.parquet"
PROVENANCE = "hf_cheque_synthetic/provenance.csv"
CANVAS_DIR = "../cutpastem/mask_bn"
REAL_DIR   = "../300"
OUT_DIR    = "paper/figures"


def save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, dpi=DPI, bbox_inches="tight",
                pil_kwargs={"quality": QUALITY, "optimize": True})
    plt.close(fig)
    return out


def draw_boxes(ax, row, lw=2.5, label=True):
    for f in FIELDS:
        bb = row[f]
        x0, y0, x1, y1 = bb["xmin"], bb["ymin"], bb["xmax"], bb["ymax"]
        ax.add_patch(mpatches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor=COLORS[f], linewidth=lw,
        ))
        if label:
            ax.text(x0, y0 - 8, f, color=COLORS[f], fontsize=11,
                    fontweight="bold", va="bottom",
                    bbox=dict(facecolor="white", alpha=0.7, pad=1, edgecolor="none"))


def fig1(df):
    """Annotated field layout on one synthetic cheque."""
    row = df[df.image_id == "canara_syn_0001"]
    row = (row.iloc[0] if len(row) else df[df.bank == "canara"].iloc[0])

    img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.imshow(img)
    draw_boxes(ax, row)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    out = save(fig, "fig1_field_layout.jpg")
    print(f"Fig 1 → {out}   ({row.image_id})")


def fig2(df, prov):
    """Cut-paste pipeline: canvas / source with boxes / composite."""
    # Pick a composite whose source cheque sits in the real TRAIN split
    # (don't showcase a test cheque) and whose source TIFF exists.
    cands = prov[(prov.split == "train") & (prov.source_in_real_split == "train")]
    pick = None
    for _, p in cands[cands.image_id.str.startswith("canara")].iterrows():
        if os.path.exists(os.path.join(REAL_DIR, p.source_filename)):
            pick = p
            break
    assert pick is not None, "no canara train composite with existing source TIFF"

    row = df[df.image_id == pick.image_id].iloc[0]
    canvas = Image.open(os.path.join(CANVAS_DIR, "canara_mask.tiff")).convert("RGB")
    source = Image.open(os.path.join(REAL_DIR, pick.source_filename)).convert("RGB")
    comp   = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")

    fig, axes = plt.subplots(3, 1, figsize=(8, 10.5))
    panels = [
        (canvas, "(a) Content-erased bank canvas template", False),
        (source, "(b) Source cheque with field annotations", True),
        (comp,   "(c) Composite: fields pasted at identical coordinates", True),
    ]
    for ax, (img, title, boxes) in zip(axes, panels):
        ax.imshow(img)
        if boxes:
            draw_boxes(ax, row, lw=2.0, label=False)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.tight_layout(pad=0.6)
    out = save(fig, "fig2_pipeline.jpg")
    print(f"Fig 2 → {out}   ({pick.image_id} ← {pick.source_filename})")


def fig3():
    """Qualitative v4 predictions vs ground truth on the synthetic test split.

    Real test images cannot appear in the paper (IDRBT redistribution terms),
    so the synthetic held-out split is used for visualisation.  Picks the best
    and worst image by mean IoU over the 6 fields.
    """
    import numpy as np
    import torch
    from cheque_det import build_model, compute_iou_metrics, FIELD_NAMES
    from cheque_det.dataset import SyntheticChequeDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(
        "models/resnet_cheque_v4_synth/best_model.pth", map_location=device))
    model.eval()

    test_pq = "hf_cheque_synthetic/data/test-00000-of-00001.parquet"
    ds = SyntheticChequeDataset(test_pq, augment=False)

    mious, preds_all, gts_all = [], [], []
    with torch.no_grad():
        for i in range(len(ds)):
            img_t, gt = ds[i]
            pred = model(img_t.unsqueeze(0).to(device))[0].cpu()
            m = compute_iou_metrics(pred.unsqueeze(0), gt.unsqueeze(0),
                                    FIELD_NAMES, 0.5)
            mious.append(m["mean_IoU"])
            preds_all.append(pred.numpy())
            gts_all.append(gt.numpy())

    order = np.argsort(mious)
    picks = [(order[-1], "(a) Best case"), (order[0], "(b) Worst case")]

    fig, axes = plt.subplots(2, 1, figsize=(8, 7.2))
    for ax, (idx, title) in zip(axes, picks):
        row = ds.ann.iloc[idx]
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        W, H = img.size
        ax.imshow(img)
        for f_idx, f in enumerate(FIELDS):
            for boxes, style in ((gts_all[idx], "--"), (preds_all[idx], "-")):
                x0, y0, x1, y1 = boxes[f_idx]
                ax.add_patch(mpatches.Rectangle(
                    (x0 * W, y0 * H), (x1 - x0) * W, (y1 - y0) * H,
                    fill=False, edgecolor=COLORS[f], linewidth=2.0,
                    linestyle=style,
                ))
        ax.set_title(f"{title} — mean IoU {mious[idx]:.3f}  ({row.image_id})",
                     fontsize=12)
        ax.axis("off")
    fig.suptitle("Prediction (solid) vs ground truth (dashed)", fontsize=12)
    fig.tight_layout(pad=0.6, rect=(0, 0, 1, 0.97))
    out = save(fig, "fig3_qualitative.jpg")
    print(f"Fig 3 → {out}   (test mIoU over 30 synthetic: {np.mean(mious):.4f})")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_parquet(PARQUET)
    prov = pd.read_csv(PROVENANCE)
    fig1(df)
    fig2(df, prov)
    fig3()


if __name__ == "__main__":
    main()
