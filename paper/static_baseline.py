#!/usr/bin/env python3
"""Static layout-prior baseline (review M3).

Predicts the per-field MEAN TRAINING BOX for every test image -- no learning.
Uses the exact split derivation from train_resnet.py (same Config seed) and the
same normalised-coordinate pipeline (ChequeDataset, augment=False), so numbers
are directly comparable to Table III.

Usage:  .venv/bin/python paper/static_baseline.py   (from the repo root)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import random_split

from cheque_det import Config, ChequeDataset, compute_iou_metrics, FIELD_NAMES
from cheque_det.dataset import load_annotations


def main():
    cfg = Config()
    ann_df = load_annotations(cfg.anno_file, cfg.anno_key)
    n_total = len(ann_df)
    n_val = max(1, int(n_total * cfg.val_ratio))
    n_test = max(1, int(n_total * cfg.test_ratio))
    n_train = n_total - n_val - n_test

    gen = torch.Generator().manual_seed(cfg.seed)
    train_idx, val_idx, test_idx = random_split(
        range(n_total), [n_train, n_val, n_test], generator=gen
    )

    ds_kw = dict(img_width=cfg.img_width, img_height=cfg.img_height)
    train_ds = ChequeDataset(ann_df.iloc[list(train_idx)], cfg.image_dir,
                             augment=False, **ds_kw)
    test_ds = ChequeDataset(ann_df.iloc[list(test_idx)], cfg.image_dir,
                            augment=False, **ds_kw)

    train_boxes = torch.stack([train_ds[i][1] for i in range(len(train_ds))])
    mean_box = train_boxes.mean(dim=0)                      # [6, 4]

    test_boxes = torch.stack([test_ds[i][1] for i in range(len(test_ds))])
    preds = mean_box.unsqueeze(0).expand_as(test_boxes).clone()

    metrics = compute_iou_metrics(preds, test_boxes, FIELD_NAMES,
                                  cfg.iou_threshold)
    print(f"\nStatic mean-box baseline  (train n={len(train_ds)}, "
          f"test n={len(test_ds)})")
    for key, val in metrics.items():
        print(f"  {key:14s} {val:.4f}" if isinstance(val, float)
              else f"  {key:14s} {val}")


if __name__ == "__main__":
    main()
