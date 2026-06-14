#!/usr/bin/env python3
"""
Train Faster R-CNN on the IDRBT cheque field-detection dataset.

Usage (from project root):
    .venv/bin/python3.12 train_frcnn.py [--epochs N] [--lr LR] [--batch-size B]

Outputs (in models/frcnn_cheque/):
    best_model.pth   – weights of the epoch with highest val mAP@0.5
    loss_curve.png   – train / val loss per epoch
    map_curve.png    – val mAP@0.5 per epoch
    metrics.json     – final evaluation results on the test split
"""

import argparse
import json
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from cheque_det import (
    Config, ChequeDataset, build_model, compute_map,
    train_one_epoch, evaluate, ID2LABEL, NUM_CLASSES,
)
from cheque_det.dataset import collate_fn, load_annotations
from cheque_det.trainer import compute_val_loss


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Faster R-CNN on cheque images")
    p.add_argument("--epochs",     type=int,   default=None)
    p.add_argument("--lr",         type=float, default=None)
    p.add_argument("--batch-size", type=int,   default=None)
    p.add_argument("--image-dir",  type=str,   default=None)
    p.add_argument("--anno-file",  type=str,   default=None)
    p.add_argument("--save-dir",   type=str,   default=None)
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = Config()

    # Override defaults with any CLI args
    if args.epochs     is not None: cfg.num_epochs  = args.epochs
    if args.lr         is not None: cfg.lr          = args.lr
    if args.batch_size is not None: cfg.batch_size  = args.batch_size
    if args.image_dir  is not None: cfg.image_dir   = args.image_dir
    if args.anno_file  is not None: cfg.anno_file   = args.anno_file
    if args.save_dir   is not None: cfg.save_dir    = args.save_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(f"torch   : {torch.__version__}")
    print(f"device  : {device}")
    print(f"config  : {cfg}")
    print()

    # ── Data ──────────────────────────────────────────────────────────────────
    ann_df = load_annotations(cfg.anno_file, cfg.anno_key)
    n_total = len(ann_df)
    n_val   = max(1, int(n_total * cfg.val_ratio))
    n_test  = max(1, int(n_total * cfg.test_ratio))
    n_train = n_total - n_val - n_test

    print(f"Dataset  : {n_total} images  →  train={n_train}  val={n_val}  test={n_test}")

    # Index-based splits (reproducible)
    gen = torch.Generator().manual_seed(cfg.seed)
    train_idx, val_idx, test_idx = random_split(
        range(n_total), [n_train, n_val, n_test], generator=gen
    )
    train_idx = list(train_idx)
    val_idx   = list(val_idx)
    test_idx  = list(test_idx)

    train_ds = ChequeDataset(ann_df.iloc[train_idx], cfg.image_dir, augment=True)
    val_ds   = ChequeDataset(ann_df.iloc[val_idx],   cfg.image_dir, augment=False)
    test_ds  = ChequeDataset(ann_df.iloc[test_idx],  cfg.image_dir, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        test_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn,
    )

    # Quick sanity-check on one sample
    img_sample, tgt_sample = train_ds[0]
    print(f"Sample   : image={tuple(img_sample.shape)}  boxes={tgt_sample['boxes'].shape}")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(num_classes=NUM_CLASSES, pretrained=True)
    model.to(device)

    params_info = {
        "total":     sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    print(f"Model    : Faster R-CNN ResNet-50-FPN-v2  "
          f"({params_info['trainable']:,} / {params_info['total']:,} trainable params)")
    print()

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg.lr_step_size, gamma=cfg.lr_gamma,
    )

    os.makedirs(cfg.save_dir, exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────────────
    train_losses, val_losses, val_maps = [], [], []
    best_map  = -1.0
    best_path = os.path.join(cfg.save_dir, "best_model.pth")

    for epoch in range(1, cfg.num_epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        val_loss   = compute_val_loss(model, val_loader, device, epoch)
        scheduler.step()

        # mAP on val set
        preds, targets = evaluate(model, val_loader, device, epoch)
        map_results    = compute_map(
            preds, targets,
            num_classes=NUM_CLASSES,
            iou_threshold=cfg.iou_threshold,
            id2label=ID2LABEL,
        )
        val_map = map_results["mAP"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_maps.append(val_map)

        print(
            f"[{epoch:03d}/{cfg.num_epochs}]  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  "
            f"val_mAP@0.5={val_map:.4f}  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        if val_map >= best_map:
            best_map = val_map
            torch.save(model.state_dict(), best_path)
            print(f"           ↳ new best  ({best_map:.4f})  saved to {best_path}")

    print(f"\nTraining complete.  Best val mAP@0.5 = {best_map:.4f}")

    # ── Loss & mAP curves ─────────────────────────────────────────────────────
    epochs = range(1, cfg.num_epochs + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, train_losses, label="train")
    axes[0].plot(epochs, val_losses,   label="val")
    axes[0].set(xlabel="Epoch", ylabel="Loss", title="Training & Validation Loss")
    axes[0].legend()

    axes[1].plot(epochs, val_maps, marker="o", color="green")
    axes[1].set(xlabel="Epoch", ylabel="mAP@0.5", title="Validation mAP@0.5")
    axes[1].set_ylim(0, 1.05)

    plt.tight_layout()
    curves_path = os.path.join(cfg.save_dir, "training_curves.png")
    plt.savefig(curves_path)
    print(f"Training curves  →  {curves_path}")

    # ── Test-set evaluation ───────────────────────────────────────────────────
    print("\nLoading best model for test evaluation …")
    model.load_state_dict(torch.load(best_path, map_location=device))

    test_preds, test_targets = evaluate(model, test_loader, device)
    test_metrics = compute_map(
        test_preds, test_targets,
        num_classes=NUM_CLASSES,
        iou_threshold=cfg.iou_threshold,
        id2label=ID2LABEL,
    )
    test_metrics["best_val_mAP"] = best_map
    test_metrics["num_epochs"]   = cfg.num_epochs

    metrics_path = os.path.join(cfg.save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)

    print("\n── Test metrics ──────────────────────────────────────")
    for k, v in test_metrics.items():
        print(f"  {k:<20s}  {v}")
    print(f"\nMetrics saved to {metrics_path}")

    # ── Save final config ─────────────────────────────────────────────────────
    cfg_path = os.path.join(cfg.save_dir, "config.json")
    with open(cfg_path, "w") as f:
        import dataclasses
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    print(f"Config saved to  {cfg_path}")


if __name__ == "__main__":
    main()
