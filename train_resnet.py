#!/usr/bin/env python3
"""
Train the ResNet-50 cheque field regressor on the IDRBT dataset.

Strategy (two-phase fine-tuning):
  Phase 1 (warm-up)  : backbone frozen → only regression head is trained.
                        Fast convergence; avoids corrupting pretrained features
                        with a large LR before the head is stable.
  Phase 2 (fine-tune): all layers unfrozen → end-to-end training with a
                        smaller LR (LR / 10).

Usage (from project root):
    .venv/bin/python3.12 train_resnet.py
    .venv/bin/python3.12 train_resnet.py --epochs 60 --warmup-epochs 15

Outputs (in models/resnet_cheque/):
    best_model.pth     – weights with best val mean_IoU
    training_curves.png
    metrics.json
"""

import argparse
import dataclasses
import json
import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, random_split

from cheque_det import (
    Config, ChequeDataset, build_model,
    compute_iou_metrics, train_one_epoch, evaluate,
    FIELD_NAMES, ID2LABEL, NUM_FIELDS,
)
from cheque_det.dataset import SyntheticChequeDataset, collate_fn, load_annotations
from cheque_det.model   import count_parameters


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ResNet cheque field regressor")
    p.add_argument("--epochs",        type=int,   default=None)
    p.add_argument("--warmup-epochs", type=int,   default=15,
                   help="Epochs with backbone frozen (phase 1). 0 = skip warm-up.")
    p.add_argument("--lr",            type=float, default=None)
    p.add_argument("--batch-size",    type=int,   default=None)
    p.add_argument("--image-dir",     type=str,   default=None)
    p.add_argument("--anno-file",     type=str,   default=None)
    p.add_argument("--save-dir",      type=str,   default=None)
    p.add_argument("--no-pretrained", action="store_true",
                   help="Skip ImageNet initialisation (not recommended)")
    p.add_argument("--synthetic-train", type=str, default=None,
                   help="Path to a synthetic train Parquet file; its images are "
                        "concatenated with the real training set")
    p.add_argument("--synthetic-exclude", type=str, default=None,
                   help="Text file of synthetic image_ids to exclude "
                        "(e.g. synthetic_exclude_ids.txt from synthetic_provenance.py)")
    p.add_argument("--resume",       type=str,   default=None,
                   help="Path to a best_model.pth checkpoint to resume from")
    p.add_argument("--start-epoch",  type=int,   default=1,
                   help="Epoch number to start from when resuming (adjusts LR schedule)")
    p.add_argument("--model-seed",   type=int,   default=None,
                   help="Re-seed torch/numpy AFTER the data split is created: "
                        "varies init and augmentation randomness while keeping "
                        "the canonical seed-42 split")
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    cfg  = Config()

    if args.epochs     is not None: cfg.num_epochs = args.epochs
    if args.lr         is not None: cfg.lr         = args.lr
    if args.batch_size is not None: cfg.batch_size = args.batch_size
    if args.image_dir  is not None: cfg.image_dir  = args.image_dir
    if args.anno_file  is not None: cfg.anno_file  = args.anno_file
    if args.save_dir   is not None: cfg.save_dir   = args.save_dir

    warmup_epochs = args.warmup_epochs
    pretrained    = not args.no_pretrained
    resume_path   = args.resume
    start_epoch   = args.start_epoch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(f"torch  : {torch.__version__}")
    print(f"device : {device}")
    print(f"config : {cfg}")
    print()

    # ── Data ──────────────────────────────────────────────────────────────────
    ann_df  = load_annotations(cfg.anno_file, cfg.anno_key)
    n_total = len(ann_df)
    n_val   = max(1, int(n_total * cfg.val_ratio))
    n_test  = max(1, int(n_total * cfg.test_ratio))
    n_train = n_total - n_val - n_test

    print(f"Dataset : {n_total} images  →  train={n_train}  val={n_val}  test={n_test}")

    gen = torch.Generator().manual_seed(cfg.seed)
    train_idx, val_idx, test_idx = random_split(
        range(n_total), [n_train, n_val, n_test], generator=gen
    )
    train_idx = list(train_idx)
    val_idx   = list(val_idx)
    test_idx  = list(test_idx)

    if args.model_seed is not None:
        torch.manual_seed(args.model_seed)
        np.random.seed(args.model_seed)
        print(f"Model seed: {args.model_seed} (split unchanged, seed {cfg.seed})")

    ds_kw = dict(img_width=cfg.img_width, img_height=cfg.img_height)
    train_ds = ChequeDataset(ann_df.iloc[train_idx], cfg.image_dir, augment=True,  **ds_kw)
    val_ds   = ChequeDataset(ann_df.iloc[val_idx],   cfg.image_dir, augment=False, **ds_kw)
    test_ds  = ChequeDataset(ann_df.iloc[test_idx],  cfg.image_dir, augment=False, **ds_kw)

    if args.synthetic_train:
        exclude_ids = None
        if args.synthetic_exclude:
            with open(args.synthetic_exclude) as f:
                exclude_ids = {line.strip() for line in f if line.strip()}
        synth_ds = SyntheticChequeDataset(
            args.synthetic_train, augment=True, exclude_ids=exclude_ids, **ds_kw
        )
        train_ds = ConcatDataset([train_ds, synth_ds])
        print(f"Synthetic: +{len(synth_ds)} images  →  train={len(train_ds)} total")

    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers, collate_fn=collate_fn)
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kw)

    img_s, box_s = train_ds[0]
    print(f"Sample  : image={tuple(img_s.shape)}  boxes={tuple(box_s.shape)}")
    print()

    # ── Model ─────────────────────────────────────────────────────────────────
    resuming = resume_path is not None and os.path.exists(resume_path)
    # When resuming, skip warm-up phase; load weights and unfreeze everything
    freeze = (warmup_epochs > 0) and not resuming
    model = build_model(pretrained=pretrained, freeze_backbone=freeze)
    model.to(device)

    if resuming:
        model.load_state_dict(torch.load(resume_path, map_location=device))
        # Unfreeze all parameters for continued fine-tuning
        for p in model.parameters():
            p.requires_grad = True
        print(f"Resumed : loaded weights from {resume_path}  (start_epoch={start_epoch})")

    info = count_parameters(model)
    print(f"Model   : ResNet-50 regressor  "
          f"({info['trainable']:,} / {info['total']:,} trainable params)")
    if warmup_epochs > 0 and not resuming:
        print(f"Phase 1 : backbone frozen for {warmup_epochs} warm-up epochs")
    print()

    os.makedirs(cfg.save_dir, exist_ok=True)
    best_path = os.path.join(cfg.save_dir, "best_model.pth")

    # ── Helper to build optimizer (called again after unfreeze) ───────────────
    def make_optimizer(lr: float) -> torch.optim.AdamW:
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=cfg.weight_decay,
        )

    if resuming:
        # Resume in phase-2 mode: small LR, full model, cosine over remaining epochs
        remaining = cfg.num_epochs - start_epoch + 1
        optimizer = make_optimizer(cfg.lr / 10)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(remaining, 1), eta_min=cfg.lr * 0.001,
        )
    else:
        optimizer = make_optimizer(cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.num_epochs, eta_min=cfg.lr * 0.01,
        )

    train_losses, val_losses, val_ious = [], [], []
    best_miou = -1.0

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(start_epoch, cfg.num_epochs + 1):

        # ── Phase 2: unfreeze backbone after warm-up (fresh runs only) ────────
        if not resuming and epoch == warmup_epochs + 1 and warmup_epochs > 0:
            print(f"\n── Phase 2: unfreezing backbone (epoch {epoch}) ──")
            for param in model.parameters():
                param.requires_grad = True
            # Re-create optimizer with smaller LR for the backbone
            optimizer = make_optimizer(cfg.lr / 10)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg.num_epochs - warmup_epochs,
                eta_min=cfg.lr * 0.001,
            )
            info = count_parameters(model)
            print(f"   trainable params: {info['trainable']:,} / {info['total']:,}\n")

        train_loss = train_one_epoch(model, optimizer, train_loader, device, epoch)
        val_loss, val_preds, val_targets = evaluate(model, val_loader, device, epoch)
        scheduler.step()

        iou_metrics = compute_iou_metrics(
            val_preds, val_targets, FIELD_NAMES, cfg.iou_threshold
        )
        miou = iou_metrics["mean_IoU"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_ious.append(miou)

        print(
            f"[{epoch:03d}/{cfg.num_epochs}]  "
            f"train={train_loss:.4f}  val={val_loss:.4f}  "
            f"mIoU={miou:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if miou >= best_miou:
            best_miou = miou
            torch.save(model.state_dict(), best_path)
            print(f"           ↳ new best mIoU={best_miou:.4f} → {best_path}")

    print(f"\nTraining complete.  Best val mIoU = {best_miou:.4f}")

    # ── Training curves ───────────────────────────────────────────────────────
    # Use actual recorded epochs (handles resumed runs where len < num_epochs)
    epochs = range(start_epoch, start_epoch + len(train_losses))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(list(epochs), train_losses, label="train")
    axes[0].plot(list(epochs), val_losses,   label="val")
    if warmup_epochs > 0 and not resuming:
        axes[0].axvline(warmup_epochs, color="gray", linestyle="--", label="unfreeze")
    axes[0].set(xlabel="Epoch", ylabel="SmoothL1 Loss", title="Training & Validation Loss")
    axes[0].legend()

    axes[1].plot(list(epochs), val_ious, marker="o", color="steelblue")
    if warmup_epochs > 0 and not resuming:
        axes[1].axvline(warmup_epochs, color="gray", linestyle="--", label="unfreeze")
    axes[1].set(xlabel="Epoch", ylabel="mean IoU", title="Validation mean IoU")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    curves_path = os.path.join(cfg.save_dir, "training_curves.png")
    plt.savefig(curves_path)
    print(f"Training curves → {curves_path}")

    # ── Test evaluation ───────────────────────────────────────────────────────
    print("\nEvaluating best model on test set …")
    model.load_state_dict(torch.load(best_path, map_location=device))
    _, test_preds, test_targets = evaluate(model, test_loader, device)

    test_metrics = compute_iou_metrics(
        test_preds, test_targets, FIELD_NAMES, cfg.iou_threshold
    )
    test_metrics["best_val_mIoU"] = best_miou
    test_metrics["num_epochs"]    = cfg.num_epochs

    print("\n── Test metrics ──────────────────────────────────────")
    for k, v in test_metrics.items():
        print(f"  {k:<24s}  {v}")

    metrics_path = os.path.join(cfg.save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"\nMetrics → {metrics_path}")

    cfg_path = os.path.join(cfg.save_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)
    print(f"Config  → {cfg_path}")


if __name__ == "__main__":
    main()
