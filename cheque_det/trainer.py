"""
Training and evaluation loops for the ChequeRegressor.

Loss: field-weighted SmoothL1 (Huber).
  Fields that performed poorly in the baseline run (ifsc, sign) receive higher
  weight so the model devotes more gradient attention to them.

  Weights (per field index):  date=1, amount=1, ifsc=4, acno=1, sign=3, name=1
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# ── Field weights: [date, amount, ifsc, acno, sign, name] ────────────────────
# v3: moderate weights — enough to close the ifsc/sign gap without hurting
# the fields that were already working well (name, amount, acno, date).
_FIELD_WEIGHTS = torch.tensor([1.0, 1.0, 2.0, 1.0, 1.5, 1.0])  # [6]


def _weighted_smooth_l1(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """SmoothL1 loss with per-field weighting.

    Args:
        pred, target : [B, F, 4]
        weights      : [F]  (broadcast over batch and coord dims)
    Returns:
        Scalar loss.
    """
    # element-wise SmoothL1, shape [B, F, 4]
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    # weight by field: [F] → [1, F, 1]
    w = weights.to(pred.device).unsqueeze(0).unsqueeze(-1)
    return (loss * w).mean()


def train_one_epoch(
    model:     nn.Module,
    optimizer: torch.optim.Optimizer,
    loader:    DataLoader,
    device:    torch.device,
    epoch:     int,
) -> float:
    model.train()
    total = 0.0
    pbar  = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)

    for imgs, boxes in pbar:
        imgs  = imgs.to(device)
        boxes = boxes.to(device)

        preds = model(imgs)
        loss  = _weighted_smooth_l1(preds, boxes, _FIELD_WEIGHTS)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total / len(loader)


@torch.no_grad()
def evaluate(
    model:  nn.Module,
    loader: DataLoader,
    device: torch.device,
    epoch:  int | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Run evaluation.

    Returns:
        (mean_loss, all_preds [N,6,4], all_targets [N,6,4])
    """
    model.eval()
    total       = 0.0
    all_preds   = []
    all_targets = []
    label = f"Epoch {epoch:03d} [val  ]" if epoch is not None else "Evaluation"
    pbar  = tqdm(loader, desc=label, leave=False)

    for imgs, boxes in pbar:
        imgs  = imgs.to(device)
        boxes = boxes.to(device)
        preds = model(imgs)
        loss  = _weighted_smooth_l1(preds, boxes, _FIELD_WEIGHTS)
        total += loss.item()
        all_preds.append(preds.cpu())
        all_targets.append(boxes.cpu())

    return total / len(loader), torch.cat(all_preds), torch.cat(all_targets)
