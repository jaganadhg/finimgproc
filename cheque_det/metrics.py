"""
Evaluation metrics for the regression-based cheque field detector.

Since the model always predicts exactly NUM_FIELDS boxes (one per class),
evaluation is straightforward: compute IoU between the predicted box and
the ground-truth box for each field, then report per-field and mean IoU.

Additionally, report:
  • Accuracy@0.5  – fraction of predictions with IoU >= 0.5
  • MAE           – mean absolute error on normalised coordinates
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch


def _iou_single(pred: np.ndarray, gt: np.ndarray) -> float:
    """IoU between two boxes [xmin, ymin, xmax, ymax] (normalised or absolute)."""
    xi1 = max(pred[0], gt[0]);  yi1 = max(pred[1], gt[1])
    xi2 = min(pred[2], gt[2]);  yi2 = min(pred[3], gt[3])
    inter = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
    area_p = (pred[2] - pred[0]) * (pred[3] - pred[1])
    area_g = (gt[2]   - gt[0])   * (gt[3]   - gt[1])
    union  = area_p + area_g - inter
    return float(inter / (union + 1e-6))


def compute_iou_metrics(
    preds:   torch.Tensor,    # [N, NUM_FIELDS, 4]  normalised coords
    targets: torch.Tensor,    # [N, NUM_FIELDS, 4]  normalised coords
    field_names: List[str],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute per-field and mean IoU, plus accuracy@iou_threshold.

    Args:
        preds        : Predicted boxes  [N, F, 4] – output of ChequeRegressor.
        targets      : Ground-truth boxes [N, F, 4].
        field_names  : Names for each of the F fields.
        iou_threshold: Threshold for a prediction to count as 'correct'.

    Returns:
        dict with per-field IoU, mean_IoU, accuracy@threshold, and MAE.
    """
    preds_np   = preds.detach().cpu().numpy()    # [N, F, 4]
    targets_np = targets.detach().cpu().numpy()  # [N, F, 4]
    n, num_fields, _ = preds_np.shape

    per_field_ious   = np.zeros((n, num_fields))
    per_field_correct = np.zeros((n, num_fields), dtype=bool)

    for i in range(n):
        for f in range(num_fields):
            iou = _iou_single(preds_np[i, f], targets_np[i, f])
            per_field_ious[i, f]    = iou
            per_field_correct[i, f] = iou >= iou_threshold

    results: Dict[str, float] = {}
    for f, name in enumerate(field_names):
        results[f"IoU_{name}"]  = round(float(per_field_ious[:, f].mean()), 4)
        results[f"Acc_{name}"]  = round(float(per_field_correct[:, f].mean()), 4)

    results["mean_IoU"]  = round(float(per_field_ious.mean()), 4)
    results[f"mAcc@{iou_threshold}"] = round(float(per_field_correct.mean()), 4)

    # MAE on normalised coordinates
    mae = float(np.abs(preds_np - targets_np).mean())
    results["MAE"] = round(mae, 6)

    return results
