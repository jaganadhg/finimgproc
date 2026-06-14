"""
cheque_det – ResNet-50 regression pipeline for IDRBT cheque field detection.

Model predicts 6 bounding boxes (one per field) directly from the image.
Classes: date, amount, ifsc, acno, sign, name

Coordinates are normalized to [0, 1] relative to image dimensions.
"""
from .config  import Config
from .dataset import ChequeDataset, FIELD_NAMES, ID2LABEL, LABEL2ID, NUM_FIELDS
from .model   import ChequeRegressor, build_model
from .metrics import compute_iou_metrics
from .trainer import train_one_epoch, evaluate

__all__ = [
    "Config",
    "ChequeDataset",
    "FIELD_NAMES",
    "ID2LABEL",
    "LABEL2ID",
    "NUM_FIELDS",
    "ChequeRegressor",
    "build_model",
    "compute_iou_metrics",
    "train_one_epoch",
    "evaluate",
]
