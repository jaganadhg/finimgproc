"""
ChequeDataset for the regression pipeline.

Target format: float32 tensor [NUM_FIELDS, 4] with coordinates normalised to
[0, 1] relative to the resized image dimensions (xmin, ymin, xmax, ymax).

Augmentation pipeline (train only):
  • RandomHorizontalFlip   – mirrors x-coordinates
  • RandomAffine           – ±5° rotation + 0.9–1.1 scale jitter + small translate
                             (torchvision v2 updates BoundingBoxes automatically)
  • ColorJitter            – brightness / contrast / saturation
  • GaussianBlur           – simulates slight scanner blur
"""

import io
import os
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.tv_tensors import BoundingBoxes
import torchvision.transforms.v2 as T

# ── Class constants ───────────────────────────────────────────────────────────
FIELD_NAMES = ["date", "amount", "ifsc", "acno", "sign", "name"]
NUM_FIELDS  = len(FIELD_NAMES)
LABEL2ID    = {f: i for i, f in enumerate(FIELD_NAMES)}
ID2LABEL    = {i: f for i, f in enumerate(FIELD_NAMES)}

# ImageNet normalisation
_MEAN = [0.485, 0.456, 0.406]
_STD  = [0.229, 0.224, 0.225]


def _make_transforms(width: int, height: int, augment: bool) -> T.Compose:
    steps = [T.Resize((height, width))]
    if augment:
        steps += [
            T.RandomHorizontalFlip(p=0.5),
            # Small affine: rotation ±5°, scale 0.9–1.1, slight translation
            T.RandomAffine(
                degrees=5,
                translate=(0.03, 0.03),
                scale=(0.9, 1.1),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        ]
    steps += [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=_MEAN, std=_STD),
    ]
    return T.Compose(steps)


class ChequeDataset(Dataset):
    """Returns (image_tensor [3,H,W], boxes_tensor [6,4]) per sample.

    Boxes are normalised [xmin, ymin, xmax, ymax] ∈ [0, 1].
    Geometric augmentations (flip, affine) are applied jointly to image and
    boxes via torchvision.transforms.v2 + BoundingBoxes tv_tensor.
    """

    def __init__(
        self,
        ann_df:    pd.DataFrame,
        image_dir: str,
        img_width:  int  = 1024,
        img_height: int  = 512,
        augment:   bool  = False,
    ):
        self.ann       = ann_df.reset_index(drop=True)
        self.image_dir = image_dir
        self.img_w     = img_width
        self.img_h     = img_height
        self._transforms = _make_transforms(img_width, img_height, augment)

    def __len__(self) -> int:
        return len(self.ann)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.ann.iloc[idx]
        img = Image.open(os.path.join(self.image_dir, row["filename"])).convert("RGB")
        orig_w, orig_h = img.size

        # Build normalised boxes [xmin, ymin, xmax, ymax] in [0,1]
        boxes = []
        for field in FIELD_NAMES:
            xmin, ymin, xmax, ymax = np.array(row[field], dtype=float)
            xmin = float(np.clip(xmin, 0, orig_w)) / orig_w
            xmax = float(np.clip(xmax, 0, orig_w)) / orig_w
            ymin = float(np.clip(ymin, 0, orig_h)) / orig_h
            ymax = float(np.clip(ymax, 0, orig_h)) / orig_h
            boxes.append([xmin, ymin, xmax, ymax])

        boxes_t = torch.tensor(boxes, dtype=torch.float32)  # [6, 4]

        # Wrap as BoundingBoxes so geometric transforms update coords correctly.
        # canvas_size uses the RESIZED dimensions because Resize runs first;
        # we pass the original PIL image and boxes normalised to [0,1] in
        # pixel space, so convert to absolute first, then back after transform.
        abs_boxes = boxes_t.clone()
        abs_boxes[:, [0, 2]] *= orig_w
        abs_boxes[:, [1, 3]] *= orig_h

        bb = BoundingBoxes(abs_boxes, format="XYXY", canvas_size=(orig_h, orig_w))
        img_t, bb_t = self._transforms(img, bb)

        # Convert back to normalised coords relative to the resized image
        _, H, W = img_t.shape
        norm_boxes = torch.as_tensor(bb_t, dtype=torch.float32)
        norm_boxes[:, [0, 2]] /= W
        norm_boxes[:, [1, 3]] /= H
        norm_boxes = norm_boxes.clamp(0.0, 1.0)

        return img_t, norm_boxes


class SyntheticChequeDataset(Dataset):
    """ChequeDataset variant for the synthetic Parquet dataset.

    Images are PNG bytes embedded in the Parquet file (HuggingFace Image
    feature) and boxes are {xmin, ymin, xmax, ymax} structs.  Returns the
    same (image_tensor [3,H,W], boxes_tensor [6,4]) samples as ChequeDataset.

    `exclude_ids` drops synthetic images by image_id — used to remove images
    whose source cheque belongs to the real validation/test split (see
    synthetic_provenance.py).
    """

    def __init__(
        self,
        parquet_path: str,
        img_width:  int  = 1024,
        img_height: int  = 512,
        augment:   bool  = False,
        exclude_ids: set | None = None,
    ):
        df = pd.read_parquet(parquet_path)
        if exclude_ids:
            n_before = len(df)
            df = df[~df["image_id"].isin(set(exclude_ids))]
            print(f"  [synthetic] excluded {n_before - len(df)} leaking images "
                  f"({len(df)} remain)")
        self.ann   = df.reset_index(drop=True)
        self.img_w = img_width
        self.img_h = img_height
        self._transforms = _make_transforms(img_width, img_height, augment)

    def __len__(self) -> int:
        return len(self.ann)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.ann.iloc[idx]
        img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
        orig_w, orig_h = img.size

        abs_boxes = []
        for field in FIELD_NAMES:
            bb = row[field]
            abs_boxes.append([
                float(np.clip(bb["xmin"], 0, orig_w)),
                float(np.clip(bb["ymin"], 0, orig_h)),
                float(np.clip(bb["xmax"], 0, orig_w)),
                float(np.clip(bb["ymax"], 0, orig_h)),
            ])
        abs_boxes = torch.tensor(abs_boxes, dtype=torch.float32)  # [6, 4]

        bb = BoundingBoxes(abs_boxes, format="XYXY", canvas_size=(orig_h, orig_w))
        img_t, bb_t = self._transforms(img, bb)

        _, H, W = img_t.shape
        norm_boxes = torch.as_tensor(bb_t, dtype=torch.float32)
        norm_boxes[:, [0, 2]] /= W
        norm_boxes[:, [1, 3]] /= H
        norm_boxes = norm_boxes.clamp(0.0, 1.0)

        return img_t, norm_boxes


def collate_fn(batch):
    """Stack images and boxes into batched tensors."""
    imgs, boxes = zip(*batch)
    return torch.stack(imgs), torch.stack(boxes)


def load_annotations(anno_file: str, anno_key: str = "annotation") -> pd.DataFrame:
    df = pd.read_hdf(anno_file, anno_key)
    assert "filename" in df.columns, "HDF5 file must contain a 'filename' column"
    bbox_cols = [c for c in df.columns if c != "filename"]
    n_before = len(df)
    df = df.dropna(subset=bbox_cols).reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        print(f"  [dataset] dropped {n_dropped} rows with missing annotations ({len(df)} remain)")
    return df
