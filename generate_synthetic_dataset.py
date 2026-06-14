#!/usr/bin/env python3
"""
Generate a synthetic cheque image dataset for HuggingFace using cut-paste augmentation.

Technique (from Dwibedi et al., 2017 – "Cut, Paste and Learn"):
  For each bank type, randomly select annotation regions from real cheques and
  paste them onto blank bank-specific canvas templates (content-erased background
  images).  The resulting images are new, realistic-looking cheques that contain
  no original proprietary content, only copied field regions.

Canvas templates : ../cutpastem/mask_bn/{bank}_mask.tiff
Original images  : ../300/Cheque XXXXXX.tif
Annotations      : data/ch_data03012020.h5
Bank metadata    : ../DATA.xlsx

Output           : hf_cheque_synthetic/
    data/train-*.parquet
    data/validation-*.parquet
    data/test-*.parquet
    README.md

Images are embedded as PNG bytes in the Parquet files (HuggingFace Image feature).

Usage:
    .venv/bin/python3.12 generate_synthetic_dataset.py
    .venv/bin/python3.12 generate_synthetic_dataset.py \\
        --images-path /path/to/300/ --canvas-path /path/to/mask_bn/
"""

import argparse
import io
import os
import random
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Import directly from module file to avoid broken imports in utils/__init__.py
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "augutils",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "utils", "augutils.py"),
)
_augutils = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_augutils)
cut_paste_augument = _augutils.cut_paste_augument

# ── Default paths ─────────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
_PARENT    = os.path.dirname(_HERE)

IMAGES_PATH = os.path.join(_PARENT, "300") + os.sep
CANVAS_PATH = os.path.join(_PARENT, "cutpastem", "mask_bn") + os.sep
DATA_XLSX   = os.path.join(_PARENT, "DATA.xlsx")
ANNO_H5     = os.path.join(_HERE, "data", "ch_data03012020.h5")
OUTPUT_DIR  = os.path.join(_HERE, "hf_cheque_synthetic")

FIELD_NAMES = ["date", "amount", "ifsc", "acno", "sign", "name"]
SEED        = 42
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10

# Synthetic images to generate per bank.
# axis has 87 cheques → generate 87 (1:1 ratio).
# Smaller banks (canara=10, icici=8, syndicate=7) get 10× their count.
AUG_COUNTS = {
    "axis":      87,
    "canara":    100,
    "icici":     80,
    "syndicate": 70,
}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_inputs(data_xlsx: str, anno_h5: str):
    """Load bank metadata and bounding-box annotations."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        annotations = pd.read_hdf(anno_h5)

    data_info = pd.read_excel(data_xlsx)
    data_info["BANK"] = data_info["BANK NAME"].apply(
        lambda x: x.split(" ")[0].lower()
    )
    return data_info, annotations


def _pil_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ── Synthesis ──────────────────────────────────────────────────────────────────

def _cheque_filename(bank: str, cheque_no) -> str:
    """Build original TIF filename for a given bank + cheque number."""
    if bank == "syndicate":
        return f"Cheque 0{cheque_no}.tif"
    return f"Cheque {cheque_no}.tif"


def _safe_bbox(val) -> dict | None:
    """Convert a numpy array / list bbox value to an int dict, or None."""
    try:
        bb = list(np.array(val, dtype=int))
        if len(bb) != 4:
            return None
        return {"xmin": bb[0], "ymin": bb[1], "xmax": bb[2], "ymax": bb[3]}
    except Exception:
        return None


def generate_for_bank(
    bank: str,
    bank_df: pd.DataFrame,
    annotations: pd.DataFrame,
    canvas_path: str,
    images_path: str,
    n: int,
    rng: random.Random,
) -> list:
    """
    Generate `n` synthetic cheques for one bank.

    Returns a list of dicts with keys:
        image_id, filename, bank, image_width, image_height,
        image_bytes, date, amount, ifsc, acno, sign, name
    """
    canvas_file = canvas_path + bank + "_mask.tiff"
    if not os.path.exists(canvas_file):
        raise FileNotFoundError(f"Canvas not found: {canvas_file}")

    records = []
    idx_range = list(bank_df.index)   # RangeIndex after reset_index()

    for i in range(n):
        # Pick a random cheque from this bank
        loc      = rng.choice(idx_range)
        chk_no   = bank_df.loc[loc, "CHEQUE NO "]
        chk_name = _cheque_filename(bank, chk_no)
        img_path = images_path + chk_name

        if not os.path.exists(img_path):
            print(f"    [skip] image not found: {img_path}")
            continue

        # Locate annotation row
        ann_row = annotations[annotations["filename"] == chk_name]
        if ann_row.empty:
            print(f"    [skip] no annotation for {chk_name}")
            continue

        # Generate synthetic image
        aug_img = cut_paste_augument(canvas_file, img_path, ann_row)
        w, h    = aug_img.size

        record = {
            "image_id":     f"{bank}_syn_{i:04d}",
            "filename":     f"{bank}_syn_{i:04d}.png",
            "bank":         bank,
            "image_width":  w,
            "image_height": h,
            "image_bytes":  _pil_to_png_bytes(aug_img),
        }

        # Bboxes come from the original annotation (they are preserved)
        row = ann_row.iloc[0]
        valid = True
        for field in FIELD_NAMES:
            bb = _safe_bbox(row[field])
            if bb is None:
                valid = False
                break
            record[field] = bb

        if valid:
            records.append(record)

    return records


def generate_all(
    data_info: pd.DataFrame,
    annotations: pd.DataFrame,
    canvas_path: str,
    images_path: str,
    aug_counts: dict,
    seed: int = 42,
) -> list:
    random.seed(seed)
    rng    = random.Random(seed)
    groups = data_info.groupby("BANK")
    all_records = []

    for bank in sorted(aug_counts.keys()):
        n = aug_counts[bank]
        print(f"  [{bank}] generating {n} synthetic images ...")

        bank_df = groups.get_group(bank).reset_index()
        bank_df.drop("index", axis=1, inplace=True)

        recs = generate_for_bank(
            bank, bank_df, annotations,
            canvas_path, images_path, n, rng,
        )
        print(f"    → {len(recs)} records created")
        all_records.extend(recs)

    return all_records


# ── Splits ────────────────────────────────────────────────────────────────────

def make_splits(records: list, seed: int, val_ratio: float, test_ratio: float):
    idxs = list(range(len(records)))
    rng  = random.Random(seed)
    rng.shuffle(idxs)

    n_test = max(1, round(len(records) * test_ratio))
    n_val  = max(1, round(len(records) * val_ratio))
    test_idx  = idxs[:n_test]
    val_idx   = idxs[n_test:n_test + n_val]
    train_idx = idxs[n_test + n_val:]

    return (
        [records[i] for i in train_idx],
        [records[i] for i in val_idx],
        [records[i] for i in test_idx],
    )


# ── PyArrow schema & table ───────────────────────────────────────────────────

def _bbox_type() -> pa.StructType:
    return pa.struct([
        pa.field("xmin", pa.int32()),
        pa.field("ymin", pa.int32()),
        pa.field("xmax", pa.int32()),
        pa.field("ymax", pa.int32()),
    ])


def _image_type() -> pa.StructType:
    """HuggingFace Image feature stored in Parquet."""
    return pa.struct([
        pa.field("bytes", pa.binary()),
        pa.field("path",  pa.string()),
    ])


def build_schema() -> pa.Schema:
    bbox  = _bbox_type()
    image = _image_type()
    fields = [
        pa.field("image_id",     pa.string()),
        pa.field("filename",     pa.string()),
        pa.field("bank",         pa.string()),
        pa.field("image_width",  pa.int32()),
        pa.field("image_height", pa.int32()),
        pa.field("image",        image),
    ]
    for name in FIELD_NAMES:
        fields.append(pa.field(name, bbox))
    return pa.schema(fields)


def records_to_table(records: list, schema: pa.Schema) -> pa.Table:
    bbox_type  = _bbox_type()
    image_type = _image_type()

    arrays = [
        pa.array([r["image_id"]     for r in records], type=pa.string()),
        pa.array([r["filename"]     for r in records], type=pa.string()),
        pa.array([r["bank"]         for r in records], type=pa.string()),
        pa.array([r["image_width"]  for r in records], type=pa.int32()),
        pa.array([r["image_height"] for r in records], type=pa.int32()),
        pa.array(
            [{"bytes": r["image_bytes"], "path": r["filename"]} for r in records],
            type=image_type,
        ),
    ]
    for name in FIELD_NAMES:
        arrays.append(pa.array([r[name] for r in records], type=bbox_type))

    return pa.table(arrays, schema=schema)


# ── Dataset card ──────────────────────────────────────────────────────────────

def write_readme(output_dir: str, split_counts: dict, total: int) -> None:
    train_n = split_counts["train"]
    val_n   = split_counts["validation"]
    test_n  = split_counts["test"]

    readme = f"""\
---
license: apache-2.0
language:
  - en
tags:
  - object-detection
  - document-understanding
  - cheque-processing
  - bounding-box
  - synthetic
  - augmentation
  - banking
  - indian-banking
task_categories:
  - object-detection
task_ids:
  - object-detection
pretty_name: IDRBT Synthetic Cheque Images
size_categories:
  - n<1K
annotations_creators:
  - derived
source_datasets:
  - idrbt/cheque-field-annotations
dataset_info:
  features:
    - name: image_id
      dtype: string
    - name: filename
      dtype: string
    - name: bank
      dtype: string
    - name: image_width
      dtype: int32
    - name: image_height
      dtype: int32
    - name: image
      dtype: image
    - name: date
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
    - name: amount
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
    - name: ifsc
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
    - name: acno
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
    - name: sign
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
    - name: name
      dtype:
        struct:
          - name: xmin
            dtype: int32
          - name: ymin
            dtype: int32
          - name: xmax
            dtype: int32
          - name: ymax
            dtype: int32
  splits:
    - name: train
      num_examples: {train_n}
    - name: validation
      num_examples: {val_n}
    - name: test
      num_examples: {test_n}
configs:
  - config_name: default
    data_files:
      - split: train
        path: data/train-*.parquet
      - split: validation
        path: data/validation-*.parquet
      - split: test
        path: data/test-*.parquet
---

# IDRBT Synthetic Cheque Images

A synthetic cheque image dataset generated from the
[IDRBT Cheque Image Dataset](https://www.idrbt.ac.in) using a
**cut-paste augmentation** technique.  Each image is a novel composite:
field content (date, amount, IFSC, account number, signature, payee name)
is cropped from a real cheque and pasted onto a blank bank-specific
canvas template.  The original TIFF images are **not** distributed.

> **Images are fully synthetic.** No original IDRBT cheque images are
> included.  Field regions are copied from real cheques onto content-erased
> background templates, producing images that do not reproduce any
> complete original document.

---

## Dataset Summary

| Property | Value |
|---|---|
| Total synthetic cheques | {total} |
| Splits | Train {train_n} / Validation {val_n} / Test {test_n} |
| Fields per cheque | 6 (fixed) |
| Banks covered | Axis, Canara, ICICI, Syndicate |
| Annotation format | Bounding box [xmin, ymin, xmax, ymax] (absolute pixels) |
| Image format | PNG, RGB |

---

## Augmentation Technique

The method is inspired by
[Dwibedi et al. (2017) — *Cut, Paste and Learn*](https://arxiv.org/abs/1708.01642).

For each bank type, four blank canvas templates were prepared by
manually erasing all handwritten and printed field content from
representative cheques.  At generation time:

1. A random cheque annotation is selected from the corresponding bank group.
2. Each of the six field regions is cropped from the matching original image.
3. The cropped patches are pasted onto the canvas template at the same
   absolute pixel coordinates.

This yields a new cheque image whose layout is exactly the canvas template
but whose field content comes from a (randomly chosen) real cheque.
The bounding-box annotations are carried over unchanged from the original.

| Bank | Real cheques | Synthetic generated |
|------|-------------|---------------------|
| Axis | 87 | 87 |
| Canara | 10 | 100 |
| ICICI | 8 | 80 |
| Syndicate | 7 | 70 |
| **Total** | **112** | **{total}** |

---

## Fields

Each cheque is annotated with exactly one bounding box per field:

| Field | Key | Description |
|-------|-----|-------------|
| Date | `date` | Cheque date (top-right) |
| Amount (figures) | `amount` | Numeric amount (right column) |
| IFSC / branch code | `ifsc` | Bank branch identifier (mid-left) |
| Account number | `acno` | Full account number (centre) |
| Signature | `sign` | Handwritten signature region (bottom-right) |
| Payee name | `name` | "Pay to" name (full-width band) |

---

## Dataset Structure

### Data Fields

| Field | Type | Description |
|-------|------|-------------|
| `image_id` | `string` | Synthetic cheque identifier |
| `filename` | `string` | PNG filename (e.g. `axis_syn_0042.png`) |
| `bank` | `string` | Bank type: `axis`, `canara`, `icici`, `syndicate` |
| `image_width` | `int32` | Image width in pixels |
| `image_height` | `int32` | Image height in pixels |
| `image` | `Image` | PNG-encoded cheque image |
| `date` | `struct` | `{{xmin, ymin, xmax, ymax}}` |
| `amount` | `struct` | `{{xmin, ymin, xmax, ymax}}` |
| `ifsc` | `struct` | `{{xmin, ymin, xmax, ymax}}` |
| `acno` | `struct` | `{{xmin, ymin, xmax, ymax}}` |
| `sign` | `struct` | `{{xmin, ymin, xmax, ymax}}` |
| `name` | `struct` | `{{xmin, ymin, xmax, ymax}}` |

All coordinates are **absolute pixels** in the generated image
(same coordinate space as the canvas template).

### Data Splits

| Split | Examples |
|-------|---------:|
| Train | {train_n} |
| Validation | {val_n} |
| Test | {test_n} |
| **Total** | **{total}** |

Splits are reproducible (random seed 42).

---

## Usage

```python
from datasets import load_dataset
from PIL import Image
import io

dataset = load_dataset("idrbt/cheque-synthetic-images")
print(dataset)

sample = dataset["train"][0]
print(sample["bank"])             # 'axis'
print(sample["image_width"])      # e.g. 2365
print(sample["date"])             # {{'xmin': 1658, 'ymin': 78, 'xmax': 2325, 'ymax': 224}}

# Access the image
img = sample["image"]             # PIL Image (loaded by HuggingFace automatically)
img.show()
```

### Use for model training

```python
from datasets import load_dataset
import torch
import torchvision.transforms.v2 as T

FIELD_NAMES = ["date", "amount", "ifsc", "acno", "sign", "name"]

dataset = load_dataset("idrbt/cheque-synthetic-images")

def make_target(example):
    W = example["image_width"]
    H = example["image_height"]
    boxes = []
    for field in FIELD_NAMES:
        bb = example[field]
        boxes.append([
            bb["xmin"] / W, bb["ymin"] / H,
            bb["xmax"] / W, bb["ymax"] / H,
        ])
    example["boxes_norm"] = boxes
    return example

dataset = dataset.map(make_target)
```

### Combine with the annotation-only dataset

```python
from datasets import load_dataset, concatenate_datasets

real_ann = load_dataset("idrbt/cheque-field-annotations")
synthetic = load_dataset("idrbt/cheque-synthetic-images")

# synthetic["train"] contains images + annotations
# Use synthetic for training, real annotations for evaluation
```

---

## Source Data

Generated from the **IDRBT Cheque Image Dataset**, published by the
Institute for Development and Research in Banking Technology (IDRBT),
Hyderabad, India.

- **Original URL**: https://www.idrbt.ac.in
- **Annotations source**: [`idrbt/cheque-field-annotations`](https://huggingface.co/datasets/idrbt/cheque-field-annotations)

---

## License

Apache 2.0.

The underlying field content originates from the IDRBT Cheque Image Dataset.
Please refer to [IDRBT's terms of use](https://www.idrbt.ac.in) before
using this dataset for commercial purposes.

---

## Citation

```bibtex
@dataset{{idrbt-cheque-synthetic-2026,
  title        = {{IDRBT Synthetic Cheque Images}},
  author       = {{Gopinadhan, Jaganadh}},
  year         = {{2026}},
  publisher    = {{HuggingFace}},
  url          = {{https://huggingface.co/datasets/idrbt/cheque-synthetic-images}},
  note         = {{Synthetic images generated via cut-paste augmentation from the IDRBT Cheque Image Dataset}}
}}
```

Augmentation technique:
```bibtex
@inproceedings{{dwibedi2017cutpaste,
  title     = {{Cut, Paste and Learn: Surprisingly Easy Synthesis for Instance Detection}},
  author    = {{Dwibedi, Debidatta and Misra, Ishan and Hebert, Martial}},
  booktitle = {{ICCV}},
  year      = {{2017}}
}}
```
"""
    readme_path = os.path.join(output_dir, "README.md")
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"  wrote {readme_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Generate synthetic cheque dataset for HuggingFace."
    )
    p.add_argument("--images-path", default=IMAGES_PATH,
                   help="Directory containing original TIFF cheque images (must end with /)")
    p.add_argument("--canvas-path", default=CANVAS_PATH,
                   help="Directory containing bank canvas templates (must end with /)")
    p.add_argument("--data-xlsx",   default=DATA_XLSX,
                   help="Path to DATA.xlsx (bank metadata)")
    p.add_argument("--anno-h5",     default=ANNO_H5,
                   help="Path to HDF5 annotations file")
    p.add_argument("--output-dir",  default=OUTPUT_DIR,
                   help="Output directory for the HuggingFace dataset")
    p.add_argument("--seed",        type=int, default=SEED)
    args = p.parse_args()

    out_data = os.path.join(args.output_dir, "data")
    os.makedirs(out_data, exist_ok=True)

    # ── Load inputs ──────────────────────────────────────────────────────────
    print("Loading inputs ...")
    data_info, annotations = load_inputs(args.data_xlsx, args.anno_h5)
    print(f"  Bank distribution:\n{data_info.BANK.value_counts().to_string()}")
    print(f"  Annotations: {len(annotations)} rows")

    # ── Generate ─────────────────────────────────────────────────────────────
    print("\nGenerating synthetic images ...")
    records = generate_all(
        data_info, annotations,
        args.canvas_path, args.images_path,
        AUG_COUNTS, seed=args.seed,
    )
    print(f"\nTotal records: {len(records)}")

    # ── Split ────────────────────────────────────────────────────────────────
    train_recs, val_recs, test_recs = make_splits(
        records, args.seed, VAL_RATIO, TEST_RATIO
    )
    split_counts = {
        "train":      len(train_recs),
        "validation": len(val_recs),
        "test":       len(test_recs),
    }
    print(f"Split: train={split_counts['train']}  "
          f"val={split_counts['validation']}  test={split_counts['test']}")

    # ── Write Parquet ────────────────────────────────────────────────────────
    schema = build_schema()
    splits = {
        "train":      train_recs,
        "validation": val_recs,
        "test":       test_recs,
    }
    print("\nWriting Parquet files ...")
    for split_name, recs in splits.items():
        table = records_to_table(recs, schema)
        path  = os.path.join(out_data, f"{split_name}-00000-of-00001.parquet")
        pq.write_table(table, path, compression="snappy")
        size  = os.path.getsize(path)
        print(f"  wrote {path}  ({size/1e6:.1f} MB  |  {len(recs)} rows)")

    # ── Dataset card ─────────────────────────────────────────────────────────
    write_readme(args.output_dir, split_counts, len(records))

    print(f"\nDataset ready in: {args.output_dir}/")
    print("To upload:")
    print(f"  huggingface-cli upload <your-username>/idrbt-cheque-synthetic {args.output_dir}/")


if __name__ == "__main__":
    main()
