#!/usr/bin/env python3
"""
Build the IDRBT Cheque Annotations HuggingFace dataset from Pascal VOC XML files.

Source  : ../300/*.xml  (Pascal VOC annotations, one per cheque image)
Output  : hf_cheque_dataset/data/{train,validation,test}-*.parquet

No images are included – only bounding-box annotations and image metadata
(filename, width, height).  This allows the dataset to be published
independently of the proprietary TIFF images.

Usage:
    .venv/bin/python3.12 prepare_hf_dataset.py
    .venv/bin/python3.12 prepare_hf_dataset.py --xml-dir ../300 --output-dir hf_cheque_dataset
"""

import argparse
import glob
import os
import random

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xmltodict


FIELD_NAMES = ["date", "amount", "ifsc", "acno", "sign", "name"]
SEED        = 42
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
XML_DIR     = "../300"
OUTPUT_DIR  = "hf_cheque_dataset"


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_xml(xml_path: str) -> dict:
    """Parse a single Pascal VOC XML file into a flat record."""
    with open(xml_path, encoding="utf-8") as f:
        data = xmltodict.parse(f.read())

    ann  = data["annotation"]
    size = ann["size"]
    objs = ann.get("object", [])
    if isinstance(objs, dict):
        objs = [objs]

    # Map field name → bounding box
    boxes = {}
    for obj in objs:
        name = obj["name"].lower().strip()
        bb   = obj["bndbox"]
        boxes[name] = {
            "xmin": int(bb["xmin"]),
            "ymin": int(bb["ymin"]),
            "xmax": int(bb["xmax"]),
            "ymax": int(bb["ymax"]),
        }

    record = {
        "image_id":     os.path.splitext(ann["filename"])[0],
        "filename":     ann["filename"],
        "image_width":  int(size["width"]),
        "image_height": int(size["height"]),
    }

    # Add each field's bbox; mark as None if absent in the XML
    for field in FIELD_NAMES:
        record[field] = boxes.get(field)

    return record


def build_dataframe(xml_dir: str) -> pd.DataFrame:
    """Parse all XML files and return a DataFrame sorted by image_id."""
    xml_files = sorted(glob.glob(os.path.join(xml_dir, "*.xml")))
    if not xml_files:
        raise FileNotFoundError(f"No *.xml files found in {xml_dir}")

    records = []
    skipped = 0
    for path in xml_files:
        rec = parse_xml(path)
        # Skip records missing any of the 6 required fields
        if any(rec[f] is None for f in FIELD_NAMES):
            skipped += 1
            continue
        records.append(rec)

    print(f"Parsed  : {len(xml_files)} XML files")
    print(f"Complete: {len(records)} records  |  skipped (missing fields): {skipped}")
    return pd.DataFrame(records)


# ── Schema ────────────────────────────────────────────────────────────────────

def _bbox_type() -> pa.StructType:
    return pa.struct([
        pa.field("xmin", pa.int32()),
        pa.field("ymin", pa.int32()),
        pa.field("xmax", pa.int32()),
        pa.field("ymax", pa.int32()),
    ])


def build_schema() -> pa.Schema:
    bbox = _bbox_type()
    fields = [
        pa.field("image_id",     pa.string()),
        pa.field("filename",     pa.string()),
        pa.field("image_width",  pa.int32()),
        pa.field("image_height", pa.int32()),
    ]
    for name in FIELD_NAMES:
        fields.append(pa.field(name, bbox))
    return pa.schema(fields)


def df_to_table(df: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    """Convert DataFrame to PyArrow Table with proper struct columns."""
    arrays = [
        pa.array(df["image_id"].tolist(),     type=pa.string()),
        pa.array(df["filename"].tolist(),      type=pa.string()),
        pa.array(df["image_width"].tolist(),   type=pa.int32()),
        pa.array(df["image_height"].tolist(),  type=pa.int32()),
    ]
    bbox = _bbox_type()
    for name in FIELD_NAMES:
        arrays.append(pa.array(df[name].tolist(), type=bbox))
    return pa.table(arrays, schema=schema)


# ── Splits ────────────────────────────────────────────────────────────────────

def make_splits(df: pd.DataFrame, seed: int, val_ratio: float, test_ratio: float):
    indices = list(range(len(df)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_test = max(1, round(len(df) * test_ratio))
    n_val  = max(1, round(len(df) * val_ratio))

    test_idx  = indices[:n_test]
    val_idx   = indices[n_test:n_test + n_val]
    train_idx = indices[n_test + n_val:]

    return (
        df.iloc[train_idx].reset_index(drop=True),
        df.iloc[val_idx].reset_index(drop=True),
        df.iloc[test_idx].reset_index(drop=True),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--xml-dir",    default=XML_DIR)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--seed",       type=int, default=SEED)
    args = p.parse_args()

    out_data = os.path.join(args.output_dir, "data")
    os.makedirs(out_data, exist_ok=True)

    df     = build_dataframe(args.xml_dir)
    schema = build_schema()

    train_df, val_df, test_df = make_splits(df, args.seed, VAL_RATIO, TEST_RATIO)
    print(f"Split   : train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    splits = {
        "train":      train_df,
        "validation": val_df,
        "test":       test_df,
    }

    for split_name, split_df in splits.items():
        table = df_to_table(split_df, schema)
        path  = os.path.join(out_data, f"{split_name}-00000-of-00001.parquet")
        pq.write_table(table, path, compression="snappy")
        size  = os.path.getsize(path)
        print(f"  wrote {path}  ({size/1024:.1f} KB  |  {len(split_df)} rows)")

    # Also write a combined CSV for human inspection
    csv_path = os.path.join(args.output_dir, "cheque_annotations.csv")
    flat_rows = []
    for split_name, split_df in splits.items():
        for _, row in split_df.iterrows():
            flat = {
                "split":        split_name,
                "image_id":     row["image_id"],
                "filename":     row["filename"],
                "image_width":  row["image_width"],
                "image_height": row["image_height"],
            }
            for field in FIELD_NAMES:
                bb = row[field]
                flat[f"{field}_xmin"] = bb["xmin"]
                flat[f"{field}_ymin"] = bb["ymin"]
                flat[f"{field}_xmax"] = bb["xmax"]
                flat[f"{field}_ymax"] = bb["ymax"]
            flat_rows.append(flat)
    pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
    print(f"  wrote {csv_path}")

    print(f"\nDataset ready in: {args.output_dir}/")
    print("To upload:")
    print(f"  huggingface-cli upload <your-username>/idrbt-cheque-annotations {args.output_dir}/")


if __name__ == "__main__":
    main()
