#!/usr/bin/env python3
"""
Recover the source cheque of every synthetic image and quantify leakage.

The synthetic generator (generate_synthetic_dataset.py) does not record which
real cheque each composite was built from, but it carries the source cheque's
six bounding boxes forward verbatim.  The 24 coordinates form a fingerprint
that is matched here against the HDF5 annotations to recover provenance.

Leakage definition: a synthetic TRAIN image whose field content comes from a
real cheque assigned to the VALIDATION or TEST split of the regression model
(the seeded random_split in train_resnet.py).  Training on such images would
leak test content (handwriting, signature) into the training set.

Outputs:
    hf_cheque_synthetic/provenance.csv   image_id, split, source_filename, leaks
    synthetic_exclude_ids.txt            train-split image_ids to exclude

Usage:
    .venv/bin/python synthetic_provenance.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import random_split

from cheque_det import Config, FIELD_NAMES
from cheque_det.dataset import load_annotations


def bbox_fingerprint(row, fields=FIELD_NAMES) -> tuple:
    coords = []
    for f in fields:
        v = row[f]
        if isinstance(v, dict):
            coords += [int(v["xmin"]), int(v["ymin"]), int(v["xmax"]), int(v["ymax"])]
        else:
            coords += [int(x) for x in np.array(v, dtype=int)]
    return tuple(coords)


def main():
    cfg = Config()

    # ── Real annotations + the exact split used by train_resnet.py ───────────
    ann_df  = load_annotations(cfg.anno_file, cfg.anno_key)
    n_total = len(ann_df)
    n_val   = max(1, int(n_total * cfg.val_ratio))
    n_test  = max(1, int(n_total * cfg.test_ratio))
    n_train = n_total - n_val - n_test
    gen = torch.Generator().manual_seed(cfg.seed)
    train_idx, val_idx, test_idx = random_split(
        range(n_total), [n_train, n_val, n_test], generator=gen
    )
    split_of = {}
    for name, idxs in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
        for i in list(idxs):
            split_of[ann_df.iloc[i]["filename"]] = name
    print(f"Real split: train={n_train}  val={n_val}  test={n_test}")
    print("Real val  files:", sorted(f for f, s in split_of.items() if s == "val"))
    print("Real test files:", sorted(f for f, s in split_of.items() if s == "test"))

    # ── Fingerprint index over ALL 112 H5 rows (synthetic may use any) ────────
    full_df = pd.read_hdf(cfg.anno_file, cfg.anno_key)
    fp_index = {}
    for _, row in full_df.iterrows():
        try:
            fp_index[bbox_fingerprint(row)] = row["filename"]
        except (ValueError, TypeError):
            continue  # NaN rows cannot be fingerprinted (unusable sources anyway)
    print(f"\nFingerprinted {len(fp_index)} of {len(full_df)} real cheques")

    # ── Match synthetic records ───────────────────────────────────────────────
    records, unmatched = [], 0
    for split in ["train", "validation", "test"]:
        sdf = pd.read_parquet(f"hf_cheque_synthetic/data/{split}-00000-of-00001.parquet")
        for _, row in sdf.iterrows():
            src = fp_index.get(bbox_fingerprint(row))
            if src is None:
                unmatched += 1
            leaks = split_of.get(src, "-") if src else "?"
            records.append({
                "image_id":        row["image_id"],
                "split":           split,
                "source_filename": src or "UNMATCHED",
                "source_in_real_split": leaks,
            })
    prov = pd.DataFrame(records)
    prov.to_csv("hf_cheque_synthetic/provenance.csv", index=False)
    print(f"Matched {len(prov) - unmatched}/{len(prov)} synthetic images "
          f"({unmatched} unmatched)")

    # ── Leakage report ────────────────────────────────────────────────────────
    print("\nSynthetic images by source's real-split membership:")
    print(prov.groupby(["split", "source_in_real_split"]).size().unstack(fill_value=0))

    leak = prov[(prov.split == "train") &
                (prov.source_in_real_split.isin(["val", "test"]))]
    leak_ids = leak["image_id"].tolist()
    with open("synthetic_exclude_ids.txt", "w") as f:
        f.write("\n".join(leak_ids) + "\n")
    print(f"\nLeaking train images (source in real val/test): {len(leak_ids)} "
          f"of {len(prov[prov.split == 'train'])}")
    print("→ synthetic_exclude_ids.txt")


if __name__ == "__main__":
    main()
