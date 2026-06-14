#!/usr/bin/env python3
"""Cross-annotator agreement between our annotations and an independent
community annotation of the same IDRBT cheques (Table in Section III-E).

The community annotations (SuperAnnotate JSON, one file per cheque) come from
https://github.com/pranavmp-10-000/ChequeDetection (Annotations/). Download
that folder and pass its path with --community-dir.

Field map (community -> ours): DateIss->date, Amt->amount, AcNo->acno,
ReceiverName->name. The community set has no ifsc/sign counterpart.

Usage:
    .venv/bin/python paper/annotation_agreement.py \\
        --community-dir /path/to/ChequeDetection/Annotations
Run from the repo root.
"""

import argparse
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

CLSMAP = {"DateIss": "date", "Amt": "amount", "AcNo": "acno", "ReceiverName": "name"}
SHARED = ["date", "amount", "acno", "name"]
PARQUET_GLOB = "hf_cheque_dataset/data/*.parquet"


def stem(name: str) -> str:
    return re.sub(r"\.(tif|png)$", "", str(name), flags=re.I).strip()


def iou(a, b):
    ax1, ay1, ax2, ay2 = min(a[0], a[2]), min(a[1], a[3]), max(a[0], a[2]), max(a[1], a[3])
    bx1, by1, bx2, by2 = min(b[0], b[2]), min(b[1], b[3]), max(b[0], b[2]), max(b[1], b[3])
    ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--community-dir", required=True,
                    help="Folder of SuperAnnotate *.png.json files")
    args = ap.parse_args()

    ours = {}
    for f in glob.glob(PARQUET_GLOB):
        for _, r in pd.read_parquet(f).iterrows():
            rec = {}
            for fld in SHARED:
                bb = r[fld]
                rec[fld] = [float(bb["xmin"]), float(bb["ymin"]),
                            float(bb["xmax"]), float(bb["ymax"])]
            ours[stem(r["filename"])] = rec

    theirs = {}
    for jf in glob.glob(os.path.join(args.community_dir, "*.png.json")):
        d = json.load(open(jf))
        boxes = {}
        for ins in d.get("instances", []):
            cn = ins.get("className")
            if cn in CLSMAP and ins.get("type") == "bbox":
                p = ins["points"]
                boxes[CLSMAP[cn]] = [p["x1"], p["y1"], p["x2"], p["y2"]]
        theirs[stem(os.path.basename(jf)[:-5])] = boxes

    matched = [s for s in ours if s in theirs]
    print(f"matched images: {len(matched)}")

    per = {f: [] for f in SHARED}
    for s in matched:
        for f in SHARED:
            if f in theirs[s]:
                per[f].append(iou(ours[s][f], theirs[s][f]))

    print(f"\n{'field':8s} {'n':>4s} {'meanIoU':>8s} {'medIoU':>7s} {'%>=0.5':>7s}")
    allv = []
    for f in SHARED:
        v = per[f]; allv += v
        pct = 100 * sum(x >= 0.5 for x in v) / len(v)
        print(f"{f:8s} {len(v):4d} {st.mean(v):8.3f} {st.median(v):7.3f} {pct:6.1f}")
    pct = 100 * sum(x >= 0.5 for x in allv) / len(allv)
    print(f"{'All':8s} {len(allv):4d} {st.mean(allv):8.3f} {st.median(allv):7.3f} {pct:6.1f}")


if __name__ == "__main__":
    main()
