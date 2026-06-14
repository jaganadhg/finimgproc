#!/usr/bin/env python3
"""
Export the trained ChequeRegressor to a HuggingFace-compatible artifact directory.

Generates in hf_cheque_regressor/:
    config.json              – ChequeRegressorConfig (model hyperparameters)
    model.safetensors        – Model weights in safetensors format
    preprocessor_config.json – ChequeImageProcessor settings
    tokenizer_config.json    – (stub, required by some HF tools)

Usage:
    .venv/bin/python3.12 export_to_hf.py
    .venv/bin/python3.12 export_to_hf.py --checkpoint models/resnet_cheque_v3/best_model.pth
"""

import argparse
import json
import os
import sys

import torch

# Add hf_cheque_regressor to path so we can import the classes
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "hf_cheque_regressor"))
from modeling_cheque_regressor import ChequeRegressorConfig, ChequeRegressorModel
from image_processing_cheque   import ChequeImageProcessor

CHECKPOINT = "models/resnet_cheque_v3/best_model.pth"
OUTPUT_DIR = "hf_cheque_regressor"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    return p.parse_args()


def main():
    args  = parse_args()
    ckpt  = args.checkpoint
    outdir = args.output_dir
    os.makedirs(outdir, exist_ok=True)

    print(f"Checkpoint : {ckpt}")
    print(f"Output dir : {outdir}")

    # ── 1. Build config ───────────────────────────────────────────────────────
    config = ChequeRegressorConfig(
        backbone        = "resnet50",
        num_fields      = 6,
        field_names     = ["date", "amount", "ifsc", "acno", "sign", "name"],
        img_height      = 512,
        img_width       = 1024,
        pool_size       = [4, 2],
        proj_channels   = 128,
        head_hidden_dim = 512,
        dropout         = 0.3,
        image_mean      = [0.485, 0.456, 0.406],
        image_std       = [0.229, 0.224, 0.225],
        # HuggingFace standard fields
        architectures   = ["ChequeRegressorModel"],
        model_type      = "cheque_regressor",
    )
    config.save_pretrained(outdir)
    print(f"  ✓ config.json")

    # ── 2. Load weights into model and save as safetensors ───────────────────
    device = torch.device("cpu")    # always export on CPU
    model  = ChequeRegressorModel(config)
    state  = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()
    model.save_pretrained(outdir, safe_serialization=True)
    print(f"  ✓ model.safetensors")

    # ── 3. Image processor ────────────────────────────────────────────────────
    processor = ChequeImageProcessor(
        img_height   = config.img_height,
        img_width    = config.img_width,
        image_mean   = config.image_mean,
        image_std    = config.image_std,
        do_resize    = True,
        do_normalize = True,
    )
    processor.save_pretrained(outdir)
    print(f"  ✓ preprocessor_config.json")

    # ── 4. Sanity check – run a dummy forward pass ────────────────────────────
    dummy = torch.zeros(1, 3, config.img_height, config.img_width)
    with torch.no_grad():
        out = model(pixel_values=dummy)
    assert out.boxes.shape == (1, config.num_fields, 4), \
        f"Unexpected output shape: {out.boxes.shape}"
    assert out.boxes.min() >= 0.0 and out.boxes.max() <= 1.0, \
        "Box coordinates outside [0, 1]"
    print(f"  ✓ forward pass sanity check  "
          f"(output: {tuple(out.boxes.shape)}, "
          f"range [{out.boxes.min():.3f}, {out.boxes.max():.3f}])")

    # ── 5. Verify reload ──────────────────────────────────────────────────────
    loaded_cfg   = ChequeRegressorConfig.from_pretrained(outdir)
    loaded_model = ChequeRegressorModel.from_pretrained(outdir)
    loaded_model.eval()
    with torch.no_grad():
        out2 = loaded_model(pixel_values=dummy)
    assert torch.allclose(out.boxes, out2.boxes, atol=1e-5), \
        "Reload verification failed: outputs differ"
    print(f"  ✓ reload verification passed")

    # ── 6. Print artifact manifest ─────────────────────────────────────────────
    print(f"\nArtifacts written to: {outdir}/")
    for fname in sorted(os.listdir(outdir)):
        fpath = os.path.join(outdir, fname)
        size  = os.path.getsize(fpath)
        print(f"  {fname:<40s}  {size/1e6:6.2f} MB")

    print("\nReady to upload:")
    print(f"  huggingface-cli upload <your-username>/cheque-field-regressor {outdir}/")


if __name__ == "__main__":
    main()
