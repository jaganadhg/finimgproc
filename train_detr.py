#!/usr/bin/env python3
"""
Train DETR on the IDRBT cheque dataset and save the fine-tuned model.

Usage (from project root):
    .venv/bin/python3.12 train_detr.py
"""

import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')           # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageDraw
from transformers import DetrForObjectDetection, DetrImageProcessor

# ── Config ─────────────────────────────────────────────────────────────────
IMAGE_DIR   = '../300'
ANNO_FILE   = 'data/ch_data03012020.h5'
ANNO_KEY    = 'annotation'
MODEL_ID    = 'facebook/detr-resnet-50'
SAVE_DIR    = 'models/detr_cheque'

FIELD_NAMES = ['date', 'amount', 'ifsc', 'acno', 'sign', 'name']
NUM_CLASSES = len(FIELD_NAMES)
ID2LABEL    = {i: f for i, f in enumerate(FIELD_NAMES)}
LABEL2ID    = {f: i for i, f in enumerate(FIELD_NAMES)}
COLORS      = ['red', 'blue', 'green', 'orange', 'purple', 'brown']

BATCH_SIZE  = 2
NUM_EPOCHS  = 5
LR          = 1e-4
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f'torch   : {torch.__version__}')
print(f'device  : {DEVICE}')

# ── Annotations ─────────────────────────────────────────────────────────────
anno_data = pd.read_hdf(ANNO_FILE, ANNO_KEY)
print(f'Annotations: {anno_data.shape}')


# ── Dataset ──────────────────────────────────────────────────────────────────
class ChequeDetrDataset(Dataset):
    """One cheque image → 6 bounding boxes (date, amount, ifsc, acno, sign, name).

    Boxes are in DETR/COCO format: [cx, cy, w, h] normalised to [0, 1].
    """

    def __init__(self, ann_df: pd.DataFrame, image_dir: str):
        self.ann = ann_df.reset_index(drop=True)
        self.image_dir = image_dir

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, idx):
        row = self.ann.iloc[idx]
        img = Image.open(os.path.join(self.image_dir, row['filename'])).convert('RGB')
        w, h = img.size

        boxes, labels = [], []
        for label_id, field in enumerate(FIELD_NAMES):
            xmin, ymin, xmax, ymax = row[field].astype(float)
            cx = (xmin + xmax) / (2.0 * w)
            cy = (ymin + ymax) / (2.0 * h)
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            boxes.append([cx, cy, bw, bh])
            labels.append(label_id)

        target = {
            'class_labels': torch.tensor(labels, dtype=torch.long),
            'boxes':        torch.tensor(boxes,  dtype=torch.float32),
        }
        return img, target


ds = ChequeDetrDataset(anno_data, IMAGE_DIR)
img0, tgt0 = ds[0]
print(f'Dataset size : {len(ds)}')
print(f'Image size   : {img0.size}')
print(f'Boxes shape  : {tgt0["boxes"].shape}')


# ── Model & processor ────────────────────────────────────────────────────────
processor = DetrImageProcessor.from_pretrained(MODEL_ID)

model = DetrForObjectDetection.from_pretrained(
    MODEL_ID,
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,
)
model.config.id2label = ID2LABEL
model.config.label2id = LABEL2ID
model.to(DEVICE)
print(f'Model loaded  : {MODEL_ID}  →  {NUM_CLASSES} classes')


# ── DataLoader ───────────────────────────────────────────────────────────────
def collate_fn(batch):
    imgs, targets = zip(*batch)
    encoding = processor(images=list(imgs), return_tensors='pt')
    encoding['labels'] = list(targets)
    return encoding


n_total = len(ds)
n_train = int(0.9 * n_total)
train_ds, val_ds = torch.utils.data.random_split(
    ds, [n_train, n_total - n_train],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  collate_fn=collate_fn)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
print(f'Train batches: {len(train_loader)},  Val batches: {len(val_loader)}')


# ── Training ─────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

train_losses, val_losses = [], []

for epoch in range(1, NUM_EPOCHS + 1):
    # train
    model.train()
    epoch_loss = 0.0
    for batch in train_loader:
        pixel_values = batch['pixel_values'].to(DEVICE)
        pixel_mask   = batch['pixel_mask'].to(DEVICE)
        labels = [{k: v.to(DEVICE) for k, v in t.items()} for t in batch['labels']]

        outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        epoch_loss += loss.item()

    avg_train = epoch_loss / len(train_loader)
    train_losses.append(avg_train)

    # validate
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch['pixel_values'].to(DEVICE)
            pixel_mask   = batch['pixel_mask'].to(DEVICE)
            labels = [{k: v.to(DEVICE) for k, v in t.items()} for t in batch['labels']]
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
            val_loss += outputs.loss.item()

    avg_val = val_loss / len(val_loader)
    val_losses.append(avg_val)
    print(f'[Epoch {epoch}/{NUM_EPOCHS}]  train loss: {avg_train:.4f}  val loss: {avg_val:.4f}')

print('Training complete.')


# ── Loss curve ───────────────────────────────────────────────────────────────
os.makedirs(SAVE_DIR, exist_ok=True)
plt.figure(figsize=(8, 4))
plt.plot(train_losses, label='train')
plt.plot(val_losses,   label='val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('DETR Training Loss')
plt.legend()
plt.tight_layout()
loss_plot_path = os.path.join(SAVE_DIR, 'loss_curve.png')
plt.savefig(loss_plot_path)
print(f'Loss curve saved to {loss_plot_path}')


# ── Quick inference on one val image ─────────────────────────────────────────
SCORE_THRESHOLD = 0.3

sample_row = anno_data.iloc[val_ds.indices[0]]
sample_img = Image.open(os.path.join(IMAGE_DIR, sample_row['filename'])).convert('RGB')

inputs = processor(images=sample_img, return_tensors='pt').to(DEVICE)
model.eval()
with torch.no_grad():
    outputs = model(**inputs)

target_sizes = torch.tensor([sample_img.size[::-1]])
results = processor.post_process_object_detection(
    outputs, threshold=SCORE_THRESHOLD, target_sizes=target_sizes
)[0]

print(f'\nInference on: {sample_row["filename"]}')
print(f'Detected {len(results["scores"])} objects (score > {SCORE_THRESHOLD})')
for score, label, box in zip(results['scores'], results['labels'], results['boxes']):
    print(f'  {ID2LABEL[label.item()]:8s}  score={score:.3f}  box={[round(v, 1) for v in box.tolist()]}')

# draw and save prediction image
img_out = sample_img.copy()
d = ImageDraw.Draw(img_out)
for score, label, box in zip(results['scores'], results['labels'], results['boxes']):
    box = box.tolist()
    label_name = ID2LABEL.get(label.item(), str(label.item()))
    color = COLORS[label.item() % len(COLORS)]
    d.rectangle(box, outline=color, width=3)
    d.text((box[0], max(0, box[1] - 12)), f'{label_name}: {score:.2f}', fill=color)

pred_img_path = os.path.join(SAVE_DIR, 'sample_prediction.png')
img_out.save(pred_img_path)
print(f'Sample prediction saved to {pred_img_path}')


# ── Save model ───────────────────────────────────────────────────────────────
model.save_pretrained(SAVE_DIR)
processor.save_pretrained(SAVE_DIR)
print(f'\nModel and processor saved to: {SAVE_DIR}')
