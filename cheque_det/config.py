"""Training and inference configuration for the cheque regression pipeline."""
from dataclasses import dataclass


@dataclass
class Config:
    # ── Data ───────────────────────────────────────────────────────────────────
    image_dir: str = "../300"
    anno_file: str = "data/ch_data03012020.h5"
    anno_key:  str = "annotation"

    # Input size fed to ResNet (cheques are ~2:1 landscape; keep that ratio)
    # 1024×512 gives more pixels for small fields like ifsc compared to 800×400
    img_width:  int = 1024
    img_height: int = 512

    # ── Splits ─────────────────────────────────────────────────────────────────
    val_ratio:  float = 0.1   # ~11 images
    test_ratio: float = 0.1   # ~11 images
    seed:       int   = 42

    # ── Training ───────────────────────────────────────────────────────────────
    batch_size:  int   = 4     # conservative for GTX 1060 6GB with 1024×512 images
    num_epochs:  int   = 150
    num_workers: int   = 2

    # Adam with cosine-annealing works well for regression fine-tuning
    lr:            float = 1e-4
    weight_decay:  float = 1e-4

    # ── Output ─────────────────────────────────────────────────────────────────
    save_dir: str = "models/resnet_cheque_v3"

    # ── Evaluation ─────────────────────────────────────────────────────────────
    iou_threshold: float = 0.5   # threshold for "correct" detection
