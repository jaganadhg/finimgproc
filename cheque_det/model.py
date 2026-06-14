"""
ChequeRegressor v3 – Multi-scale spatial ResNet-50 backbone.

Problem with v1/v2: Global Average Pool (GAP) collapses the entire feature
map to a single vector, discarding all spatial layout information.  For
cheque fields, layout is highly informative (date is always top-right, name
spans the full width, ifsc is mid-left, etc.).

Fix: replace GAP with a **multi-scale spatial pool**:
  • layer3 output (1024-ch, stride=16) projected → 128-ch, pooled to (4, 2)
  • layer4 output (2048-ch, stride=32) projected → 128-ch, pooled to (4, 2)
  → Concatenated spatial feature: 128 × 4 × 2 × 2 = 2048-d

At 1024×512 input this gives a 4×2 spatial grid, meaning the model retains
coarse positional awareness (left/right, top/bottom quadrant), which is
sufficient to disambiguate all six cheque field locations.

Parameters: ~24.6M total, ~1.6M trainable (head only during warm-up).
"""

import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

from .dataset import NUM_FIELDS


class ChequeRegressor(nn.Module):
    """Multi-scale spatial ResNet-50 regression head.

    Args:
        pretrained      : Load ImageNet weights for the backbone.
        freeze_backbone : If True, freeze all backbone weights (head warm-up).
        num_fields      : Number of bounding boxes to predict (default 6).
        dropout         : Dropout rate in the regression head.
    """

    def __init__(
        self,
        pretrained:      bool  = True,
        freeze_backbone: bool  = False,
        num_fields:      int   = NUM_FIELDS,
        dropout:         float = 0.3,
    ):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        bb = resnet50(weights=weights)

        # ── Backbone stages (no final avgpool / fc) ───────────────────────────
        self.stem   = nn.Sequential(bb.conv1, bb.bn1, bb.relu, bb.maxpool)
        self.layer1 = bb.layer1   # stride=4,  256-ch
        self.layer2 = bb.layer2   # stride=8,  512-ch
        self.layer3 = bb.layer3   # stride=16, 1024-ch  ← scale A
        self.layer4 = bb.layer4   # stride=32, 2048-ch  ← scale B

        if freeze_backbone:
            for m in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
                for p in m.parameters():
                    p.requires_grad = False

        # ── Channel projection (reduce before pooling to save params) ─────────
        self.proj3 = nn.Sequential(nn.Conv2d(1024, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.proj4 = nn.Sequential(nn.Conv2d(2048, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True))

        # ── Spatial pool: keep a 4×2 grid (horizontal × vertical) ────────────
        # At 1024×512 input: layer3→64×32, layer4→32×16, both pool → 4×2
        # This grid preserves left/right and top/bottom positional signals.
        self.spatial_pool = nn.AdaptiveAvgPool2d((4, 2))

        # Feature dim: 2 scales × 128ch × 4 × 2 = 2048
        feat_dim = 2 * 128 * 4 * 2   # 2048

        # ── Regression head ───────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_fields * 4),
            nn.Sigmoid(),                       # normalised coords ∈ (0, 1)
        )
        self.num_fields = num_fields

        # Initialise head and projection weights
        for m in list(self.head.modules()) + list(self.proj3.modules()) + list(self.proj4.modules()):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] float32, ImageNet-normalised

        Returns:
            boxes: [B, num_fields, 4]  normalised [xmin, ymin, xmax, ymax]
        """
        x  = self.stem(x)
        x  = self.layer1(x)
        x  = self.layer2(x)
        f3 = self.layer3(x)             # [B, 1024, H/16, W/16]
        f4 = self.layer4(f3)            # [B, 2048, H/32, W/32]

        # Project + spatial pool
        p3 = self.spatial_pool(self.proj3(f3))   # [B, 128, 4, 2]
        p4 = self.spatial_pool(self.proj4(f4))   # [B, 128, 4, 2]

        feat = torch.cat([p3, p4], dim=1)         # [B, 256, 4, 2]
        return self.head(feat).view(-1, self.num_fields, 4)


def build_model(
    pretrained:      bool  = True,
    freeze_backbone: bool  = False,
    dropout:         float = 0.3,
) -> ChequeRegressor:
    return ChequeRegressor(
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> dict:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
