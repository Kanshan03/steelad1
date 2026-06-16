from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SimpleDecoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_ch, 1),
        )

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        y = self.net(x)
        return F.interpolate(y, size=out_hw, mode="bilinear", align_corners=False)


class APCModel(nn.Module):
    def __init__(self, backbone: nn.Module, layer2_ch: int = 512, layer3_ch: int = 1024):
        super().__init__()
        self.backbone = backbone
        fused_ch = layer2_ch + layer3_ch
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Sequential(
            nn.Linear(layer3_ch, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )
        self.seg_head = SimpleDecoder(fused_ch, 1)
        self.rec_head = SimpleDecoder(fused_ch, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        f2 = feats["layer2"]
        f3 = feats["layer3"]
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f2, f3_up], dim=1)
        out_hw = tuple(x.shape[-2:])
        cls = self.cls_head(self.cls_pool(f3).flatten(1)).squeeze(1)
        seg = self.seg_head(fused, out_hw).squeeze(1)
        rec = self.rec_head(fused, out_hw)
        return {"cls_logit": cls, "seg_logit": seg, "rec": rec, "features": feats}
