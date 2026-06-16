from __future__ import annotations

import torch
import torch.nn.functional as F


def make_patch_embeddings(features: dict[str, torch.Tensor], normalize: bool = True) -> torch.Tensor:
    """Convert layer2/layer3 maps into BxNxC PatchCore embeddings."""
    if "layer2" not in features or "layer3" not in features:
        raise KeyError("Expected layer2 and layer3 features")
    f2 = features["layer2"]
    f3 = features["layer3"]
    f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    emb = torch.cat([f2, f3_up], dim=1)
    if normalize:
        emb = F.normalize(emb, p=2, dim=1)
    b, c, h, w = emb.shape
    return emb.permute(0, 2, 3, 1).reshape(b, h * w, c)


def patch_grid_shape(features: dict[str, torch.Tensor]) -> tuple[int, int]:
    f2 = features["layer2"]
    return int(f2.shape[-2]), int(f2.shape[-1])
