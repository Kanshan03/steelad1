from __future__ import annotations

import numpy as np
import torch

from steelad.data.image_io import gray_to_rgb

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize_tensor(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def rgb_to_tensor(rgb: np.ndarray, normalize: bool = True) -> torch.Tensor:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got {rgb.shape}")
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return normalize_tensor(x) if normalize else x


def gray_to_tensor(gray: np.ndarray, normalize: bool = True) -> torch.Tensor:
    return rgb_to_tensor(gray_to_rgb(gray), normalize=normalize)


def batch_gray_to_tensor(grays: list[np.ndarray], normalize: bool = True) -> torch.Tensor:
    tensors = [gray_to_tensor(gray, normalize=normalize).squeeze(0) for gray in grays]
    return torch.stack(tensors, dim=0)
