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
    if not grays:
        raise ValueError("grays must not be empty")
    arr = np.stack([np.ascontiguousarray(gray) for gray in grays], axis=0)
    if arr.ndim != 3:
        raise ValueError(f"Expected BxHxW grayscale batch, got {arr.shape}")
    rgb = np.repeat(arr[:, None, :, :], 3, axis=1)
    x = torch.from_numpy(np.ascontiguousarray(rgb)).float().div(255.0)
    return normalize_tensor(x) if normalize else x
