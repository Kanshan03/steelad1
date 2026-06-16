from __future__ import annotations

import random

import numpy as np


def cutpaste_gray(
    gray: np.ndarray,
    min_patch_ratio: float = 0.02,
    max_patch_ratio: float = 0.18,
) -> tuple[np.ndarray, np.ndarray]:
    """Copy a random patch from the image to another location and return a pseudo mask."""
    if gray.ndim != 2:
        raise ValueError(f"Expected HxW gray image, got {gray.shape}")
    h, w = gray.shape
    area = h * w
    patch_area = random.uniform(min_patch_ratio, max_patch_ratio) * area
    aspect = random.uniform(0.2, 5.0)
    ph = int(max(4, min(h // 2, (patch_area / aspect) ** 0.5)))
    pw = int(max(4, min(w // 2, ph * aspect)))

    sx = random.randint(0, max(0, w - pw))
    sy = random.randint(0, max(0, h - ph))
    dx = random.randint(0, max(0, w - pw))
    dy = random.randint(0, max(0, h - ph))

    out = gray.copy()
    patch = gray[sy : sy + ph, sx : sx + pw].copy()
    gain = random.uniform(0.85, 1.15)
    bias = random.uniform(-12, 12)
    patch = np.clip(patch.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    out[dy : dy + ph, dx : dx + pw] = patch

    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[dy : dy + ph, dx : dx + pw] = 1
    return out, mask
