from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from steelad.data.roi import ValidROI


def patch_scores_to_anomaly_map(
    patch_scores: torch.Tensor,
    grid_hw: tuple[int, int],
    out_hw: tuple[int, int],
    gaussian_sigma: float = 4.0,
) -> np.ndarray:
    gh, gw = grid_hw
    scores = patch_scores.reshape(1, 1, gh, gw).float()
    up = F.interpolate(scores, size=out_hw, mode="bilinear", align_corners=False)
    amap = up.squeeze().detach().cpu().numpy().astype(np.float32)
    if gaussian_sigma > 0:
        amap = gaussian_filter(amap, sigma=gaussian_sigma)
    return amap


def patch_scores_to_anomaly_maps(
    patch_scores: torch.Tensor,
    grid_hw: tuple[int, int],
    out_hw: tuple[int, int],
    gaussian_sigma: float = 4.0,
) -> list[np.ndarray]:
    gh, gw = grid_hw
    if patch_scores.ndim == 1:
        patch_scores = patch_scores.unsqueeze(0)
    if patch_scores.ndim != 2:
        raise ValueError(f"Expected BxN patch scores, got shape={tuple(patch_scores.shape)}")
    scores = patch_scores.reshape(patch_scores.shape[0], 1, gh, gw).float()
    up = F.interpolate(scores, size=out_hw, mode="bilinear", align_corners=False)
    maps = up.squeeze(1).detach().cpu().numpy().astype(np.float32)
    if gaussian_sigma > 0:
        maps = np.stack([gaussian_filter(amap, sigma=gaussian_sigma) for amap in maps], axis=0).astype(np.float32)
    return list(maps)


def robust_normalize_map(amap: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo = float(np.quantile(amap, 0.01))
    hi = float(np.quantile(amap, 0.999))
    # Keep values above the robust high percentile for proposal ranking.
    return np.maximum((amap - lo) / max(hi - lo, eps), 0.0).astype(np.float32)


def photometric_anomaly_map(
    gray: np.ndarray,
    roi: ValidROI,
    gaussian_sigma: float = 31.0,
    dark_weight: float = 1.0,
    bright_weight: float = 0.6,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
) -> np.ndarray:
    """Local grayscale contrast anomaly map for visible dark/bright steel defects."""
    gray_f = gray.astype(np.float32)
    residual = np.zeros_like(gray_f, dtype=np.float32)
    crop = gray_f[roi.y1 : roi.y2, roi.x1 : roi.x2]
    if crop.size == 0:
        return residual

    background = cv2.GaussianBlur(
        crop,
        (0, 0),
        sigmaX=gaussian_sigma,
        sigmaY=gaussian_sigma,
        borderType=cv2.BORDER_REFLECT101,
    )
    dark = np.maximum(background - crop, 0.0) * float(dark_weight)
    bright = np.maximum(crop - background, 0.0) * float(bright_weight)
    residual_crop = np.maximum(dark, bright).astype(np.float32)

    values = residual_crop.reshape(-1)
    if values.size == 0:
        return residual
    lo = float(np.quantile(values, low_quantile))
    hi = float(np.quantile(values, high_quantile))
    normalized_crop = np.maximum((residual_crop - lo) / max(hi - lo, eps), 0.0)
    residual[roi.y1 : roi.y2, roi.x1 : roi.x2] = normalized_crop
    return residual.astype(np.float32)


def small_contrast_anomaly_map(
    gray: np.ndarray,
    roi: ValidROI,
    kernel_px: int = 17,
    dark_weight: float = 0.8,
    bright_weight: float = 1.0,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
) -> np.ndarray:
    """Small-scale contrast map for tiny shallow bright/dark defects."""
    gray_f = gray.astype(np.float32)
    residual = np.zeros_like(gray_f, dtype=np.float32)
    crop = gray_f[roi.y1 : roi.y2, roi.x1 : roi.x2]
    if crop.size == 0:
        return residual

    kernel_px = max(3, int(kernel_px))
    kernel_px += 1 - kernel_px % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    bright = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, kernel) * float(bright_weight)
    dark = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, kernel) * float(dark_weight)
    residual_crop = np.maximum(bright, dark).astype(np.float32)

    values = residual_crop.reshape(-1)
    if values.size == 0:
        return residual
    lo = float(np.quantile(values, low_quantile))
    hi = float(np.quantile(values, high_quantile))
    normalized_crop = np.maximum((residual_crop - lo) / max(hi - lo, eps), 0.0)
    residual[roi.y1 : roi.y2, roi.x1 : roi.x2] = normalized_crop
    return residual.astype(np.float32)
