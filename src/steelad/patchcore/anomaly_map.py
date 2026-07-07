from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from steelad.data.roi import ValidROI
from steelad.utils.array_stats import linear_quantile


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
        maps = gaussian_filter(maps, sigma=(0.0, gaussian_sigma, gaussian_sigma)).astype(np.float32)
    return list(maps)


def robust_normalize_map(amap: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo = linear_quantile(amap, 0.01)
    hi = linear_quantile(amap, 0.999)
    # Keep values above the robust high percentile for proposal ranking.
    return np.maximum((amap - lo) / max(hi - lo, eps), 0.0).astype(np.float32)


def photometric_anomaly_crop(
    gray: np.ndarray,
    roi: ValidROI,
    gaussian_sigma: float = 31.0,
    dark_weight: float = 1.0,
    bright_weight: float = 0.6,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
) -> np.ndarray:
    """Local grayscale contrast anomaly crop for visible dark/bright steel defects."""
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    if crop.size == 0:
        return crop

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
        return residual_crop
    lo = linear_quantile(values, low_quantile)
    hi = linear_quantile(values, high_quantile)
    return np.maximum((residual_crop - lo) / max(hi - lo, eps), 0.0).astype(np.float32)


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
    residual = np.zeros_like(gray, dtype=np.float32)
    normalized_crop = photometric_anomaly_crop(
        gray,
        roi,
        gaussian_sigma=gaussian_sigma,
        dark_weight=dark_weight,
        bright_weight=bright_weight,
        low_quantile=low_quantile,
        high_quantile=high_quantile,
        eps=eps,
    )
    if normalized_crop.size == 0:
        return residual
    residual[roi.y1 : roi.y2, roi.x1 : roi.x2] = normalized_crop
    return residual.astype(np.float32)


def small_contrast_anomaly_crop(
    gray: np.ndarray,
    roi: ValidROI,
    kernel_px: int = 17,
    dark_weight: float = 0.8,
    bright_weight: float = 1.0,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
) -> np.ndarray:
    """Small-scale contrast crop for tiny shallow bright/dark defects."""
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    if crop.size == 0:
        return crop

    kernel_px = max(3, int(kernel_px))
    kernel_px += 1 - kernel_px % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    bright = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, kernel) * float(bright_weight)
    dark = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, kernel) * float(dark_weight)
    residual_crop = np.maximum(bright, dark).astype(np.float32)

    values = residual_crop.reshape(-1)
    if values.size == 0:
        return residual_crop
    lo = linear_quantile(values, low_quantile)
    hi = linear_quantile(values, high_quantile)
    return np.maximum((residual_crop - lo) / max(hi - lo, eps), 0.0).astype(np.float32)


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
    residual = np.zeros_like(gray, dtype=np.float32)
    normalized_crop = small_contrast_anomaly_crop(
        gray,
        roi,
        kernel_px=kernel_px,
        dark_weight=dark_weight,
        bright_weight=bright_weight,
        low_quantile=low_quantile,
        high_quantile=high_quantile,
        eps=eps,
    )
    if normalized_crop.size == 0:
        return residual
    residual[roi.y1 : roi.y2, roi.x1 : roi.x2] = normalized_crop
    return residual.astype(np.float32)
