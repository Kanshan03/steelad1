from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from steelad.data.roi import ValidROI
from steelad.utils.array_stats import linear_quantile


def normalize_map_rebuild_backend(backend: str | None) -> str:
    return str(backend or "cpu_scipy").strip().lower()


def map_rebuild_backend_for_device(requested_backend: str | None, device_type: str) -> tuple[str, str | None]:
    requested = normalize_map_rebuild_backend(requested_backend)
    if requested in {"gpu_fused", "torch_gpu"} and str(device_type).lower() != "cuda":
        return "cpu_scipy", f"{requested} requires CUDA device; using cpu_scipy"
    return requested, None


def _torch_gaussian_kernel1d(
    sigma: float,
    *,
    device: torch.device,
    dtype: torch.dtype,
    truncate: float = 4.0,
) -> torch.Tensor:
    radius = max(1, int(float(truncate) * float(sigma) + 0.5))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    kernel = torch.exp(-(x * x) / (2.0 * float(sigma) * float(sigma)))
    kernel = kernel / kernel.sum()
    return kernel.to(dtype=dtype)


def _symmetric_reflect_indices(length: int, pad_before: int, pad_after: int, device: torch.device) -> torch.Tensor:
    if length <= 0:
        raise ValueError("length must be positive")
    if length == 1:
        return torch.zeros(pad_before + length + pad_after, device=device, dtype=torch.long)
    period = 2 * length
    indices = torch.arange(-pad_before, length + pad_after, device=device, dtype=torch.long)
    indices = torch.remainder(indices, period)
    return torch.where(indices >= length, period - indices - 1, indices)


def _pad_scipy_reflect_2d(
    x: torch.Tensor,
    pad: tuple[int, int, int, int],
) -> torch.Tensor:
    left, right, top, bottom = pad
    if left or right:
        width_indices = _symmetric_reflect_indices(int(x.shape[-1]), left, right, x.device)
        x = x.index_select(-1, width_indices)
    if top or bottom:
        height_indices = _symmetric_reflect_indices(int(x.shape[-2]), top, bottom, x.device)
        x = x.index_select(-2, height_indices)
    return x


def _reflect101_indices(length: int, pad_before: int, pad_after: int, device: torch.device) -> torch.Tensor:
    if length <= 0:
        raise ValueError("length must be positive")
    if length == 1:
        return torch.zeros(pad_before + length + pad_after, device=device, dtype=torch.long)
    period = 2 * length - 2
    indices = torch.arange(-pad_before, length + pad_after, device=device, dtype=torch.long)
    indices = torch.remainder(indices, period)
    return torch.where(indices >= length, period - indices, indices)


def _pad_cv2_reflect101_2d(
    x: torch.Tensor,
    pad: tuple[int, int, int, int],
) -> torch.Tensor:
    left, right, top, bottom = pad
    if left or right:
        width_indices = _reflect101_indices(int(x.shape[-1]), left, right, x.device)
        x = x.index_select(-1, width_indices)
    if top or bottom:
        height_indices = _reflect101_indices(int(x.shape[-2]), top, bottom, x.device)
        x = x.index_select(-2, height_indices)
    return x


def gaussian_blur2d_torch(
    x: torch.Tensor,
    sigma: float,
    truncate: float = 4.0,
) -> torch.Tensor:
    if sigma <= 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected BxCxHxW tensor, got shape={tuple(x.shape)}")
    kernel_1d = _torch_gaussian_kernel1d(
        sigma,
        device=x.device,
        dtype=x.dtype,
        truncate=truncate,
    )
    radius = kernel_1d.numel() // 2
    channels = int(x.shape[1])
    horizontal = kernel_1d.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel_1d.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    out = _pad_scipy_reflect_2d(x, (radius, radius, 0, 0))
    out = F.conv2d(out, horizontal, groups=channels)
    out = _pad_scipy_reflect_2d(out, (0, 0, radius, radius))
    return F.conv2d(out, vertical, groups=channels)


def gaussian_blur2d_torch_reflect101(
    x: torch.Tensor,
    sigma: float,
    truncate: float = 4.0,
) -> torch.Tensor:
    if sigma <= 0:
        return x
    if x.ndim != 4:
        raise ValueError(f"Expected BxCxHxW tensor, got shape={tuple(x.shape)}")
    kernel_1d = _torch_gaussian_kernel1d(
        sigma,
        device=x.device,
        dtype=x.dtype,
        truncate=truncate,
    )
    radius = kernel_1d.numel() // 2
    channels = int(x.shape[1])
    horizontal = kernel_1d.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel_1d.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    out = _pad_cv2_reflect101_2d(x, (radius, radius, 0, 0))
    out = F.conv2d(out, horizontal, groups=channels)
    out = _pad_cv2_reflect101_2d(out, (0, 0, radius, radius))
    return F.conv2d(out, vertical, groups=channels)


def patch_scores_to_anomaly_map_tensors(
    patch_scores: torch.Tensor,
    grid_hw: tuple[int, int],
    out_hw: tuple[int, int],
    gaussian_sigma: float = 4.0,
) -> torch.Tensor:
    gh, gw = grid_hw
    if patch_scores.ndim == 1:
        patch_scores = patch_scores.unsqueeze(0)
    if patch_scores.ndim != 2:
        raise ValueError(f"Expected BxN patch scores, got shape={tuple(patch_scores.shape)}")
    scores = patch_scores.reshape(patch_scores.shape[0], 1, gh, gw).float()
    up = F.interpolate(scores, size=out_hw, mode="bilinear", align_corners=False)
    if gaussian_sigma > 0:
        up = gaussian_blur2d_torch(up, sigma=float(gaussian_sigma))
    return up.squeeze(1).contiguous()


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


def _linear_quantile_torch(values: torch.Tensor, quantile: float) -> torch.Tensor:
    flat = values.reshape(-1)
    if flat.numel() == 0:
        raise ValueError("values must not be empty")
    q = min(max(float(quantile), 0.0), 1.0)
    if q == 0.0:
        return flat.min()
    if q == 1.0:
        return flat.max()

    pos = (flat.numel() - 1) * q
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    if lo == hi:
        return flat.kthvalue(lo + 1).values
    frac = pos - lo
    lo_value = flat.kthvalue(lo + 1).values
    hi_value = flat.kthvalue(hi + 1).values
    return lo_value * (1.0 - frac) + hi_value * frac


def robust_normalize_map_torch(amap: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    values = amap.float()
    lo = _linear_quantile_torch(values, 0.01)
    hi = _linear_quantile_torch(values, 0.999)
    return torch.clamp((values - lo) / torch.clamp(hi - lo, min=float(eps)), min=0.0)


def _normalize_residual_torch(
    residual: torch.Tensor,
    low_quantile: float,
    high_quantile: float,
    eps: float,
) -> torch.Tensor:
    lo = _linear_quantile_torch(residual, low_quantile)
    hi = _linear_quantile_torch(residual, high_quantile)
    return torch.clamp((residual - lo) / torch.clamp(hi - lo, min=float(eps)), min=0.0)


def _gray_roi_tensor(gray: np.ndarray, roi: ValidROI, device: torch.device | str | None) -> torch.Tensor:
    target_device = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = np.ascontiguousarray(gray[roi.y1 : roi.y2, roi.x1 : roi.x2], dtype=np.float32)
    return torch.from_numpy(crop).to(device=target_device, dtype=torch.float32).view(1, 1, crop.shape[0], crop.shape[1])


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


def photometric_anomaly_crop_torch(
    gray: np.ndarray,
    roi: ValidROI,
    gaussian_sigma: float = 31.0,
    dark_weight: float = 1.0,
    bright_weight: float = 0.6,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Torch/GPU implementation of photometric_anomaly_crop with cv2-style reflect101 blur."""
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2]
    if crop.size == 0:
        return crop.astype(np.float32)

    x = _gray_roi_tensor(gray, roi, device)
    background = gaussian_blur2d_torch_reflect101(x, sigma=float(gaussian_sigma))
    dark = torch.clamp(background - x, min=0.0) * float(dark_weight)
    bright = torch.clamp(x - background, min=0.0) * float(bright_weight)
    residual = torch.maximum(dark, bright)
    normalized = _normalize_residual_torch(residual, low_quantile, high_quantile, eps)
    return normalized.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)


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


@lru_cache(maxsize=16)
def _ellipse_offsets(kernel_px: int) -> tuple[tuple[int, int], ...]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(kernel_px), int(kernel_px)))
    ys, xs = np.nonzero(kernel)
    return tuple((int(y), int(x)) for y, x in zip(ys.tolist(), xs.tolist(), strict=True))


def _ellipse_morph2d_torch(x: torch.Tensor, kernel_px: int, op: str) -> torch.Tensor:
    radius = int(kernel_px) // 2
    if op == "dilate":
        padded = F.pad(x, (radius, radius, radius, radius), mode="constant", value=-float("inf"))
        reducer = torch.maximum
    elif op == "erode":
        padded = F.pad(x, (radius, radius, radius, radius), mode="constant", value=float("inf"))
        reducer = torch.minimum
    else:
        raise ValueError(f"Unsupported morphology op: {op}")

    h, w = int(x.shape[-2]), int(x.shape[-1])
    out: torch.Tensor | None = None
    for y, x_offset in _ellipse_offsets(int(kernel_px)):
        view = padded[..., y : y + h, x_offset : x_offset + w]
        out = view.clone() if out is None else reducer(out, view)
    if out is None:
        raise ValueError("ellipse kernel has no active pixels")
    return out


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


def small_contrast_anomaly_crop_torch(
    gray: np.ndarray,
    roi: ValidROI,
    kernel_px: int = 17,
    dark_weight: float = 0.8,
    bright_weight: float = 1.0,
    low_quantile: float = 0.5,
    high_quantile: float = 0.995,
    eps: float = 1e-6,
    device: torch.device | str | None = None,
) -> np.ndarray:
    """Torch/GPU top-hat/black-hat using the same elliptical kernel shape as cv2."""
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2]
    if crop.size == 0:
        return crop.astype(np.float32)

    kernel_px = max(3, int(kernel_px))
    kernel_px += 1 - kernel_px % 2
    x = _gray_roi_tensor(gray, roi, device)
    eroded = _ellipse_morph2d_torch(x, kernel_px, "erode")
    opened = _ellipse_morph2d_torch(eroded, kernel_px, "dilate")
    dilated = _ellipse_morph2d_torch(x, kernel_px, "dilate")
    closed = _ellipse_morph2d_torch(dilated, kernel_px, "erode")
    bright = torch.clamp(x - opened, min=0.0) * float(bright_weight)
    dark = torch.clamp(closed - x, min=0.0) * float(dark_weight)
    residual = torch.maximum(bright, dark)
    normalized = _normalize_residual_torch(residual, low_quantile, high_quantile, eps)
    return normalized.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)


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
