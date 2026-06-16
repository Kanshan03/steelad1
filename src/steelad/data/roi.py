from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ValidROI:
    x1: int
    y1: int
    x2: int
    y2: int

    def as_xyxy(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def _smooth_bool(mask: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return mask.astype(bool)
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float32) / float(window)
    score = np.convolve(mask.astype(np.float32), kernel, mode="same")
    return score >= 0.5


def _largest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start: int | None = None
    for i, value in enumerate(mask.tolist() + [False]):
        if value and start is None:
            start = i
        elif not value and start is not None:
            end = i
            if best is None or (end - start) > (best[1] - best[0]):
                best = (start, end)
            start = None
    return best


def detect_valid_roi(
    gray: np.ndarray,
    black_pixel_threshold: int = 8,
    min_nonblack_ratio_per_col: float = 0.05,
    min_col_std: float = 2.0,
    min_col_mean: float | None = None,
    smooth_window: int = 9,
    min_valid_width: int = 256,
    margin_x: int = 8,
    force_height: int | None = None,
) -> ValidROI:
    """Detect the non-black steel surface region along the x-axis."""
    if gray.ndim != 2:
        raise ValueError(f"Expected HxW gray, got {gray.shape}")
    h, w = gray.shape
    if force_height is not None and h != force_height:
        raise ValueError(f"Expected height={force_height}, got {h}")

    nonblack_ratio = (gray > black_pixel_threshold).mean(axis=0)
    col_mean = gray.mean(axis=0)
    col_std = gray.std(axis=0)
    raw_valid_col = (nonblack_ratio >= min_nonblack_ratio_per_col) | (col_std >= min_col_std)
    if min_col_mean is not None:
        raw_valid_col &= col_mean >= float(min_col_mean)
    valid_col = _smooth_bool(raw_valid_col, smooth_window)

    run = _largest_true_run(valid_col)
    if run is None:
        return ValidROI(0, 0, w, h)

    x1, x2 = run
    strict = np.flatnonzero(raw_valid_col[x1:x2])
    if strict.size:
        x1 = x1 + int(strict[0])
        x2 = x1 + int(strict[-1] - strict[0]) + 1
    x1 = max(0, x1 - margin_x)
    x2 = min(w, x2 + margin_x)
    if min_col_mean is not None:
        strict = np.flatnonzero(raw_valid_col[x1:x2])
        if strict.size:
            x1 = x1 + int(strict[0])
            x2 = x1 + int(strict[-1] - strict[0]) + 1
    if x2 - x1 < min_valid_width:
        return ValidROI(0, 0, w, h)
    return ValidROI(x1, 0, x2, h)


def mask_invalid_columns(shape_hw: tuple[int, int], roi: ValidROI) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=bool)
    mask[roi.y1 : roi.y2, roi.x1 : roi.x2] = True
    return mask
