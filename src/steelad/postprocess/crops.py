from __future__ import annotations

from pathlib import Path

import numpy as np

from steelad.data.image_io import save_rgb


def expand_bbox(
    bbox: list[int],
    padding: int,
    image_wh: tuple[int, int],
    clip_xyxy: list[int] | tuple[int, int, int, int] | None = None,
) -> list[int]:
    w, h = image_wh
    x1, y1, x2, y2 = bbox
    expanded = [
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(w, x2 + padding),
        min(h, y2 + padding),
    ]
    if clip_xyxy is None:
        return expanded
    cx1, cy1, cx2, cy2 = [int(v) for v in clip_xyxy]
    clipped = [
        max(expanded[0], cx1),
        max(expanded[1], cy1),
        min(expanded[2], cx2),
        min(expanded[3], cy2),
    ]
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return expanded
    return clipped


def adaptive_padding_for_bbox(bbox: list[int], cfg: dict) -> int:
    base_padding = int(cfg.get("padding_px", 24))
    adaptive = cfg.get("adaptive_padding", {})
    if not adaptive.get("enabled", False):
        return base_padding

    x1, y1, x2, y2 = bbox
    long_side = max(max(0, x2 - x1), max(0, y2 - y1))
    small_side = max(1, int(adaptive.get("small_long_side_px", 32)))
    large_side = max(small_side + 1, int(adaptive.get("large_long_side_px", 96)))
    small_padding = int(adaptive.get("small_padding_px", max(0, base_padding // 3)))
    large_padding = int(adaptive.get("large_padding_px", max(base_padding, small_padding)))

    if long_side <= small_side:
        return small_padding
    if long_side >= large_side:
        return large_padding
    ratio = (long_side - small_side) / (large_side - small_side)
    return int(round(small_padding + ratio * (large_padding - small_padding)))


def crop_rgb(rgb: np.ndarray, bbox: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return rgb[y1:y2, x1:x2]


def save_proposal_crop(
    rgb: np.ndarray,
    bbox: list[int],
    out_path: str | Path,
    padding: int,
    clip_xyxy: list[int] | tuple[int, int, int, int] | None = None,
) -> list[int]:
    h, w = rgb.shape[:2]
    expanded = expand_bbox(bbox, padding, (w, h), clip_xyxy=clip_xyxy)
    crop = crop_rgb(rgb, expanded)
    if crop.size == 0:
        raise ValueError(f"Empty crop for bbox={bbox}, expanded={expanded}")
    save_rgb(out_path, crop)
    return expanded
