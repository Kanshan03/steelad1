from __future__ import annotations

from pathlib import Path

import numpy as np

from steelad.data.image_io import save_rgb


def expand_bbox(bbox: list[int], padding: int, image_wh: tuple[int, int]) -> list[int]:
    w, h = image_wh
    x1, y1, x2, y2 = bbox
    return [
        max(0, x1 - padding),
        max(0, y1 - padding),
        min(w, x2 + padding),
        min(h, y2 + padding),
    ]


def crop_rgb(rgb: np.ndarray, bbox: list[int]) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    return rgb[y1:y2, x1:x2]


def save_proposal_crop(rgb: np.ndarray, bbox: list[int], out_path: str | Path, padding: int) -> list[int]:
    h, w = rgb.shape[:2]
    expanded = expand_bbox(bbox, padding, (w, h))
    crop = crop_rgb(rgb, expanded)
    if crop.size == 0:
        raise ValueError(f"Empty crop for bbox={bbox}, expanded={expanded}")
    save_rgb(out_path, crop)
    return expanded
