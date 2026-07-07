from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from steelad.data.roi import ValidROI


@dataclass(frozen=True)
class Tile:
    x1: int
    y1: int
    x2: int
    y2: int
    pad_left: int = 0
    pad_top: int = 0
    pad_right: int = 0
    pad_bottom: int = 0
    scale_name: str = "512x512"

    def as_xyxy(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def generate_horizontal_tiles(
    image_wh: tuple[int, int],
    roi: ValidROI,
    tile_wh: tuple[int, int],
    stride_xy: tuple[int, int],
    scale_name: str,
) -> list[Tile]:
    w, h = image_wh
    tile_w, tile_h = tile_wh
    stride_x, _stride_y = stride_xy
    if tile_h != h:
        raise ValueError("Current steel images are expected to use full image height.")
    if tile_w <= 0 or stride_x <= 0:
        raise ValueError("tile width and stride_x must be positive")

    x_start = max(0, roi.x1)
    x_end = min(w, roi.x2)
    if x_end <= x_start:
        return []

    xs: list[int] = []
    x = x_start
    while x + tile_w < x_end:
        xs.append(x)
        x += stride_x
    xs.append(max(x_start, x_end - tile_w))
    xs = sorted(set(xs))

    tiles: list[Tile] = []
    for x1_raw in xs:
        x2_raw = x1_raw + tile_w
        tiles.append(
            Tile(
                x1=max(0, x1_raw),
                y1=0,
                x2=min(w, x2_raw),
                y2=h,
                pad_left=max(0, -x1_raw),
                pad_right=max(0, x2_raw - w),
                scale_name=scale_name,
            )
        )
    return tiles


def extract_tile(gray: np.ndarray, tile: Tile, tile_wh: tuple[int, int], pad_mode: str = "reflect") -> np.ndarray:
    crop = gray[tile.y1 : tile.y2, tile.x1 : tile.x2]
    target_w, target_h = tile_wh
    pad_h = target_h - crop.shape[0]
    pad_w = target_w - crop.shape[1]
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"Crop larger than target: crop={crop.shape}, target={tile_wh}")
    if pad_h or pad_w:
        mode = pad_mode if crop.shape[0] > 1 and crop.shape[1] > 1 else "edge"
        crop = np.pad(crop, ((0, pad_h), (0, pad_w)), mode=mode)
    return crop


def merge_anomaly_tiles(
    maps: list[np.ndarray],
    tiles: list[Tile],
    out_hw: tuple[int, int],
    fuse: str = "max",
) -> np.ndarray:
    h, w = out_hw
    if len(maps) != len(tiles):
        raise ValueError("maps and tiles length mismatch")
    if fuse not in {"max", "mean"}:
        raise ValueError(f"Unsupported fuse={fuse}")

    if fuse == "max":
        out = np.zeros((h, w), dtype=np.float32)
        for amap, tile in zip(maps, tiles, strict=True):
            th = tile.y2 - tile.y1
            tw = tile.x2 - tile.x1
            out[tile.y1 : tile.y2, tile.x1 : tile.x2] = np.maximum(
                out[tile.y1 : tile.y2, tile.x1 : tile.x2], amap[:th, :tw]
            )
        return out

    out = np.zeros((h, w), dtype=np.float32)
    count = np.zeros((h, w), dtype=np.float32)
    for amap, tile in zip(maps, tiles, strict=True):
        th = tile.y2 - tile.y1
        tw = tile.x2 - tile.x1
        out[tile.y1 : tile.y2, tile.x1 : tile.x2] += amap[:th, :tw]
        count[tile.y1 : tile.y2, tile.x1 : tile.x2] += 1
    return out / np.maximum(count, 1.0)


def merge_anomaly_tile_tensors(
    maps: list[torch.Tensor],
    tiles: list[Tile],
    out_hw: tuple[int, int],
    fuse: str = "max",
) -> torch.Tensor:
    h, w = out_hw
    if len(maps) != len(tiles):
        raise ValueError("maps and tiles length mismatch")
    if fuse not in {"max", "mean"}:
        raise ValueError(f"Unsupported fuse={fuse}")
    if not maps:
        return torch.zeros((h, w), dtype=torch.float32)

    first = maps[0]
    out = torch.zeros((h, w), device=first.device, dtype=torch.float32)
    if fuse == "max":
        for amap, tile in zip(maps, tiles, strict=True):
            th = tile.y2 - tile.y1
            tw = tile.x2 - tile.x1
            target = out[tile.y1 : tile.y2, tile.x1 : tile.x2]
            source = amap[:th, :tw].float()
            target.copy_(torch.maximum(target, source))
        return out

    count = torch.zeros((h, w), device=first.device, dtype=torch.float32)
    for amap, tile in zip(maps, tiles, strict=True):
        th = tile.y2 - tile.y1
        tw = tile.x2 - tile.x1
        out[tile.y1 : tile.y2, tile.x1 : tile.x2] += amap[:th, :tw].float()
        count[tile.y1 : tile.y2, tile.x1 : tile.x2] += 1.0
    return out / torch.clamp(count, min=1.0)


def merge_x_intervals(
    intervals: list[tuple[int, int]],
    x_min: int,
    x_max: int,
) -> list[tuple[int, int]]:
    if x_max <= x_min:
        return []
    clipped = []
    for start, end in intervals:
        start = max(int(x_min), int(start))
        end = min(int(x_max), int(end))
        if end > start:
            clipped.append((start, end))
    if not clipped:
        return []

    clipped.sort()
    merged = [clipped[0]]
    for start, end in clipped[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def filter_tiles_by_x_intervals(
    tiles: list[Tile],
    intervals: list[tuple[int, int]],
    min_overlap_px: int = 1,
    mode: str = "overlap",
) -> list[Tile]:
    if not intervals:
        return []
    min_overlap_px = max(1, int(min_overlap_px))
    mode = str(mode).lower()
    if mode not in {"overlap", "center"}:
        raise ValueError(f"Unsupported interval tile filter mode: {mode}")
    out: list[Tile] = []
    for tile in tiles:
        for start, end in intervals:
            if mode == "center":
                center = (tile.x1 + tile.x2) * 0.5
                if int(start) <= center <= int(end):
                    out.append(tile)
                    break
                continue
            overlap = min(tile.x2, int(end)) - max(tile.x1, int(start))
            if overlap >= min_overlap_px:
                out.append(tile)
                break
    return out
