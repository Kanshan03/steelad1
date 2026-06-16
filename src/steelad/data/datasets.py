from __future__ import annotations

import random
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from steelad.config import Config
from steelad.data.cutpaste import cutpaste_gray
from steelad.data.image_io import load_gray
from steelad.data.roi import detect_valid_roi
from steelad.data.tiling import Tile, extract_tile, generate_horizontal_tiles
from steelad.data.transforms import gray_to_tensor
from steelad.utils.jsonl import read_jsonl


def paths_from_dir(directory: Path, glob: str = "*.jpg") -> list[Path]:
    return sorted(p for p in directory.glob(glob) if p.is_file()) if directory.exists() else []


def paths_from_jsonl(path: str | Path) -> list[Path]:
    return [Path(row["image_path"]) for row in read_jsonl(path)]


def deterministic_train_val_split(
    paths: list[Path],
    train_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    paths = list(paths)
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_train = int(round(len(paths) * train_ratio))
    return sorted(paths[:n_train]), sorted(paths[n_train:])


def random_tile(gray: np.ndarray, cfg: Config, tile_wh: tuple[int, int] = (512, 512)) -> np.ndarray:
    tile = random_tile_spec(gray, cfg, tile_wh)
    return extract_tile(gray, tile, tile_wh, cfg.tiling.get("pad_mode", "reflect"))


def random_tile_spec(gray: np.ndarray, cfg: Config, tile_wh: tuple[int, int] = (512, 512)) -> Tile:
    h, w = gray.shape
    roi = detect_valid_roi(gray, **cfg.roi)
    tiles = generate_horizontal_tiles(
        image_wh=(w, h),
        roi=roi,
        tile_wh=tile_wh,
        stride_xy=tuple(cfg.tiling["scales"][0]["stride_xy"]),
        scale_name="train",
    )
    if not tiles:
        return Tile(0, 0, min(w, tile_wh[0]), min(h, tile_wh[1]), scale_name="train")
    return random.choice(tiles)


def extract_matching_tile(arr: np.ndarray, tile: Tile, tile_wh: tuple[int, int], pad_mode: str = "reflect") -> np.ndarray:
    return extract_tile(arr, tile, tile_wh, pad_mode)


def _find_mask(mask_dir: Path | None, image_path: Path) -> Path | None:
    if mask_dir is None:
        return None
    for suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        candidate = mask_dir / f"{image_path.stem}{suffix}"
        if candidate.exists():
            return candidate
    return None


class CutPasteDataset(Dataset):
    def __init__(self, image_paths: list[Path], cfg: Config, cutpaste_prob: float = 0.5):
        self.image_paths = image_paths
        self.cfg = cfg
        self.cutpaste_prob = cutpaste_prob
        self.input_wh = tuple(cfg.pretrain_cutpaste.get("input_wh", [512, 512]))

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        gray = load_gray(self.image_paths[index])
        tile = random_tile(gray, self.cfg, self.input_wh)
        label = 0.0
        if random.random() < self.cutpaste_prob:
            tile, _mask = cutpaste_gray(
                tile,
                self.cfg.pretrain_cutpaste.get("min_patch_ratio", 0.02),
                self.cfg.pretrain_cutpaste.get("max_patch_ratio", 0.18),
            )
            label = 1.0
        return gray_to_tensor(tile).squeeze(0), torch.tensor(label, dtype=torch.float32)


class APCDataset(Dataset):
    def __init__(self, normal_paths: list[Path], synthetic_paths: list[Path], cfg: Config):
        self.normal_paths = normal_paths
        self.synthetic_paths = synthetic_paths
        self.cfg = cfg
        self.input_wh = tuple(cfg.apc_train.get("input_wh", [512, 512]))
        self.modes: list[Literal["normal", "cutpaste", "synthetic"]] = ["normal", "cutpaste"]
        if not cfg.apc_train.get("use_cutpaste_masks_when_no_synthetic_masks", True):
            self.modes.remove("cutpaste")
        if self.synthetic_paths:
            self.modes.append("synthetic")
        self.synthetic_mask_dir = cfg.data.synthetic_mask_dir

    def __len__(self) -> int:
        return max(len(self.normal_paths), len(self.synthetic_paths), 1) * len(self.modes)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mode = self.modes[index % len(self.modes)]
        path_index = index // len(self.modes)

        if mode == "synthetic":
            path = self.synthetic_paths[path_index % len(self.synthetic_paths)]
            gray = load_gray(path)
            tile_spec = random_tile_spec(gray, self.cfg, self.input_wh)
            tile = extract_matching_tile(gray, tile_spec, self.input_wh, self.cfg.tiling.get("pad_mode", "reflect"))
            label = 1.0
            mask = np.zeros(tile.shape, dtype=np.uint8)
            mask_valid = 0.0
            mask_path = _find_mask(self.synthetic_mask_dir, path)
            if self.cfg.apc_train.get("use_synthetic_masks", False) and mask_path is not None:
                raw_mask = load_gray(mask_path)
                mask = extract_matching_tile(raw_mask, tile_spec, self.input_wh, "edge")
                mask = (mask > 0).astype(np.uint8)
                mask_valid = 1.0
        elif mode == "cutpaste":
            path = self.normal_paths[path_index % len(self.normal_paths)]
            tile = random_tile(load_gray(path), self.cfg, self.input_wh)
            tile, mask = cutpaste_gray(tile)
            label = 1.0
            mask_valid = 1.0
        else:
            path = self.normal_paths[path_index % len(self.normal_paths)]
            tile = random_tile(load_gray(path), self.cfg, self.input_wh)
            label = 0.0
            mask = np.zeros(tile.shape, dtype=np.uint8)
            mask_valid = 1.0

        x = gray_to_tensor(tile).squeeze(0)
        return (
            x,
            torch.tensor(label, dtype=torch.float32),
            torch.from_numpy(mask).float(),
            torch.tensor(mask_valid, dtype=torch.float32),
        )
