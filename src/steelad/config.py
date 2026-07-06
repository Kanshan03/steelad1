from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str
    root: Path
    seed: int = 42
    run_root: Path


class HardwareConfig(BaseModel):
    device: str = "cuda"
    amp: bool = True
    matmul_precision: str = "high"
    num_workers: int = 4
    prefetch_factor: int = 2
    pin_memory: bool = True


class DataConfig(BaseModel):
    normal_clean_dir: Path
    raw_unlabeled_dir: Path
    pasted_defects_dir: Path
    synthetic_mask_dir: Path | None = None
    image_glob: str = "*.jpg"
    image_size_wh: tuple[int, int] = (2048, 512)
    channels: int = 3
    split: dict[str, float]


class Config(BaseModel):
    project: ProjectConfig
    hardware: HardwareConfig
    runtime: dict[str, Any] = Field(default_factory=lambda: {"mode": "review", "profile_timing": False})
    data: DataConfig
    roi: dict[str, Any]
    tiling: dict[str, Any]
    model: dict[str, Any]
    pretrain_cutpaste: dict[str, Any]
    apc_train: dict[str, Any]
    patchcore: dict[str, Any]
    postprocess: dict[str, Any]
    calibration: dict[str, Any]
    classifier_bridge: dict[str, Any] = Field(default_factory=dict)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(config_path: str | Path, profile_path: str | Path | None = None) -> Config:
    with Path(config_path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if profile_path:
        with Path(profile_path).open("r", encoding="utf-8") as f:
            profile = yaml.safe_load(f)
        data = _deep_merge(data, profile)
    return Config.model_validate(data)


def load_yaml_dict(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data
