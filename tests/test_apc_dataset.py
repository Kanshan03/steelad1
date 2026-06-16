from pathlib import Path

import numpy as np
from PIL import Image

from steelad.config import load_config
from steelad.data.datasets import APCDataset, deterministic_train_val_split


def _write_gray(path: Path, value: int) -> None:
    arr = np.full((512, 2048), value, dtype=np.uint8)
    arr[:, :96] = 0
    arr[:, 1952:] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(path)


def test_apc_dataset_has_normal_cutpaste_and_synthetic_modes():
    root = Path("runs/test_apc_dataset")
    normal = root / "normal.jpg"
    synthetic = root / "synthetic.jpg"
    _write_gray(normal, 80)
    _write_gray(synthetic, 120)
    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    dataset = APCDataset([normal], [synthetic], cfg)

    _x0, label0, mask0, valid0 = dataset[0]
    _x1, label1, mask1, valid1 = dataset[1]
    _x2, label2, mask2, valid2 = dataset[2]

    assert label0.item() == 0.0
    assert mask0.sum().item() == 0.0
    assert valid0.item() == 1.0
    assert label1.item() == 1.0
    assert mask1.sum().item() > 0.0
    assert valid1.item() == 1.0
    assert label2.item() == 1.0
    assert mask2.sum().item() == 0.0
    assert valid2.item() == 0.0


def test_apc_dataset_uses_synthetic_mask_when_enabled():
    root = Path("runs/test_apc_dataset_mask")
    normal = root / "normal.jpg"
    synthetic = root / "synthetic.jpg"
    mask_dir = root / "masks"
    mask = mask_dir / "synthetic.png"
    _write_gray(normal, 80)
    _write_gray(synthetic, 120)
    arr = np.zeros((512, 2048), dtype=np.uint8)
    arr[:, 128:1920] = 255
    mask_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="L").save(mask)

    cfg = load_config("configs/default.yaml", "configs/profiles/smoke.yaml")
    cfg.data.synthetic_mask_dir = mask_dir
    cfg.apc_train["use_synthetic_masks"] = True
    cfg.apc_train["use_cutpaste_masks_when_no_synthetic_masks"] = False
    dataset = APCDataset([normal], [synthetic], cfg)

    assert dataset.modes == ["normal", "synthetic"]
    _x, label, mask_tensor, valid = dataset[1]
    assert label.item() == 1.0
    assert valid.item() == 1.0
    assert mask_tensor.sum().item() > 0.0


def test_deterministic_train_val_split_is_stable():
    paths = [Path(f"{i}.jpg") for i in range(10)]
    train1, val1 = deterministic_train_val_split(paths, 0.8, 42)
    train2, val2 = deterministic_train_val_split(paths, 0.8, 42)
    assert train1 == train2
    assert val1 == val2
    assert len(train1) == 8
