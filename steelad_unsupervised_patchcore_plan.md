# 工业级带钢表面缺陷检测（无监督 / 类无关候选区域生成）实施 Plan

> 目标：在 Windows 原生环境中实现一套 PyTorch 2.9.0 + CUDA 13.0 的训练型 PatchCore 变体，用于 **2048×512 灰度钢带图像** 的异常区域提议生成。该模块不做缺陷类别判别，只输出候选框、候选 crop、mask/heatmap、原图路径和 manifest，供外部 `image_classifier.ImageClassifier` 做后续缺陷/非缺陷与缺陷类型分类。

---

## 0. 关键决策

本项目采用：

```text
有效区域屏蔽
→ 横向切片 / 少量多尺度推理
→ 钢带域自监督预训练
→ APC 风格特征适配训练
→ PatchCore normal memory bank
→ anomaly map
→ 双阈值 + 连通域 + 多尺度一致性后处理
→ crops + image_path + manifest
→ 外部 ImageClassifier 批量分类
```

核心约束固定如下：

| 项目 | 固定要求 |
|---|---|
| OS | Windows 原生，不使用 WSL |
| Python | 3.10 |
| PyTorch | 2.9.0 |
| CUDA runtime | cu130 wheel |
| 环境管理 | conda 创建环境，uv 管理 Python 包；PyTorch 作为受保护依赖单独固定安装 |
| 训练 GPU | RTX 5090 |
| 开发 GPU | RTX 5070 |
| 部署 GPU | 1× RTX 4080 |
| 图像 | 2048×512，灰度，左右黑色背景不参与 |
| 数据根目录 | `D:/desktop/steelad` |
| 下游分类接口 | `image_classifier.ImageClassifier` |

注意：PyTorch 官方对 `torch==2.9.0 / torchvision==0.24.0 / torchaudio==2.9.0 / cu130` 给出的发布形式是 pip wheel index。为了满足 Windows + cu130 + PyTorch 2.9.0 的硬约束，本计划在 conda 环境内使用 `uv pip install ... --index-url https://download.pytorch.org/whl/cu130` 固定安装 PyTorch 三件套。不要再混装 conda 的 `pytorch-cuda` 或其他 CUDA runtime 包。

---

## 1. 推荐仓库结构

Codex 先建立以下结构。所有业务代码放在 `src/steelad/`，所有命令通过 `python -m steelad.cli ...` 暴露。

```text
D:/desktop/steelad/
├── data/
│   ├── normal_clean/                  # 200+ 人工确认正常图 *.jpg
│   ├── raw_unlabeled/                 # 5000 未标注图 *.jpg
│   └── test_pasted_defects/           # 2000 贴图单缺陷图 *.jpg
│
├── configs/
│   ├── default.yaml
│   ├── profiles/
│   │   ├── dev_5070.yaml
│   │   ├── train_5090.yaml
│   │   └── deploy_4080.yaml
│   └── classifier.yaml
│
├── scripts/
│   ├── setup_env.ps1
│   ├── verify_env.ps1
│   ├── run_smoke.ps1
│   └── export_run_manifest.ps1
│
├── src/
│   └── steelad/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── data/
│       │   ├── image_io.py
│       │   ├── indexer.py
│       │   ├── roi.py
│       │   ├── tiling.py
│       │   ├── datasets.py
│       │   ├── transforms.py
│       │   └── cutpaste.py
│       ├── models/
│       │   ├── backbone.py
│       │   ├── feature_pool.py
│       │   ├── apc_model.py
│       │   └── losses.py
│       ├── training/
│       │   ├── pretrain_cutpaste.py
│       │   ├── train_apc.py
│       │   └── loops.py
│       ├── patchcore/
│       │   ├── memory_bank.py
│       │   ├── coreset.py
│       │   ├── knn.py
│       │   └── anomaly_map.py
│       ├── postprocess/
│       │   ├── threshold.py
│       │   ├── proposals.py
│       │   └── crops.py
│       ├── infer/
│       │   ├── engine.py
│       │   └── classify_adapter.py
│       ├── eval/
│       │   ├── metrics.py
│       │   └── report.py
│       └── utils/
│           ├── seed.py
│           ├── jsonl.py
│           ├── logging.py
│           ├── device.py
│           └── pathing.py
│
├── tests/
│   ├── test_roi.py
│   ├── test_tiling.py
│   ├── test_manifest_schema.py
│   ├── test_knn_shapes.py
│   └── test_postprocess.py
│
├── runs/                              # Git ignore
├── artifacts/                         # 可选稳定产物目录，Git ignore 大文件
├── environment.yml
├── pyproject.toml
├── .gitignore
├── README.md
└── PLAN.md                            # 本文档可复制为 PLAN.md
```

---

## 2. 环境配置，必须先做

### 2.1 Windows PowerShell 前置要求

在 PowerShell 中确认：

```powershell
nvidia-smi
conda --version
git --version
```

`nvidia-smi` 需要能看到本机 RTX 5070/训练机 RTX 5090/部署机 RTX 4080。驱动必须支持 CUDA 13 runtime。项目不要求安装系统级 CUDA Toolkit，也不编译自定义 CUDA 扩展。

### 2.2 `environment.yml`

在项目根目录创建：

```yaml
name: steelad-cu130
channels:
  - conda-forge
dependencies:
  - python=3.10
  - pip
  - uv
  - git
```

### 2.3 `pyproject.toml`

注意：不要在 `[project.dependencies]` 里写 `torch`、`torchvision`、`torchaudio`，它们由单独命令固定安装，避免 `uv sync` 误替换 CUDA wheel。

```toml
[build-system]
requires = ["setuptools>=70", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "steelad"
version = "0.1.0"
description = "Training-based PatchCore proposal generator for steel strip surface anomaly detection."
requires-python = "==3.10.*"
dependencies = [
  "numpy>=2.0,<3",
  "pillow>=10.4",
  "opencv-python>=4.10",
  "scipy>=1.14",
  "scikit-image>=0.24",
  "scikit-learn>=1.5",
  "pydantic>=2.8",
  "pyyaml>=6.0.2",
  "typer>=0.12",
  "rich>=13.7",
  "loguru>=0.7",
  "tqdm>=4.66",
  "pandas>=2.2",
  "matplotlib>=3.9",
  "tensorboard>=2.17",
]

[project.optional-dependencies]
dev = [
  "pytest>=8.3",
  "ruff>=0.6",
  "mypy>=1.11",
  "types-PyYAML>=6.0",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "C4", "SIM"]
ignore = ["E501"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

### 2.4 `scripts/setup_env.ps1`

```powershell
$ErrorActionPreference = "Stop"

conda env create -f environment.yml
conda activate steelad-cu130

python -m pip install --upgrade pip

# PyTorch 2.9.0 + torchvision 0.24.0 + torchaudio 2.9.0, CUDA 13.0 wheel.
# 固定为单独步骤，避免被 uv sync 或其他依赖解析替换。
uv pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 `
  --index-url https://download.pytorch.org/whl/cu130

# 其他 Python 依赖由 uv 管理。
uv pip install -e ".[dev]"

python -m steelad.cli verify-env
```

### 2.5 环境验证命令

```powershell
conda activate steelad-cu130
@'
import torch
import torchvision
print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("cuda runtime", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
'@ | python -
```

预期：

```text
torch 2.9.0+cu130
cuda runtime 13.0
cuda available True
```

如果 `torch.cuda.is_available()` 为 `False`，先处理驱动，不要继续写训练代码。

### 2.6 Git 初始化

```powershell
cd D:/desktop/steelad
git init
git add environment.yml pyproject.toml scripts configs src tests README.md PLAN.md
git commit -m "bootstrap steelad patchcore project"
```

`.gitignore`：

```gitignore
__pycache__/
*.pyc
.venv/
*.egg-info/
.ruff_cache/
.pytest_cache/
.mypy_cache/

runs/
artifacts/
*.pt
*.pth
*.onnx
*.npz
*.npy
*.jsonl
*.png
*.jpg
*.jpeg
!tests/fixtures/**/*.jpg
!tests/fixtures/**/*.png
```

---

## 3. 默认配置文件

### 3.1 `configs/default.yaml`

```yaml
project:
  name: steelad_patchcore
  root: "D:/desktop/steelad"
  seed: 42
  run_root: "D:/desktop/steelad/runs"

hardware:
  device: "cuda"
  amp: true
  matmul_precision: "high"
  num_workers: 4
  prefetch_factor: 2
  pin_memory: true

data:
  normal_clean_dir: "D:/desktop/steelad/data/normal_clean"
  raw_unlabeled_dir: "D:/desktop/steelad/data/raw_unlabeled"
  pasted_defects_dir: "D:/desktop/steelad/data/test_pasted_defects"
  synthetic_mask_dir: null          # 如果后续有 mask，填路径
  image_glob: "*.jpg"
  image_size_wh: [2048, 512]
  channels: 3                       # 灰度图读入后复制到 RGB 三通道
  split:
    normal_train_ratio: 0.80
    normal_val_ratio: 0.20
    synthetic_train_ratio: 0.80
    synthetic_val_ratio: 0.20

roi:
  black_pixel_threshold: 8           # 灰度 <= 8 视作黑背景候选
  min_nonblack_ratio_per_col: 0.05
  min_col_std: 2.0
  smooth_window: 9
  min_valid_width: 256
  margin_x: 8
  force_height: 512

tiling:
  enabled: true
  scales:
    - name: "512x512"
      tile_wh: [512, 512]
      stride_xy: [384, 512]
    - name: "768x512"
      tile_wh: [768, 512]
      stride_xy: [512, 512]
  pad_mode: "reflect"
  fuse: "max"

model:
  backbone: "wide_resnet50_2"
  weights: "IMAGENET1K_V2"
  layers: ["layer2", "layer3"]
  embedding_dim: 1536
  freeze_until: "layer2"
  normalize_embedding: true

pretrain_cutpaste:
  enabled: true
  input_wh: [512, 512]
  epochs: 40
  batch_size: 24
  lr: 0.0003
  weight_decay: 0.0001
  cutpaste_prob: 0.75
  min_patch_ratio: 0.02
  max_patch_ratio: 0.18
  save_path: "artifacts/checkpoints/backbone_cutpaste.pt"

apc_train:
  enabled: true
  input_wh: [512, 512]
  epochs: 80
  batch_size: 16
  lr_backbone: 0.00003
  lr_heads: 0.0003
  weight_decay: 0.0001
  loss_weights:
    cls: 1.0
    seg: 1.0
    rec: 0.2
  use_synthetic_masks: false
  use_cutpaste_masks_when_no_synthetic_masks: true
  save_path: "artifacts/checkpoints/apc_feature_adapter.pt"

patchcore:
  memory_bank:
    source: "normal_train_only"
    batch_size: 8
    coreset_ratio: 0.03              # 高分辨率图先用 0.03，后续按显存/时延调
    coreset_method: "greedy_approx"
    max_memory_vectors: 250000
    save_path: "artifacts/memory_bank/memory_bank.pt"
  knn:
    k: 9
    chunk_query: 8192
    chunk_memory: 65536
    distance: "l2"
  anomaly_map:
    upsample_mode: "bilinear"
    gaussian_sigma: 4.0

postprocess:
  threshold:
    global_quantile: 0.995
    high_quantile: 0.999
    min_score: 0.40
  connected_components:
    min_area_px: 24
    min_width_px: 4
    min_height_px: 4
    max_area_ratio: 0.25
    max_aspect_ratio: 60.0
    min_mean_score: 0.45
    min_peak_score: 0.65
    border_exclusion_px: 4
    invalid_roi_overlap_max: 0.05
  proposal:
    padding_px: 24
    max_proposals_per_image: 5
    nms_iou: 0.30
    keep_empty_record: true
  outputs:
    save_crops: true
    save_masks: true
    save_heatmaps: true
    save_overlay: true

calibration:
  target_proposal_recall_iou: 0.10
  max_avg_proposals_per_normal_image: 1.0
  sweep:
    global_quantile: [0.990, 0.995, 0.997, 0.999]
    min_area_px: [16, 24, 48, 96]
    min_peak_score: [0.55, 0.65, 0.75]

classifier_bridge:
  enabled: false
  module_name: "image_classifier"
  class_name: "ImageClassifier"
  model_path: "D:/desktop/steelad/classifier/models/resnet50.pth"
  class_names_path: "D:/desktop/steelad/classifier/models/classes.json"
  model_architecture: "resnet50"
  num_classes: null
  device: "cuda"
  input_size: [224, 224]
  top_k: 5
  batch_size: 32
```

### 3.2 `configs/profiles/dev_5070.yaml`

```yaml
hardware:
  num_workers: 2
pretrain_cutpaste:
  batch_size: 8
  epochs: 3
apc_train:
  batch_size: 4
  epochs: 3
patchcore:
  memory_bank:
    coreset_ratio: 0.01
    max_memory_vectors: 50000
  knn:
    chunk_query: 4096
    chunk_memory: 32768
postprocess:
  proposal:
    max_proposals_per_image: 5
```

### 3.3 `configs/profiles/train_5090.yaml`

```yaml
hardware:
  num_workers: 8
pretrain_cutpaste:
  batch_size: 48
  epochs: 80
apc_train:
  batch_size: 32
  epochs: 120
patchcore:
  memory_bank:
    coreset_ratio: 0.05
    max_memory_vectors: 400000
  knn:
    chunk_query: 16384
    chunk_memory: 131072
```

### 3.4 `configs/profiles/deploy_4080.yaml`

```yaml
hardware:
  num_workers: 4
patchcore:
  knn:
    chunk_query: 4096
    chunk_memory: 32768
postprocess:
  proposal:
    max_proposals_per_image: 3
```

---

## 4. 数据职责与 split 规则

三类数据不得混用：

| 目录 | 用途 | 是否进入 PatchCore memory bank |
|---|---|---|
| `normal_clean/` | 正常训练、正常验证、memory bank、误报评估 | 只有 train split 进入 |
| `raw_unlabeled/` | 钢带域自监督预训练、后续可选 hard normal mining | 默认不进入 |
| `test_pasted_defects/` | APC 异常训练、后处理阈值标定、proposal recall 评估 | 不进入 |

建议生成：

```text
runs/<run_id>/data_index/
├── normal_train.jsonl
├── normal_val.jsonl
├── raw_unlabeled.jsonl
├── synthetic_train.jsonl
└── synthetic_val.jsonl
```

每条 image 记录：

```json
{
  "image_path": "D:/desktop/steelad/data/normal_clean/0001.jpg",
  "image_id": "0001",
  "split": "normal_train",
  "label": 0,
  "mask_path": null,
  "width": 2048,
  "height": 512,
  "valid_roi_xyxy": [92, 0, 1952, 512]
}
```

如果 `test_pasted_defects/` 目前没有 mask：

1. APC 训练时使用 image-level anomaly label。
2. segmentation head 用 CutPaste 从 normal 图在线生成伪异常 mask。
3. 后处理阈值标定阶段只能用弱评估：proposal 数量、score 分布、人工抽样 overlay；若贴图工具能导出真实 paste bbox/mask，优先补齐。

---

## 5. 关键接口与数据契约

### 5.1 Proposal manifest：提议器输出

文件：`runs/<run_id>/infer/proposals.jsonl`

每行一个 proposal。即使无 proposal，也写一个空记录，保证下游流水线稳定。

```json
{
  "image_path": "D:/desktop/steelad/data/raw_unlabeled/coil_000123.jpg",
  "image_id": "coil_000123",
  "valid_roi_xyxy": [96, 0, 1948, 512],
  "proposal_id": "coil_000123_p02",
  "bbox_xyxy": [812, 148, 906, 232],
  "score": 0.913,
  "score_peak": 0.977,
  "score_mean": 0.841,
  "crop_path": "D:/desktop/steelad/runs/20260616_001/infer/crops/coil_000123_p02.jpg",
  "mask_path": "D:/desktop/steelad/runs/20260616_001/infer/masks/coil_000123_p02.png",
  "heatmap_path": "D:/desktop/steelad/runs/20260616_001/infer/heatmaps/coil_000123.png",
  "tile_scale": "fused",
  "tile_origin_xy": null,
  "padding": 24,
  "empty": false
}
```

空记录：

```json
{
  "image_path": "D:/desktop/steelad/data/raw_unlabeled/coil_000124.jpg",
  "image_id": "coil_000124",
  "valid_roi_xyxy": [98, 0, 1942, 512],
  "proposal_id": null,
  "bbox_xyxy": null,
  "score": 0.0,
  "score_peak": 0.0,
  "score_mean": 0.0,
  "crop_path": null,
  "mask_path": null,
  "heatmap_path": "D:/desktop/steelad/runs/20260616_001/infer/heatmaps/coil_000124.png",
  "tile_scale": "fused",
  "tile_origin_xy": null,
  "padding": 24,
  "empty": true
}
```

### 5.2 Classifier bridge：下游分类器输入输出

外部 `ImageClassifier` 已支持：

```python
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    class_names_path="models/classes.json",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
)

batch_result = classifier.predict_batch(
    images=["crop1.jpg", "crop2.jpg"],
    batch_size=16,
    return_top_k=3,
)
```

因此提议器对外只强制保证：

```text
crop_path: 下游直接读取的 crop 图像路径
image_path: 原始图像路径，用于回溯
bbox_xyxy: crop 来自原图的坐标
score: 提议器异常分数
```

分类结果输出：`runs/<run_id>/infer/classified_proposals.jsonl`

```json
{
  "image_path": "D:/desktop/steelad/data/raw_unlabeled/coil_000123.jpg",
  "proposal_id": "coil_000123_p02",
  "crop_path": "D:/desktop/steelad/runs/20260616_001/infer/crops/coil_000123_p02.jpg",
  "bbox_xyxy": [812, 148, 906, 232],
  "proposal_score": 0.913,
  "classifier_class_id": 3,
  "classifier_class_name": "scratch",
  "classifier_confidence": 0.941,
  "classifier_top_k": [
    {"class_id": 3, "class_name": "scratch", "confidence": 0.941},
    {"class_id": 1, "class_name": "roll_mark", "confidence": 0.037}
  ],
  "classifier_inference_time_ms": 3.7
}
```

---

## 6. 代码设计：配置与工具

### 6.1 `src/steelad/config.py`

Codex 实现 Pydantic 配置模型，先支持 YAML + profile override。

```python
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
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(config_path: str | Path, profile_path: str | Path | None = None) -> Config:
    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if profile_path:
        with open(profile_path, "r", encoding="utf-8") as f:
            profile = yaml.safe_load(f)
        data = _deep_merge(data, profile)
    return Config.model_validate(data)
```

### 6.2 `src/steelad/utils/jsonl.py`

```python
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
```

### 6.3 `src/steelad/data/image_io.py`

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_gray(path: str | Path) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.asarray(img, dtype=np.uint8)


def gray_to_rgb(gray: np.ndarray) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError(f"Expected HxW gray image, got {gray.shape}")
    return np.repeat(gray[..., None], 3, axis=2)


def save_gray(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def save_rgb(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, quality=95)
```

---

## 7. 代码设计：有效区域检测

黑色左右无效区必须在训练、建库、推理、评估中统一处理。

### 7.1 `src/steelad/data/roi.py`

```python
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
        return mask
    kernel = np.ones(window, dtype=np.float32) / float(window)
    score = np.convolve(mask.astype(np.float32), kernel, mode="same")
    return score >= 0.5


def _largest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    best: tuple[int, int] | None = None
    start: int | None = None
    for i, v in enumerate(mask.tolist() + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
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
    smooth_window: int = 9,
    min_valid_width: int = 256,
    margin_x: int = 8,
    force_height: int | None = None,
) -> ValidROI:
    """Detect non-black steel surface region along x-axis.

    Input image is expected to be HxW uint8 gray. y is always full height.
    """
    if gray.ndim != 2:
        raise ValueError(f"Expected HxW gray, got {gray.shape}")
    h, w = gray.shape
    if force_height is not None and h != force_height:
        raise ValueError(f"Expected height={force_height}, got {h}")

    nonblack_ratio = (gray > black_pixel_threshold).mean(axis=0)
    col_std = gray.std(axis=0)
    valid_col = (nonblack_ratio >= min_nonblack_ratio_per_col) | (col_std >= min_col_std)
    valid_col = _smooth_bool(valid_col, smooth_window)

    run = _largest_true_run(valid_col)
    if run is None:
        # Fail-safe: never return empty ROI. Keep full image, downstream will log warning.
        return ValidROI(0, 0, w, h)

    x1, x2 = run
    x1 = max(0, x1 - margin_x)
    x2 = min(w, x2 + margin_x)

    if x2 - x1 < min_valid_width:
        return ValidROI(0, 0, w, h)

    return ValidROI(x1, 0, x2, h)


def mask_invalid_columns(shape_hw: tuple[int, int], roi: ValidROI) -> np.ndarray:
    h, w = shape_hw
    mask = np.zeros((h, w), dtype=bool)
    mask[roi.y1:roi.y2, roi.x1:roi.x2] = True
    return mask
```

### 7.2 ROI 测试要求

`tests/test_roi.py`：

```python
import numpy as np

from steelad.data.roi import detect_valid_roi


def test_detect_valid_roi_with_black_borders():
    img = np.zeros((512, 2048), dtype=np.uint8)
    img[:, 100:1900] = 80
    roi = detect_valid_roi(img, black_pixel_threshold=8, margin_x=0)
    assert abs(roi.x1 - 100) < 8
    assert abs(roi.x2 - 1900) < 8
    assert roi.y1 == 0 and roi.y2 == 512
```

验收标准：100 张随机图 overlay 检查，左右黑区不得进入 crop，且有效钢带区域不能被明显截断。

---

## 8. 代码设计：横向切片与重建

### 8.1 `src/steelad/data/tiling.py`

```python
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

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
    stride_x, _ = stride_xy

    if h != tile_h:
        raise ValueError("Current steel images are expected to use full height 512.")

    x_start = roi.x1
    x_end = roi.x2
    if x_end <= x_start:
        return []

    xs: list[int] = []
    x = x_start
    while x + tile_w < x_end:
        xs.append(x)
        x += stride_x
    xs.append(max(x_start, x_end - tile_w))
    xs = sorted(set(xs))

    tiles = []
    for x1 in xs:
        x2 = x1 + tile_w
        pad_left = max(0, -x1)
        pad_right = max(0, x2 - w)
        tiles.append(
            Tile(
                x1=max(0, x1),
                y1=0,
                x2=min(w, x2),
                y2=h,
                pad_left=pad_left,
                pad_right=pad_right,
                scale_name=scale_name,
            )
        )
    return tiles


def extract_tile(gray: np.ndarray, tile: Tile, tile_wh: tuple[int, int], pad_mode: str = "reflect") -> np.ndarray:
    crop = gray[tile.y1:tile.y2, tile.x1:tile.x2]
    target_w, target_h = tile_wh
    pad_h = target_h - crop.shape[0]
    pad_w = target_w - crop.shape[1]
    if pad_h < 0 or pad_w < 0:
        raise ValueError(f"Crop larger than target: crop={crop.shape}, target={tile_wh}")
    if pad_h or pad_w:
        crop = np.pad(crop, ((0, pad_h), (0, pad_w)), mode=pad_mode)
    return crop


def merge_anomaly_tiles(
    maps: list[np.ndarray],
    tiles: list[Tile],
    out_hw: tuple[int, int],
    fuse: str = "max",
) -> np.ndarray:
    h, w = out_hw
    if fuse not in {"max", "mean"}:
        raise ValueError(f"Unsupported fuse={fuse}")

    if fuse == "max":
        out = np.zeros((h, w), dtype=np.float32)
        for amap, tile in zip(maps, tiles, strict=True):
            th = tile.y2 - tile.y1
            tw = tile.x2 - tile.x1
            out[tile.y1:tile.y2, tile.x1:tile.x2] = np.maximum(
                out[tile.y1:tile.y2, tile.x1:tile.x2], amap[:th, :tw]
            )
        return out

    out = np.zeros((h, w), dtype=np.float32)
    cnt = np.zeros((h, w), dtype=np.float32)
    for amap, tile in zip(maps, tiles, strict=True):
        th = tile.y2 - tile.y1
        tw = tile.x2 - tile.x1
        out[tile.y1:tile.y2, tile.x1:tile.x2] += amap[:th, :tw]
        cnt[tile.y1:tile.y2, tile.x1:tile.x2] += 1
    return out / np.maximum(cnt, 1.0)
```

---

## 9. 代码设计：Backbone 与 patch embedding

### 9.1 `src/steelad/models/backbone.py`

```python
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2
from torchvision.models.feature_extraction import create_feature_extractor


class FeatureBackbone(nn.Module):
    def __init__(self, layers: list[str] | tuple[str, ...] = ("layer2", "layer3"), weights: str = "IMAGENET1K_V2"):
        super().__init__()
        weight_obj = Wide_ResNet50_2_Weights.IMAGENET1K_V2 if weights else None
        base = wide_resnet50_2(weights=weight_obj)
        self.layers = tuple(layers)
        return_nodes = {name: name for name in self.layers}
        self.extractor = create_feature_extractor(base, return_nodes=return_nodes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.extractor(x)


def freeze_backbone_until(model: nn.Module, freeze_until: str = "layer2") -> None:
    freeze = True
    for name, p in model.named_parameters():
        if freeze_until in name:
            freeze = False
        p.requires_grad = not freeze
```

### 9.2 `src/steelad/models/feature_pool.py`

PatchCore 需要把 `layer2`、`layer3` 特征对齐到同一 patch grid，然后 concat。

```python
from __future__ import annotations

import torch
import torch.nn.functional as F


def make_patch_embeddings(features: dict[str, torch.Tensor], normalize: bool = True) -> torch.Tensor:
    """Convert intermediate feature maps into BxNxC patch embeddings.

    Assumes features contain layer2 and layer3. layer3 is upsampled to layer2 grid.
    """
    if "layer2" not in features or "layer3" not in features:
        raise KeyError("Expected layer2 and layer3 features")
    f2 = features["layer2"]
    f3 = features["layer3"]
    f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    emb = torch.cat([f2, f3_up], dim=1)  # B,C,H,W
    if normalize:
        emb = F.normalize(emb, p=2, dim=1)
    b, c, h, w = emb.shape
    return emb.permute(0, 2, 3, 1).reshape(b, h * w, c)


def patch_grid_shape(features: dict[str, torch.Tensor]) -> tuple[int, int]:
    f2 = features["layer2"]
    return int(f2.shape[-2]), int(f2.shape[-1])
```

---

## 10. 代码设计：CutPaste 预训练

### 10.1 目标

使用 `raw_unlabeled/` + `normal_clean/` 学习钢带纹理域内特征。只训练二分类代理任务：原图 tile vs CutPaste 异常 tile。保存 backbone 权重，供 APC 和 PatchCore 使用。

### 10.2 `src/steelad/data/cutpaste.py`

```python
from __future__ import annotations

import random

import numpy as np


def cutpaste_gray(
    gray: np.ndarray,
    min_patch_ratio: float = 0.02,
    max_patch_ratio: float = 0.18,
) -> tuple[np.ndarray, np.ndarray]:
    """Return augmented image and binary pseudo mask.

    The operation copies a random patch from the same image to another location.
    """
    h, w = gray.shape
    area = h * w
    patch_area = random.uniform(min_patch_ratio, max_patch_ratio) * area
    aspect = random.uniform(0.2, 5.0)
    ph = int(max(4, min(h // 2, (patch_area / aspect) ** 0.5)))
    pw = int(max(4, min(w // 2, ph * aspect)))

    sx = random.randint(0, max(0, w - pw))
    sy = random.randint(0, max(0, h - ph))
    dx = random.randint(0, max(0, w - pw))
    dy = random.randint(0, max(0, h - ph))

    out = gray.copy()
    patch = gray[sy:sy + ph, sx:sx + pw].copy()
    # 轻微强度扰动，避免完全无痕复制。
    gain = random.uniform(0.85, 1.15)
    bias = random.uniform(-12, 12)
    patch = np.clip(patch.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    out[dy:dy + ph, dx:dx + pw] = patch

    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[dy:dy + ph, dx:dx + pw] = 1
    return out, mask
```

### 10.3 `src/steelad/training/pretrain_cutpaste.py`

Codex 实现训练入口，核心循环如下：

```python
from __future__ import annotations

import torch
from torch import nn


class CutPasteClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, emb_dim: int):
        super().__init__()
        self.backbone = backbone
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(emb_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        f = feats["layer3"]
        pooled = self.pool(f).flatten(1)
        return self.head(pooled).squeeze(1)
```

训练命令：

```powershell
python -m steelad.cli pretrain-cutpaste `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml
```

输出：

```text
artifacts/checkpoints/backbone_cutpaste.pt
runs/<run_id>/logs/pretrain_cutpaste.log
runs/<run_id>/tensorboard/
```

验收标准：

1. loss 稳定下降；
2. val proxy AUC > 0.80 作为最低门槛；
3. 保存 checkpoint 包含 `model_state_dict`、`config_hash`、`torch_version`、`git_commit`。

---

## 11. 代码设计：APC 风格特征适配

### 11.1 目标

APC 训练不做缺陷类别分类，只学习“正常 vs 异常”的特征分离。损失：

```text
L = λ_cls * BCE(y_img, y_hat)
  + λ_seg * BCE(M_defect, M_hat)
  + λ_rec * MSE(I, I_hat)
```

如果 synthetic defect 没有 mask：

- synthetic 图只用于 image-level cls；
- CutPaste 在线生成样本用于 seg；
- reconstruction 主要在 normal 样本上做。

### 11.2 `src/steelad/models/apc_model.py`

```python
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class SimpleDecoder(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_ch, 1),
        )

    def forward(self, x: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
        y = self.net(x)
        return F.interpolate(y, size=out_hw, mode="bilinear", align_corners=False)


class APCModel(nn.Module):
    def __init__(self, backbone: nn.Module, layer2_ch: int = 512, layer3_ch: int = 1024):
        super().__init__()
        self.backbone = backbone
        fused_ch = layer2_ch + layer3_ch
        self.cls_pool = nn.AdaptiveAvgPool2d(1)
        self.cls_head = nn.Sequential(
            nn.Linear(layer3_ch, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 1),
        )
        self.seg_head = SimpleDecoder(fused_ch, 1)
        self.rec_head = SimpleDecoder(fused_ch, 3)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = self.backbone(x)
        f2 = feats["layer2"]
        f3 = feats["layer3"]
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f2, f3_up], dim=1)
        out_hw = tuple(x.shape[-2:])
        cls = self.cls_head(self.cls_pool(f3).flatten(1)).squeeze(1)
        seg = self.seg_head(fused, out_hw).squeeze(1)
        rec = self.rec_head(fused, out_hw)
        return {"cls_logit": cls, "seg_logit": seg, "rec": rec, "features": feats}
```

### 11.3 `src/steelad/models/losses.py`

```python
from __future__ import annotations

import torch
import torch.nn.functional as F


def apc_loss(
    outputs: dict[str, torch.Tensor],
    images: torch.Tensor,
    image_labels: torch.Tensor,
    masks: torch.Tensor | None,
    weights: dict[str, float],
) -> tuple[torch.Tensor, dict[str, float]]:
    cls_loss = F.binary_cross_entropy_with_logits(outputs["cls_logit"], image_labels.float())

    if masks is not None:
        seg_loss = F.binary_cross_entropy_with_logits(outputs["seg_logit"], masks.float())
    else:
        seg_loss = torch.zeros((), device=images.device)

    # reconstruction 建议只对 normal 或全部样本低权重；由 dataloader 提供 mask 更灵活。
    rec_loss = F.mse_loss(torch.sigmoid(outputs["rec"]), images)

    total = (
        weights.get("cls", 1.0) * cls_loss
        + weights.get("seg", 1.0) * seg_loss
        + weights.get("rec", 0.2) * rec_loss
    )
    logs = {
        "loss_total": float(total.detach().cpu()),
        "loss_cls": float(cls_loss.detach().cpu()),
        "loss_seg": float(seg_loss.detach().cpu()),
        "loss_rec": float(rec_loss.detach().cpu()),
    }
    return total, logs
```

训练命令：

```powershell
python -m steelad.cli train-apc `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml `
  --init-backbone artifacts/checkpoints/backbone_cutpaste.pt
```

输出：

```text
artifacts/checkpoints/apc_feature_adapter.pt
runs/<run_id>/logs/train_apc.log
runs/<run_id>/eval/apc_val_examples/
```

验收标准：

1. classification val AUC > CutPaste-only baseline；
2. synthetic/伪异常上的 seg heatmap 能覆盖贴图区域；
3. 正常图误报热区显著少于未适配 ImageNet backbone。

---

## 12. 代码设计：PatchCore memory bank

### 12.1 原则

只使用 `normal_train.jsonl` 构建 memory bank。任何 synthetic defect、raw unlabeled 均不得进入默认 memory bank。

### 12.2 `src/steelad/patchcore/coreset.py`

初版用近似 greedy coreset。数据量过大时先随机降采样再 greedy。

```python
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.inference_mode()
def approximate_greedy_coreset(
    embeddings: torch.Tensor,
    ratio: float,
    max_vectors: int,
    seed: int = 42,
) -> torch.Tensor:
    """Return selected embeddings.

    embeddings: NxC CPU or CUDA tensor. For Windows prototype, keep implementation pure PyTorch.
    """
    n = embeddings.shape[0]
    target = min(max(1, int(n * ratio)), max_vectors, n)
    g = torch.Generator(device=embeddings.device)
    g.manual_seed(seed)

    embeddings = F.normalize(embeddings.float(), p=2, dim=1)

    # 如果 N 太大，先均匀随机预采样到 max_vectors * 10，避免 O(N*target) 过慢。
    pre_max = min(n, max_vectors * 10)
    if n > pre_max:
        idx = torch.randperm(n, generator=g, device=embeddings.device)[:pre_max]
        embeddings = embeddings[idx]
        n = embeddings.shape[0]
        target = min(target, n)

    first = torch.randint(0, n, (1,), generator=g, device=embeddings.device)
    selected = [first]
    min_dist = torch.cdist(embeddings[first], embeddings).squeeze(0)

    for _ in range(1, target):
        next_idx = torch.argmax(min_dist).view(1)
        selected.append(next_idx)
        dist = torch.cdist(embeddings[next_idx], embeddings).squeeze(0)
        min_dist = torch.minimum(min_dist, dist)

    selected_idx = torch.cat(selected)
    return embeddings[selected_idx]
```

### 12.3 `src/steelad/patchcore/knn.py`

Windows 原生环境不要默认依赖 Faiss GPU。初版用 chunked `torch.cdist + topk`，RTX 4080/5090 上可先保证正确性。

```python
from __future__ import annotations

import torch


@torch.inference_mode()
def knn_l2_scores(
    query: torch.Tensor,
    memory: torch.Tensor,
    k: int = 9,
    chunk_query: int = 8192,
    chunk_memory: int = 65536,
    distance: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute kNN distance from query patches to memory bank.

    query: QxC CUDA tensor
    memory: MxC CUDA tensor
    returns: distances QxK, indices QxK
    """
    if distance != "l2":
        raise ValueError(f"Only l2 distance is supported in MVP, got {distance}")
    if query.ndim != 2 or memory.ndim != 2:
        raise ValueError("query and memory must be 2D tensors")
    if query.shape[1] != memory.shape[1]:
        raise ValueError("Embedding dims mismatch")

    all_dist = []
    all_idx = []
    for qs in range(0, query.shape[0], chunk_query):
        q = query[qs:qs + chunk_query]
        best_d = None
        best_i = None
        for ms in range(0, memory.shape[0], chunk_memory):
            m = memory[ms:ms + chunk_memory]
            d = torch.cdist(q, m, p=2)
            local_d, local_i = torch.topk(d, k=min(k, m.shape[0]), largest=False, dim=1)
            local_i = local_i + ms
            if best_d is None:
                best_d, best_i = local_d, local_i
            else:
                cat_d = torch.cat([best_d, local_d], dim=1)
                cat_i = torch.cat([best_i, local_i], dim=1)
                best_d, order = torch.topk(cat_d, k=min(k, cat_d.shape[1]), largest=False, dim=1)
                best_i = torch.gather(cat_i, 1, order)
        all_dist.append(best_d)
        all_idx.append(best_i)
    return torch.cat(all_dist, dim=0), torch.cat(all_idx, dim=0)
```

### 12.4 Memory bank 构建命令

```powershell
python -m steelad.cli build-bank `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt
```

输出：

```text
artifacts/memory_bank/memory_bank.pt
```

保存格式：

```python
{
  "memory": torch.Tensor,              # CPU tensor, float16 or float32, shape MxC
  "embedding_dim": 1536,
  "layers": ["layer2", "layer3"],
  "coreset_ratio": 0.03,
  "normal_train_count": 160,
  "config_hash": "...",
  "checkpoint_hash": "...",
  "torch_version": "2.9.0+cu130",
  "created_at": "2026-06-16T...",
}
```

验收标准：

1. memory bank 只含 normal train；
2. `M <= max_memory_vectors`；
3. `infer-folder` 能加载并跑通 10 张图；
4. memory bank 与 checkpoint/config hash 不匹配时 CLI 报警。

---

## 13. 代码设计：anomaly map

### 13.1 `src/steelad/patchcore/anomaly_map.py`

```python
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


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


def robust_normalize_map(amap: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo = float(np.quantile(amap, 0.01))
    hi = float(np.quantile(amap, 0.999))
    return np.clip((amap - lo) / max(hi - lo, eps), 0.0, 1.0).astype(np.float32)
```

---

## 14. 代码设计：后处理与 proposal 生成

### 14.1 `src/steelad/postprocess/proposals.py`

```python
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from steelad.data.roi import ValidROI


@dataclass
class Proposal:
    bbox_xyxy: list[int]
    score: float
    score_peak: float
    score_mean: float
    area: int


def bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms(proposals: list[Proposal], iou_thr: float) -> list[Proposal]:
    proposals = sorted(proposals, key=lambda p: p.score, reverse=True)
    kept: list[Proposal] = []
    for p in proposals:
        if all(bbox_iou(p.bbox_xyxy, q.bbox_xyxy) < iou_thr for q in kept):
            kept.append(p)
    return kept


def proposals_from_anomaly_map(
    amap: np.ndarray,
    roi: ValidROI,
    cfg: dict,
) -> list[Proposal]:
    ccfg = cfg["connected_components"]
    tcfg = cfg["threshold"]

    # ROI 外全部置零，硬约束。
    amap2 = amap.copy()
    mask_roi = np.zeros_like(amap2, dtype=bool)
    mask_roi[roi.y1:roi.y2, roi.x1:roi.x2] = True
    amap2[~mask_roi] = 0.0

    global_thr = max(tcfg.get("min_score", 0.0), float(np.quantile(amap2[mask_roi], tcfg["global_quantile"])))
    binary = (amap2 >= global_thr).astype(np.uint8)

    n, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out: list[Proposal] = []
    h, w = amap2.shape

    for label in range(1, n):
        x, y, bw, bh, area = stats[label].tolist()
        if area < ccfg["min_area_px"] or bw < ccfg["min_width_px"] or bh < ccfg["min_height_px"]:
            continue
        if area > ccfg["max_area_ratio"] * h * w:
            continue
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        if aspect > ccfg["max_aspect_ratio"]:
            continue

        comp_mask = labels == label
        vals = amap2[comp_mask]
        peak = float(vals.max())
        mean = float(vals.mean())
        if peak < ccfg["min_peak_score"] or mean < ccfg["min_mean_score"]:
            continue

        bbox = [int(x), int(y), int(x + bw), int(y + bh)]
        # 保证 bbox 与 ROI 相交且不要主要在无效区。
        rx1, ry1, rx2, ry2 = roi.as_xyxy()
        ix1, iy1 = max(bbox[0], rx1), max(bbox[1], ry1)
        ix2, iy2 = min(bbox[2], rx2), min(bbox[3], ry2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        box_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        invalid_overlap = 1.0 - inter / box_area
        if invalid_overlap > ccfg["invalid_roi_overlap_max"]:
            continue

        score = 0.7 * peak + 0.3 * mean
        out.append(Proposal(bbox, score, peak, mean, int(area)))

    out = nms(out, cfg["proposal"]["nms_iou"])
    return out[: cfg["proposal"]["max_proposals_per_image"]]
```

### 14.2 Crop 生成规则

`src/steelad/postprocess/crops.py`：

```python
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
    eb = expand_bbox(bbox, padding, (w, h))
    save_rgb(out_path, crop_rgb(rgb, eb))
    return eb
```

验收标准：

1. 所有 crop 文件可被 PIL 打开；
2. crop 不为空；
3. bbox 坐标对应原图坐标；
4. `padding` 后的 expanded bbox 不越界；
5. crop 至少包含原 bbox 完整区域。

---

## 15. 推理引擎

### 15.1 `src/steelad/infer/engine.py`

Codex 实现以下类。

```python
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from steelad.data.image_io import gray_to_rgb, load_gray
from steelad.data.roi import detect_valid_roi
from steelad.data.tiling import extract_tile, generate_horizontal_tiles, merge_anomaly_tiles
from steelad.patchcore.anomaly_map import patch_scores_to_anomaly_map, robust_normalize_map
from steelad.patchcore.knn import knn_l2_scores


class PatchCoreInferEngine:
    def __init__(self, cfg, backbone, memory: torch.Tensor):
        self.cfg = cfg
        self.device = torch.device(cfg.hardware.device)
        self.backbone = backbone.to(self.device).eval()
        self.memory = memory.to(self.device).float()

    @torch.inference_mode()
    def infer_image_map(self, image_path: str | Path) -> tuple[np.ndarray, list[int]]:
        gray = load_gray(image_path)
        h, w = gray.shape
        roi = detect_valid_roi(gray, **self.cfg.roi)

        scale_maps = []
        for scale in self.cfg.tiling["scales"]:
            tile_wh = tuple(scale["tile_wh"])
            stride_xy = tuple(scale["stride_xy"])
            tiles = generate_horizontal_tiles(
                image_wh=(w, h),
                roi=roi,
                tile_wh=tile_wh,
                stride_xy=stride_xy,
                scale_name=scale["name"],
            )
            tile_maps = []
            for tile in tiles:
                tile_gray = extract_tile(gray, tile, tile_wh, self.cfg.tiling["pad_mode"])
                # TODO: apply torchvision normalization exactly once.
                x = self._to_tensor(tile_gray).to(self.device)
                feats = self.backbone(x)
                emb = self._to_embeddings(feats)           # NxC for one tile
                grid_hw = self._grid_hw(feats)
                dist, _idx = knn_l2_scores(emb, self.memory, **self.cfg.patchcore["knn"])
                patch_scores = dist[:, 0]
                amap_tile = patch_scores_to_anomaly_map(
                    patch_scores,
                    grid_hw=grid_hw,
                    out_hw=(tile_wh[1], tile_wh[0]),
                    gaussian_sigma=self.cfg.patchcore["anomaly_map"]["gaussian_sigma"],
                )
                tile_maps.append(amap_tile)
            scale_map = merge_anomaly_tiles(tile_maps, tiles, (h, w), fuse=self.cfg.tiling["fuse"])
            scale_maps.append(scale_map)

        fused = np.maximum.reduce(scale_maps)
        fused = robust_normalize_map(fused)
        # ROI 外强制置零。
        fused[:, :roi.x1] = 0.0
        fused[:, roi.x2:] = 0.0
        return fused, roi.as_xyxy()

    def _to_tensor(self, gray: np.ndarray) -> torch.Tensor:
        rgb = gray_to_rgb(gray)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - mean) / std

    def _to_embeddings(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        from steelad.models.feature_pool import make_patch_embeddings
        emb = make_patch_embeddings(feats, normalize=self.cfg.model["normalize_embedding"])
        return emb.squeeze(0)

    def _grid_hw(self, feats: dict[str, torch.Tensor]) -> tuple[int, int]:
        from steelad.models.feature_pool import patch_grid_shape
        return patch_grid_shape(feats)
```

训练/建库版本和推理版本必须复用同一个 `_to_tensor` 预处理。Codex 不要复制粘贴出多个不一致的 normalize 函数，应抽到 `data/transforms.py`。

### 15.2 推理命令

单图：

```powershell
python -m steelad.cli infer-image `
  --config configs/default.yaml `
  --profile configs/profiles/deploy_4080.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt `
  --image D:/desktop/steelad/data/raw_unlabeled/coil_000001.jpg `
  --out-dir runs/manual_infer
```

目录：

```powershell
python -m steelad.cli infer-folder `
  --config configs/default.yaml `
  --profile configs/profiles/deploy_4080.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt `
  --input-dir D:/desktop/steelad/data/raw_unlabeled `
  --out-dir runs/20260616_raw_unlabeled_infer
```

输出：

```text
runs/20260616_raw_unlabeled_infer/
├── proposals.jsonl
├── crops/
├── masks/
├── heatmaps/
├── overlays/
└── logs/infer.log
```

---

## 16. Classifier bridge 实现

### 16.1 `src/steelad/infer/classify_adapter.py`

```python
from __future__ import annotations

from pathlib import Path
from typing import Any

from steelad.utils.jsonl import read_jsonl, write_jsonl


def classify_proposals_with_external_classifier(
    manifest_path: str | Path,
    output_path: str | Path,
    classifier_cfg: dict[str, Any],
) -> None:
    from image_classifier import ImageClassifier

    rows = list(read_jsonl(manifest_path))
    crop_rows = [r for r in rows if not r.get("empty") and r.get("crop_path")]
    crop_paths = [r["crop_path"] for r in crop_rows]

    classifier = ImageClassifier(
        model_path=classifier_cfg["model_path"],
        class_names_path=classifier_cfg.get("class_names_path"),
        model_architecture=classifier_cfg.get("model_architecture", "resnet50"),
        num_classes=classifier_cfg.get("num_classes"),
        device=classifier_cfg.get("device", "cuda"),
        input_size=tuple(classifier_cfg.get("input_size", [224, 224])),
        top_k=classifier_cfg.get("top_k", 5),
    )

    results = classifier.predict_batch(
        images=crop_paths,
        batch_size=classifier_cfg.get("batch_size", 32),
        return_top_k=classifier_cfg.get("top_k", 5),
    )

    out = []
    result_iter = iter(results.results)
    for r in rows:
        if r.get("empty") or not r.get("crop_path"):
            r.update({
                "classifier_class_id": None,
                "classifier_class_name": None,
                "classifier_confidence": None,
                "classifier_top_k": [],
                "classifier_error": None,
            })
            out.append(r)
            continue

        cr = next(result_iter)
        r.update({
            "classifier_class_id": cr.class_id,
            "classifier_class_name": cr.class_name,
            "classifier_confidence": cr.confidence,
            "classifier_top_k": cr.top_k_results,
            "classifier_inference_time_ms": cr.inference_time_ms,
            "classifier_error": None,
        })
        out.append(r)

    # 记录失败图片，便于排查。
    if getattr(results, "failed_images", None):
        failed = set(results.failed_images)
        for r in out:
            if r.get("crop_path") in failed:
                r["classifier_error"] = "failed_by_image_classifier"

    write_jsonl(output_path, out)
```

### 16.2 分类命令

```powershell
python -m steelad.cli classify-proposals `
  --config configs/default.yaml `
  --classifier-config configs/classifier.yaml `
  --manifest runs/20260616_raw_unlabeled_infer/proposals.jsonl `
  --output runs/20260616_raw_unlabeled_infer/classified_proposals.jsonl
```

---

## 17. CLI 设计

### 17.1 `src/steelad/cli.py`

```python
from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from steelad.config import load_config

app = typer.Typer(no_args_is_help=True)


@app.command("verify-env")
def verify_env() -> None:
    import torch
    import torchvision

    print(f"torch={torch.__version__}")
    print(f"torchvision={torchvision.__version__}")
    print(f"cuda_runtime={torch.version.cuda}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise typer.Exit(code=2)
    print(f"device={torch.cuda.get_device_name(0)}")
    print(f"capability={torch.cuda.get_device_capability(0)}")


@app.command("data-index")
def data_index(config: Path, profile: Path | None = None, out_dir: Path | None = None) -> None:
    cfg = load_config(config, profile)
    from steelad.data.indexer import build_data_index

    build_data_index(cfg, out_dir=out_dir)


@app.command("pretrain-cutpaste")
def pretrain_cutpaste(config: Path, profile: Path | None = None) -> None:
    cfg = load_config(config, profile)
    from steelad.training.pretrain_cutpaste import run

    run(cfg)


@app.command("train-apc")
def train_apc(config: Path, profile: Path | None = None, init_backbone: Path | None = None) -> None:
    cfg = load_config(config, profile)
    from steelad.training.train_apc import run

    run(cfg, init_backbone=init_backbone)


@app.command("build-bank")
def build_bank(config: Path, profile: Path | None = None, checkpoint: Path | None = None) -> None:
    cfg = load_config(config, profile)
    from steelad.patchcore.memory_bank import build_memory_bank

    build_memory_bank(cfg, checkpoint=checkpoint)


@app.command("calibrate")
def calibrate(config: Path, profile: Path | None = None, checkpoint: Path | None = None, memory_bank: Path | None = None) -> None:
    cfg = load_config(config, profile)
    from steelad.eval.metrics import calibrate_thresholds

    calibrate_thresholds(cfg, checkpoint=checkpoint, memory_bank=memory_bank)


@app.command("infer-folder")
def infer_folder(
    config: Path,
    profile: Path | None = None,
    checkpoint: Path | None = None,
    memory_bank: Path | None = None,
    input_dir: Path = typer.Option(...),
    out_dir: Path = typer.Option(...),
) -> None:
    cfg = load_config(config, profile)
    from steelad.infer.engine import run_infer_folder

    run_infer_folder(cfg, checkpoint=checkpoint, memory_bank=memory_bank, input_dir=input_dir, out_dir=out_dir)


@app.command("classify-proposals")
def classify_proposals(
    config: Path,
    classifier_config: Path,
    manifest: Path,
    output: Path,
) -> None:
    cfg = load_config(config)
    import yaml
    from steelad.infer.classify_adapter import classify_proposals_with_external_classifier

    with open(classifier_config, "r", encoding="utf-8") as f:
        classifier_cfg = yaml.safe_load(f)
    classify_proposals_with_external_classifier(manifest, output, classifier_cfg)


if __name__ == "__main__":
    app()
```

---

## 18. 端到端任务流程

### Task 00：环境搭建

目标：在 Windows 本机创建可运行 CUDA 的 Python 3.10 环境。

命令：

```powershell
cd D:/desktop/steelad
powershell -ExecutionPolicy Bypass -File scripts/setup_env.ps1
```

验收：

```powershell
python -m steelad.cli verify-env
```

必须看到 `cuda_available=True`。

---

### Task 01：数据索引与 split

目标：扫描三类目录、检测尺寸、生成 deterministic split、预计算 ROI。

命令：

```powershell
python -m steelad.cli data-index `
  --config configs/default.yaml `
  --out-dir runs/000_data_index
```

输出：

```text
runs/000_data_index/normal_train.jsonl
runs/000_data_index/normal_val.jsonl
runs/000_data_index/raw_unlabeled.jsonl
runs/000_data_index/synthetic_train.jsonl
runs/000_data_index/synthetic_val.jsonl
runs/000_data_index/roi_preview/*.jpg
```

验收：

1. 所有图像尺寸为 2048×512；异常尺寸写入 `bad_images.jsonl`；
2. ROI overlay 预览中黑边被排除；
3. split 固定随机种子，重复运行结果一致。

---

### Task 02：ROI 与 tiling 单元测试

命令：

```powershell
pytest tests/test_roi.py tests/test_tiling.py -q
```

验收：全部通过。

---

### Task 03：CutPaste 钢带域预训练

开发机 smoke：

```powershell
python -m steelad.cli pretrain-cutpaste `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml
```

训练机正式：

```powershell
python -m steelad.cli pretrain-cutpaste `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml
```

输出：`artifacts/checkpoints/backbone_cutpaste.pt`

验收：

1. checkpoint 可加载；
2. 10 张正常 tile 和 10 张 CutPaste tile 推理不报错；
3. TensorBoard loss 正常下降。

---

### Task 04：APC 特征适配训练

开发机 smoke：

```powershell
python -m steelad.cli train-apc `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml `
  --init-backbone artifacts/checkpoints/backbone_cutpaste.pt
```

训练机正式：

```powershell
python -m steelad.cli train-apc `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml `
  --init-backbone artifacts/checkpoints/backbone_cutpaste.pt
```

输出：`artifacts/checkpoints/apc_feature_adapter.pt`

验收：

1. cls loss、seg loss、rec loss 均能正常计算；
2. 正常 batch label 全 0、synthetic/CutPaste batch label 为 1；
3. 如果 synthetic mask 缺失，日志明确显示 `use_cutpaste_masks_when_no_synthetic_masks=True`；
4. 可保存 val overlay。

---

### Task 05：构建 PatchCore memory bank

```powershell
python -m steelad.cli build-bank `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt
```

验收：

1. memory bank `MxC`，C 等于配置 embedding_dim；
2. M 不超过 `max_memory_vectors`；
3. 构建日志记录 normal train 数量；
4. 不读取 raw/synthetic 文件。

---

### Task 06：阈值标定

```powershell
python -m steelad.cli calibrate `
  --config configs/default.yaml `
  --profile configs/profiles/train_5090.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt
```

输出：

```text
artifacts/calibration/postprocess_calibration.json
runs/<run_id>/calibration/grid_results.csv
runs/<run_id>/calibration/overlays/
```

验收：

1. 正常验证图平均 proposals 数可控，先目标 `<= 1.0 / image`；
2. synthetic 验证图缺陷覆盖率尽量高；
3. 保存最佳后处理参数，并可覆盖 `configs/default.yaml` 中 postprocess 部分。

---

### Task 07：批量推理生成 proposals

```powershell
python -m steelad.cli infer-folder `
  --config configs/default.yaml `
  --profile configs/profiles/deploy_4080.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt `
  --input-dir D:/desktop/steelad/data/raw_unlabeled `
  --out-dir runs/001_raw_unlabeled_infer
```

验收：

1. `proposals.jsonl` 每张图至少一条记录；无 proposal 时 `empty=true`；
2. crop 文件存在且可打开；
3. 所有 bbox 在原图范围内；
4. heatmap 与 overlay 对齐原图 2048×512；
5. 黑边不产生 proposal。

---

### Task 08：调用外部分类器

准备 `configs/classifier.yaml`：

```yaml
model_path: "D:/desktop/steelad/classifier/models/resnet50.pth"
class_names_path: "D:/desktop/steelad/classifier/models/classes.json"
model_architecture: "resnet50"
num_classes: null
input_size: [224, 224]
device: "cuda"
top_k: 5
batch_size: 32
```

命令：

```powershell
python -m steelad.cli classify-proposals `
  --config configs/default.yaml `
  --classifier-config configs/classifier.yaml `
  --manifest runs/001_raw_unlabeled_infer/proposals.jsonl `
  --output runs/001_raw_unlabeled_infer/classified_proposals.jsonl
```

验收：

1. 每个非空 proposal 都有 `classifier_class_id/class_name/confidence`；
2. 空 proposal 被保留但分类字段为 null；
3. `failed_images` 被写入对应记录的 `classifier_error`。

---

### Task 09：评估与人工复核

指标优先级：

1. proposal recall：有 mask/bbox 时计算 `recall@IoU>=0.10/0.30`；
2. 每图平均 proposal 数；
3. normal false proposal rate；
4. pixel AP / PRO / PIMO 可作为增强项；
5. image-level AUROC 仅作辅助，不作为主目标。

人工复核输出：

```text
runs/<run_id>/review/
├── top_score_overlays/
├── random_normal_overlays/
├── false_positive_candidates/
└── review_sheet.csv
```

---

## 19. Codex 实现顺序

按下面顺序提交小 PR，便于网页 GPT / Codex 代码审查。

### PR 1：工程骨架与环境

实现：

```text
environment.yml
pyproject.toml
scripts/setup_env.ps1
src/steelad/config.py
src/steelad/cli.py verify-env
```

验收：`python -m steelad.cli verify-env`。

### PR 2：数据读取、ROI、tiling

实现：

```text
image_io.py
roi.py
tiling.py
indexer.py
tests/test_roi.py
tests/test_tiling.py
```

验收：`data-index` 生成 split 和 ROI preview。

### PR 3：backbone 与 feature embedding

实现：

```text
backbone.py
feature_pool.py
transforms.py
checkpoint utils
```

验收：随机 512×512 tile 输出 `layer2/layer3` 和 patch embeddings。

### PR 4：CutPaste pretrain

实现：

```text
cutpaste.py
datasets.py
pretrain_cutpaste.py
training/loops.py
```

验收：dev profile 3 epochs 完整跑通。

### PR 5：APC train

实现：

```text
apc_model.py
losses.py
train_apc.py
```

验收：dev profile 3 epochs 完整跑通并保存 overlay。

### PR 6：PatchCore memory bank

实现：

```text
memory_bank.py
coreset.py
knn.py
anomaly_map.py
```

验收：构建小 memory bank，并对 2 张图输出 anomaly map。

### PR 7：proposal 后处理与 manifest

实现：

```text
threshold.py
proposals.py
crops.py
infer/engine.py
jsonl.py
```

验收：`infer-folder` 生成 crops、heatmaps、proposals.jsonl。

### PR 8：Classifier bridge

实现：

```text
infer/classify_adapter.py
configs/classifier.yaml
```

验收：用 mock ImageClassifier 或真实分类器完成批量分类。

### PR 9：评估与报告

实现：

```text
eval/metrics.py
eval/report.py
calibrate command
```

验收：输出 `grid_results.csv` 和 review overlays。

---

## 20. Smoke test 脚本

### 20.1 `scripts/run_smoke.ps1`

```powershell
$ErrorActionPreference = "Stop"
conda activate steelad-cu130

python -m steelad.cli verify-env

python -m steelad.cli data-index `
  --config configs/default.yaml `
  --out-dir runs/smoke_data_index

python -m steelad.cli pretrain-cutpaste `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml

python -m steelad.cli train-apc `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml `
  --init-backbone artifacts/checkpoints/backbone_cutpaste.pt

python -m steelad.cli build-bank `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt

python -m steelad.cli infer-folder `
  --config configs/default.yaml `
  --profile configs/profiles/dev_5070.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt `
  --input-dir D:/desktop/steelad/data/test_pasted_defects `
  --out-dir runs/smoke_infer

pytest -q
```

---

## 21. 关键质量控制点

### 21.1 不允许出现的实现问题

1. 不得把 `raw_unlabeled/` 或 `test_pasted_defects/` 混入 PatchCore memory bank。
2. 不得在训练和推理使用不同 ROI 逻辑。
3. 不得整图直接 resize 到 512×512 后推理，否则横向细节会损失。
4. 不得只输出 heatmap，不输出 manifest 和 crop。
5. 不得默认依赖 Windows 上的 Faiss GPU。
6. 不得让 `uv sync` 自动替换 PyTorch CUDA wheel。
7. 不得让下游分类器重新猜原图路径；manifest 必须保留 `image_path`。

### 21.2 必须记录的元数据

每个 run 记录：

```json
{
  "run_id": "20260616_001",
  "git_commit": "...",
  "config_hash": "...",
  "torch_version": "2.9.0+cu130",
  "torchvision_version": "0.24.0+cu130",
  "cuda_runtime": "13.0",
  "gpu_name": "NVIDIA GeForce RTX 5090",
  "normal_train_count": 160,
  "memory_vectors": 250000
}
```

---

## 22. 初始参数建议

| 参数 | 初始值 | 后续调参方向 |
|---|---:|---|
| `coreset_ratio` | 0.03 | memory 太大降到 0.01；漏检多升到 0.05 |
| `num_neighbors/k` | 9 | 时延高可降到 3/5；鲁棒性不足保持 9 |
| 主 tile | 512×512 stride 384 | 小缺陷优先保持 |
| 副 tile | 768×512 stride 512 | 长条缺陷更稳 |
| `max_proposals_per_image` | 5 | 分类器压力大降到 3；漏检多升到 8 |
| `padding_px` | 24 | 分类器需要上下文可升到 32/48 |
| `min_area_px` | 24 | 噪声多升高；小缺陷漏检降低 |
| `global_quantile` | 0.995 | 误报多升高；漏检多降低 |

---

## 23. 最小可用版本验收

当以下命令链在 RTX 5070 开发机上全部通过，即视为最小可用版本完成：

```powershell
python -m steelad.cli verify-env
pytest -q
python -m steelad.cli data-index --config configs/default.yaml --out-dir runs/mvp_index
python -m steelad.cli pretrain-cutpaste --config configs/default.yaml --profile configs/profiles/dev_5070.yaml
python -m steelad.cli train-apc --config configs/default.yaml --profile configs/profiles/dev_5070.yaml --init-backbone artifacts/checkpoints/backbone_cutpaste.pt
python -m steelad.cli build-bank --config configs/default.yaml --profile configs/profiles/dev_5070.yaml --checkpoint artifacts/checkpoints/apc_feature_adapter.pt
python -m steelad.cli infer-folder --config configs/default.yaml --profile configs/profiles/dev_5070.yaml --checkpoint artifacts/checkpoints/apc_feature_adapter.pt --memory-bank artifacts/memory_bank/memory_bank.pt --input-dir D:/desktop/steelad/data/test_pasted_defects --out-dir runs/mvp_infer
```

必须产出：

```text
runs/mvp_infer/proposals.jsonl
runs/mvp_infer/crops/*.jpg
runs/mvp_infer/heatmaps/*.png
runs/mvp_infer/overlays/*.png
```

`proposals.jsonl` 中每条非空记录必须包含：

```text
image_path
proposal_id
bbox_xyxy
score
crop_path
valid_roi_xyxy
padding
empty=false
```

---

## 24. 给 Codex 的实现提示

可直接把下面 prompt 给 Codex 分 PR 执行：

```text
You are implementing a Windows-native PyTorch 2.9.0/cu130 project for steel strip anomaly proposal generation.
Follow PLAN.md exactly.
Do not use WSL, Docker, or Faiss GPU.
Do not put raw_unlabeled or synthetic defect images into the PatchCore memory bank.
Use conda only for the environment and uv for Python packages.
Torch/torchvision/torchaudio are protected pinned packages installed from the cu130 PyTorch wheel index.
Implement small modules with tests first: config, image_io, roi, tiling, jsonl.
Expose all workflows through python -m steelad.cli.
The final inference artifact is proposals.jsonl plus crop images; it must contain crop_path and image_path for the external ImageClassifier.
```

---

## 25. 后续扩展，不属于 MVP

1. 人工快筛 `raw_unlabeled/` 中低异常分正常图，追加到 memory bank。
2. 将 KNN 后端替换成可控 ANN；Windows 下先不做 Faiss GPU。
3. 接入真实 synthetic mask 或 bbox，提高 calibration 的可信度。
4. 增加 ONNX/TensorRT 部署路线；当前不做。
5. 增加主动学习：分类器低置信 proposal 自动进入人工复核队列。

---

## 26. 完成定义

本项目完成时，应满足：

1. Windows 原生可安装、可训练、可推理；
2. RTX 5070 可跑 smoke，RTX 5090 可正式训练，RTX 4080 可批量推理；
3. 输入为 2048×512 灰度 jpg；
4. 左右黑边被统一屏蔽；
5. memory bank 只由人工确认正常图建立；
6. 输出 manifest 与 crops 可直接被 `ImageClassifier.predict_batch` 消费；
7. 每张图的 proposal 数可控；
8. 所有关键产物带 config hash、git commit、torch/cuda 元数据；
9. 代码可由 Git 管理并便于网页 GPT / Codex 逐文件审查。
