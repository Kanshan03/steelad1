# SteelAD Test Results

Updated: 2026-06-17

## 1. Environment

| Item | Value |
|---|---|
| OS/runtime | Windows native |
| Python | 3.10.20 |
| PyTorch | 2.9.0+cu130 |
| Torchvision | 0.24.0+cu130 |
| CUDA runtime | 13.0 |
| GPU used for formal local run | NVIDIA GeForce RTX 5070 |
| Project env | `C:\Users\kans\.conda\envs\steelad-cu130` |

Verified command:

```powershell
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m steelad.cli verify-env
```

## 2. Dataset Index

Source: `runs/formal_data_index/summary.jsonl`

| Split | Count |
|---|---:|
| normal_train | 110 |
| normal_val | 27 |
| raw_unlabeled | 2415 |
| synthetic_train | 4240 |
| synthetic_val | 1060 |
| bad_images | 0 |

Notes:

- Image format target: 2048x512 grayscale JPG.
- ROI is detected per image to exclude left/right black background.
- PatchCore memory bank uses only `normal_train`.

## 3. Formal Training Results

### 3.1 CutPaste Domain Pretraining

Source: `runs/formal_training/logs/pretrain_cutpaste.out.log`

| Metric | Value |
|---|---:|
| Epochs | 40 |
| Initial loss epoch 1 | 0.24562373124139653 |
| Final loss epoch 40 | 0.028032949070419748 |
| Checkpoint | `artifacts/checkpoints/backbone_cutpaste.pt` |
| Checkpoint size | 101843819 bytes |

### 3.2 APC Feature Adapter Training

Source: `runs/formal_training/logs/train_apc.out.log`

| Metric | Epoch 1 | Epoch 80 |
|---|---:|---:|
| loss_total | 0.5076621120204012 | 0.02076522076572731 |
| loss_cls | 0.4610974611556333 | 0.006992273613590272 |
| loss_seg | 0.031144624523860225 | 0.0024781658035251024 |
| loss_rec | 0.07710013322344741 | 0.0564739061529754 |

| Artifact | Value |
|---|---|
| Checkpoint | `artifacts/checkpoints/apc_feature_adapter.pt` |
| Checkpoint size | 167950723 bytes |

## 4. PatchCore Memory Bank

Source: `runs/formal_raw_unlabeled_infer_v2/run_metadata.json`

| Metric | Value |
|---|---:|
| Memory vectors | 5913 |
| Embedding dimension | 1536 |
| Coreset ratio | 0.03 |
| Source | normal_train_only |
| Normal train image count | 110 |
| Memory bank artifact | `artifacts/memory_bank/memory_bank.pt` |
| Memory bank size | 36337157 bytes |

Data-leakage guard:

- `raw_unlabeled` was not used in memory bank.
- `test_pasted_defects` was not used in memory bank.

## 5. Calibration Result

Source: `artifacts/calibration/postprocess_calibration.json`

| Calibration Item | Value |
|---|---:|
| global_quantile | 0.999 |
| min_area_px | 96 |
| min_peak_score | 0.55 |
| normal_images sampled | 20 |
| synthetic_images sampled | 50 |
| normal_avg_proposals | 2.75 |
| synthetic_avg_proposals | 2.54 |
| synthetic_image_hit_rate | 1.0 |

Calibration caveat:

- This is weak calibration because synthetic paste masks/bboxes were not available.
- Selection used proposal count and synthetic image hit rate rather than full IoU recall.

## 6. Raw Unlabeled Inference Runs

### 6.1 First Formal Inference

Run: `runs/formal_raw_unlabeled_infer`

| Metric | Value |
|---|---:|
| Images | 2415 |
| Manifest rows | 6509 |
| Non-empty proposals | 6501 |
| Empty records | 8 |
| Average proposals/image | 2.6919254658385094 |
| Background proposals after classifier | 1766 |
| Non-background proposals after classifier | 4735 |
| Manifest validation | valid=True |

Known issue:

- Looser ROI borders produced visible edge/black-background candidates.

### 6.2 Recall-First V2 Inference

Run: `runs/formal_raw_unlabeled_infer_v2`

| Metric | Value |
|---|---:|
| Images | 2415 |
| Manifest rows | 18003 |
| Non-empty proposals | 17947 |
| Empty records | 56 |
| Average proposals/image | 7.4315 |
| Background proposals after classifier | 971 |
| Non-background proposals after classifier | 16976 |
| Failed classifier images | 0 |
| Manifest validation | valid=True |

Improvements:

- Stricter ROI excludes dim black-edge columns.
- `roi_border_exclusion_px` prevents ROI-edge proposals.
- Anomaly score normalization no longer clips high values at 1.0.
- Recall-first profile produces more candidates for classifier/human review.

## 7. Classifier Summary For V2

Source: `runs/formal_raw_unlabeled_infer_v2/review/classifier_summary.csv`

Top classes by proposal count:

| Class | Background | Proposal Count | Image Count | Mean Confidence | Max Confidence |
|---|---:|---:|---:|---:|---:|
| 线性夹杂2 | False | 6886 | 2018 | 0.6025135133663236 | 0.9940739274024963 |
| 划伤亮 | False | 4999 | 1884 | 0.7027490669908011 | 0.9980378746986389 |
| 线性夹杂3-气孔脱皮 | False | 2153 | 1421 | 0.7180114133907262 | 0.9999750852584839 |
| 划伤暗 | False | 1547 | 982 | 0.6148960926818632 | 0.99936443567276 |
| 背景白斑 | True | 872 | 517 | 0.7714304245427388 | 0.99998939037323 |
| 线性夹杂边部 | False | 278 | 254 | 0.4955129067835619 | 0.9809529185295105 |
| 三类脱皮 | False | 266 | 242 | 0.575625228030341 | 0.9974494576454163 |
| 刮伤-亮划伤 | False | 209 | 195 | 0.5307509452817543 | 0.9846363067626953 |
| 卷曲痕 | False | 207 | 191 | 0.4840967899215394 | 0.9997113347053528 |
| 轧入异物 | False | 87 | 82 | 0.39185466060693236 | 0.9724165797233582 |
| 轧制印 | False | 74 | 67 | 0.31434203684329987 | 0.5974527597427368 |
| 焊缝冲孔 | False | 55 | 52 | 0.3224702062931928 | 0.9989538192749023 |

Interpretation:

- These are classifier predictions on recall-first proposals, not final ground truth labels.
- The proposal generator intentionally over-supplies candidates.
- Background classes still appear, but the count is lower in V2 than in the first formal run.

## 8. Debug Recall Iterations

| Run | Purpose | Result |
|---|---|---|
| `runs/debug_recall_infer_v3` | Early recall debug | Found big misses and black-background candidates. |
| `runs/debug_recall_50_v2_edge8` | Relax ROI edge filtering | Helped edge defects but some dark defects remained incomplete. |
| `runs/debug_recall_50_v3_close35` | Global close/dilate experiment | Rejected: boxes became too large and merged separate areas. |
| `runs/debug_1018_v4_merge_gap` | Nearby candidate merge experiment | Rejected: merged right dark defect with separate left response. |
| `runs/debug_recall_50_v4_balanced` | Restore conservative dilation | Better balanced baseline. |
| `runs/debug_recall_50_v5_dark_blob` | Local grayscale dark-blob supplement | Accepted direction: boxes dark defect body without global merge. |

## 9. Local Dark-Blob Supplement Check

Run: `runs/debug_recall_50_v5_dark_blob`

| Metric | Value |
|---|---:|
| Images | 50 |
| Proposal rows | 3020 |
| Average rows/image | 60.4 |
| Minimum rows/image | 22 |
| Maximum rows/image | 80 |

Key checked image:

| Image | Candidate | Raw bbox | Score | Padding | Expanded crop bbox |
|---|---|---|---:|---:|---|
| 1018.jpg | 1018_p00 | [1728, 81, 1772, 155] | 1.911767122480604 | 58 | [1670, 23, 1800, 213] |
| 1018.jpg | 1018_p02 | [1635, 96, 1733, 153] | 0.9854832053184508 | 80 | [1555, 16, 1800, 233] |

Interpretation:

- `1018_p00` is the local dark-blob supplement for the right-side dark defect body.
- `1018_p02` is the separate left heatmap response. It was not merged into the right dark defect body.
- This matches the intended fix: complete the dark defect body, but avoid broad merge boxes.

Overlay outputs:

```text
runs/debug_recall_50_v5_dark_blob/boxed_overlays_raw/
runs/debug_recall_50_v5_dark_blob/boxed_overlays/
```

## 10. Code Quality Verification

Latest verified after dark-blob supplement:

```powershell
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src tests
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q
```

Results:

| Check | Result |
|---|---|
| Ruff | All checks passed |
| Pytest | 40 passed |

## 11. Git Milestones

Recent commits:

| Commit | Summary |
|---|---|
| `acc0e01` | improve proposal recall for photometric defects |
| `363a72c` | relax recall profile proposal threshold |
| `d90ccc1` | add adaptive crops and small defect contrast recall |
| `8bc14cf` | relax roi edge filter for recall profile |
| `211101e` | merge fragmented recall components |
| `fec8b56` | restore conservative component dilation |
| `e543f3d` | add local dark blob proposal supplement |

Note:

- `211101e` was an experiment that over-merged candidates.
- `fec8b56` restored conservative component dilation.
- `e543f3d` implements the accepted local dark-blob supplement direction.
