# SteelAD Implementation Status

Implemented against `steelad_unsupervised_patchcore_plan.md`:

- Windows conda/uv environment with PyTorch 2.9.0 + cu130 verified on RTX 5070.
- `python -m steelad.cli` workflows: `verify-env`, `data-index`, `pretrain-cutpaste`, `train-apc`, `build-bank`, `calibrate`, `infer-image`, `infer-folder`, `classify-proposals`, `validate-manifest`, `review-run`, `export-run-manifest`.
- ROI detection, horizontal tiling, shared preprocessing, WideResNet50 feature extraction, PatchCore memory bank, chunked PyTorch KNN, anomaly map generation, proposal postprocess, crop/mask/heatmap/overlay output.
- Data split discipline: memory bank uses only `normal_clean` train split; `raw_unlabeled` is only used for CutPaste pretraining by default; synthetic data is excluded from memory bank.
- External classifier bridge for `ImageClassifier/`, including class JSON normalization and a `timm` fallback for the provided `maxvit_tiny_tf_224` checkpoint because the `.pyd` reports that architecture as unsupported.
- Run metadata files for data indexing, inference, and classifier runs.
- `validate-manifest` checks bbox bounds, crop/mask/heatmap existence, and empty-record schema.
- `review-run` writes top-score overlays, random empty/normal overlays, false-positive candidate overlays, and `review_sheet.csv`.
- `export-run-manifest` writes a JSON run inventory with metadata, manifest summaries, review summary, file sizes, timestamps, and optional SHA-256 hashes.

Verified commands:

```powershell
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m steelad.cli verify-env
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src tests
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q
powershell -ExecutionPolicy Bypass -File scripts/run_smoke.ps1
```

Current smoke evidence:

- `runs/smoke_infer/proposals.jsonl` validates with `valid=True`.
- `runs/smoke_infer/classified_proposals.jsonl` contains classifier fields for non-empty proposals.
- `artifacts/memory_bank/smoke_memory_bank.pt` contains `64 x 1536` vectors from 2 normal train images.
- `runs/smoke_infer/run_metadata.json` records config hash, torch/torchvision/CUDA versions, GPU, checkpoint hash, memory bank hash, and memory source metadata.
- `pytest -q` currently passes 27 tests.

Known boundary:

- Smoke uses `configs/profiles/smoke.yaml`, random initialization, and one training step per stage to verify wiring. It is not a trained production model.
- Real quality still requires the full `train_5090` training run and threshold adjustment on validation data.
