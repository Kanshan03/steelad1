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
- `classifier-report` writes classifier-oriented review outputs: `classifier_summary.csv`, `classifier_candidates.csv`, and per-class top crop/overlay folders.
- `draw-boxes` writes full-size original-image PNGs with proposal boxes and classifier labels.
- `export-run-manifest` writes a JSON run inventory with metadata, manifest summaries, review summary, file sizes, timestamps, and optional SHA-256 hashes.
- Recall profile includes a local grayscale/morphology dark-blob supplement for dark defect body boxes, without globally merging adjacent heatmap candidates.

Verified commands:

```powershell
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m steelad.cli verify-env
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src tests
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q
powershell -ExecutionPolicy Bypass -File scripts/run_smoke.ps1
```

Formal RTX 5070 run completed on 2026-06-16:

- Data index: `runs/formal_data_index/summary.jsonl`
  - normal train: 110
  - normal val: 27
  - raw unlabeled: 2415
  - synthetic train: 4240
  - synthetic val: 1060
  - bad images: 0
- CutPaste pretrain: 40 epochs, final loss `0.028032949070419748`
  - checkpoint: `artifacts/checkpoints/backbone_cutpaste.pt`
- APC train: 80 epochs, final `loss_total=0.02076522076572731`, `loss_cls=0.006992273613590272`, `loss_seg=0.0024781658035251024`, `loss_rec=0.0564739061529754`
  - checkpoint: `artifacts/checkpoints/apc_feature_adapter.pt`
- PatchCore memory bank:
  - artifact: `artifacts/memory_bank/memory_bank.pt`
  - shape: `5913 x 1536`
  - source: `normal_train_only`
  - normal train count: 110
- Calibration:
  - artifact: `artifacts/calibration/postprocess_calibration.json`
  - selected grid: `global_quantile=0.999`, `min_area_px=96`, `min_peak_score=0.55`
  - weak validation result: normal average proposals `2.75`, synthetic average proposals `2.54`, synthetic image hit rate `1.0`
  - note: this is a recall-first setting; normal images may still produce candidate boxes, which are expected to be filtered by the downstream classifier/review stage.
- Raw unlabeled inference:
  - run: `runs/formal_raw_unlabeled_infer`
  - images: 2415
  - manifest rows: 6509
  - non-empty proposals: 6501
  - empty records: 8
  - average proposals per image: `2.6919254658385094`
  - manifest validation: `valid=True`
  - classifier output: `runs/formal_raw_unlabeled_infer/classified_proposals.jsonl`
  - review sheet: `runs/formal_raw_unlabeled_infer/review/review_sheet.csv`
  - classifier summary: `runs/formal_raw_unlabeled_infer/review/classifier_summary.csv`
  - classifier candidates: `runs/formal_raw_unlabeled_infer/review/classifier_candidates.csv`
  - per-class top crops: `runs/formal_raw_unlabeled_infer/review/classifier_top_crops/`
  - classifier split: 1766 background proposals, 4735 non-background proposals
  - boxed original overlays: `runs/formal_raw_unlabeled_infer/boxed_overlays/` with 2407 images
  - boxed original overlays without background classes: `runs/formal_raw_unlabeled_infer/boxed_overlays_no_background/` with 2135 images
  - run manifest: `runs/formal_raw_unlabeled_infer/run_manifest.json`
- Recall-first v2 rerun after ROI/black-edge fix:
  - run: `runs/formal_raw_unlabeled_infer_v2`
  - profile: `configs/profiles/formal_5070_recall.yaml`
  - stricter ROI excludes dim black edge columns with `min_col_mean=20.0`, `margin_x=0`, and `roi_border_exclusion_px=16`
  - anomaly maps no longer clip high scores at 1.0, so proposal ranking has more separation
  - images: 2415
  - manifest rows: 18003
  - non-empty proposals: 17947
  - average proposals per image: `7.431469979296066`
  - ROI outside proposals: 0
  - ROI edge-band proposals within 16 px of valid ROI border: 0
  - manifest validation: `valid=True`
  - classifier output: `runs/formal_raw_unlabeled_infer_v2/classified_proposals.jsonl`
  - classifier split: 971 background proposals, 16976 non-background proposals
  - boxed original overlays: `runs/formal_raw_unlabeled_infer_v2/boxed_overlays/` with 2359 images
  - boxed original overlays without background classes: `runs/formal_raw_unlabeled_infer_v2/boxed_overlays_no_background/` with 2345 images
  - run manifest: `runs/formal_raw_unlabeled_infer_v2/run_manifest.json`

Current smoke evidence:

- `runs/smoke_infer/proposals.jsonl` validates with `valid=True`.
- `runs/smoke_infer/classified_proposals.jsonl` contains classifier fields for non-empty proposals.
- `artifacts/memory_bank/smoke_memory_bank.pt` contains `64 x 1536` vectors from 2 normal train images.
- `runs/smoke_infer/run_metadata.json` records config hash, torch/torchvision/CUDA versions, GPU, checkpoint hash, memory bank hash, and memory source metadata.
- `pytest -q` currently passes 40 tests.

Current recall debug evidence:

- `runs/debug_recall_50_v5_dark_blob/` contains a 50-image recall check with classified proposals and both raw/expanded full-size overlays.
- For `1018.jpg`, the right-side dark defect body has a local dark-blob candidate at `[1728, 81, 1772, 155]`, while the adjacent left heatmap response remains a separate candidate instead of being merged into one broad box.

Known boundary:

- Smoke uses `configs/profiles/smoke.yaml`, random initialization, and one training step per stage to verify wiring. It is not a trained production model.
- Formal RTX 5070 training has completed. Current thresholds intentionally favor recall over false-positive suppression, so production quality should be judged through classifier output and human review overlays.
- Prefer `runs/formal_raw_unlabeled_infer_v2` over the first formal inference run; the first run used looser ROI borders and produced visible edge/black-background candidates.
- The `train_5090` profile remains available for a larger training-machine run.
