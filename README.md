# steelad

Windows-native PatchCore proposal generator for 2048x512 grayscale steel strip images.

The project exposes workflows through:

```powershell
python -m steelad.cli --help
```

PyTorch is intentionally not listed in `pyproject.toml`; install the pinned CUDA wheel set with `scripts/setup_env.ps1`.

Current verified environment:

```text
python 3.10.20
torch 2.9.0+cu130
torchvision 0.24.0+cu130
cuda runtime 13.0
gpu NVIDIA GeForce RTX 5070
```

Basic checks:

```powershell
$env:PYTHONUTF8="1"
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m steelad.cli verify-env
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m steelad.cli data-index --config configs/default.yaml --out-dir runs/mvp_index
```

End-to-end smoke:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_smoke.ps1
```

P6-D candidate pipeline deployment entry:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 -ImageIds 1016 -NoTrtFallback
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 -ImageIds 1016,1040,1042,1090,1139,1188,1209 -NoTrtFallback -Classify
```

The wrapper defaults to `configs/profiles/p6d_5070_candidate_stream.yaml`. Online runs write
proposal, summary, metadata, timing, and fallback JSON only; classification is optional and is
excluded from candidate timing. See `docs/fast_profile_deployment_guide.md` for directory batches,
benchmark accounting, fallback gates, and P6-C/P4-D rollback commands.

This uses `configs/profiles/smoke.yaml` to avoid ImageNet weight downloads and limit training/build work to a few images. It verifies environment, data indexing, CutPaste training, APC training, PatchCore memory bank build, inference, manifest/crop generation, external classifier bridge output, review package generation, run manifest export, and tests.

Full workflow entry points:

```powershell
python -m steelad.cli data-index --config configs/default.yaml --out-dir runs/000_data_index
python -m steelad.cli pretrain-cutpaste --config configs/default.yaml --profile configs/profiles/train_5090.yaml
python -m steelad.cli train-apc --config configs/default.yaml --profile configs/profiles/train_5090.yaml --init-backbone artifacts/checkpoints/backbone_cutpaste.pt
python -m steelad.cli build-bank --config configs/default.yaml --profile configs/profiles/train_5090.yaml --checkpoint artifacts/checkpoints/apc_feature_adapter.pt
python -m steelad.cli calibrate --config configs/default.yaml --profile configs/profiles/train_5090.yaml --checkpoint artifacts/checkpoints/apc_feature_adapter.pt --memory-bank artifacts/memory_bank/memory_bank.pt
python -m steelad.cli infer-folder --config configs/default.yaml --profile configs/profiles/deploy_4080.yaml --checkpoint artifacts/checkpoints/apc_feature_adapter.pt --memory-bank artifacts/memory_bank/memory_bank.pt --input-dir D:/desktop/steelad/data/raw_unlabeled --out-dir runs/raw_unlabeled_infer
python -m steelad.cli validate-manifest --manifest runs/raw_unlabeled_infer/proposals.jsonl
python -m steelad.cli classify-proposals --config configs/default.yaml --classifier-config configs/classifier.yaml --manifest runs/raw_unlabeled_infer/proposals.jsonl --output runs/raw_unlabeled_infer/classified_proposals.jsonl
python -m steelad.cli review-run --run-dir runs/raw_unlabeled_infer --manifest runs/raw_unlabeled_infer/classified_proposals.jsonl
python -m steelad.cli export-run-manifest --run-dir runs/raw_unlabeled_infer --output runs/raw_unlabeled_infer/run_manifest.json
```

The classifier bridge first tries `ImageClassifier/image_classifier.cp310-win_amd64.pyd`. The provided classifier artifact is `maxvit_tiny_tf_224`, which the `.pyd` reports as unsupported, so the bridge also has an enabled `timm` fallback for that checkpoint while preserving the same output schema.

Review outputs are written to:

```text
runs/<run_id>/review/
├── top_score_overlays/
├── random_normal_overlays/
├── false_positive_candidates/
└── review_sheet.csv
```

Architecture and reporting materials are under `docs/`:

- `docs/steelad_algorithm_materials.md`: algorithm architecture, data flow, and diagram prompts.
- `docs/steelad_test_results.md`: training, inference, classifier, and debug result tables.
- `docs/steelad_web_gpt_prompt.md`: Chinese prompt that can be pasted into web GPT to generate diagrams.
