$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
conda activate steelad-cu130

python -m steelad.cli verify-env
python -m steelad.cli data-index --config configs/default.yaml --out-dir runs/smoke_data_index
python -m steelad.cli pretrain-cutpaste --config configs/default.yaml --profile configs/profiles/smoke.yaml
python -m steelad.cli train-apc --config configs/default.yaml --profile configs/profiles/smoke.yaml --init-backbone artifacts/checkpoints/smoke_backbone_cutpaste.pt
python -m steelad.cli build-bank --config configs/default.yaml --profile configs/profiles/smoke.yaml --checkpoint artifacts/checkpoints/smoke_apc_feature_adapter.pt
python -m steelad.cli calibrate --config configs/default.yaml --profile configs/profiles/smoke.yaml --checkpoint artifacts/checkpoints/smoke_apc_feature_adapter.pt --memory-bank artifacts/memory_bank/smoke_memory_bank.pt

New-Item -ItemType Directory -Force -Path runs/smoke_input | Out-Null
Copy-Item -Force D:/desktop/steelad/data/test_pasted_defects/Adhesive_Residue_00001.jpg runs/smoke_input/Adhesive_Residue_00001.jpg

python -m steelad.cli infer-folder --config configs/default.yaml --profile configs/profiles/smoke.yaml --checkpoint artifacts/checkpoints/smoke_apc_feature_adapter.pt --memory-bank artifacts/memory_bank/smoke_memory_bank.pt --input-dir runs/smoke_input --out-dir runs/smoke_infer
python -m steelad.cli classify-proposals --config configs/default.yaml --classifier-config configs/classifier.yaml --manifest runs/smoke_infer/proposals.jsonl --output runs/smoke_infer/classified_proposals.jsonl
python -m steelad.cli validate-manifest --manifest runs/smoke_infer/proposals.jsonl
python -m steelad.cli review-run --run-dir runs/smoke_infer --manifest runs/smoke_infer/classified_proposals.jsonl --top-k 5 --random-normals 5 --false-positive-k 5
python -m steelad.cli export-run-manifest --run-dir runs/smoke_infer --output runs/smoke_infer/run_manifest.json
pytest -q
