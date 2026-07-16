from __future__ import annotations

import argparse
from pathlib import Path

import torch

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank


def main() -> None:
    parser = argparse.ArgumentParser(description="Bounded NVTX workload for P6-A Nsight Systems capture.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--image-list", default="runs/validation_sets/raw_stratified_300.txt")
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--out-dir", default="runs/p6a_unified_candidate_profile/nsight/workload")
    args = parser.parse_args()

    paths = [
        Path(line.strip()).resolve()
        for line in Path(args.image_list).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ][: max(args.images, 1)]
    cfg = load_config(Path(args.config), Path(args.profile))
    for output_cfg in (cfg.runtime.setdefault("outputs", {}), cfg.postprocess.setdefault("outputs", {})):
        for key in ("save_crops", "save_masks", "save_heatmaps", "save_overlay"):
            output_cfg[key] = False
    memory, _ = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    out_dir = Path(args.out_dir).resolve()

    for _ in range(max(args.warmup, 0)):
        infer_one_image(cfg, engine, paths[0], out_dir, profile_timing=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    for path in paths:
        infer_one_image(cfg, engine, path, out_dir, profile_timing=True)


if __name__ == "__main__":
    main()
