from __future__ import annotations

import argparse
import json
from pathlib import Path

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine
from steelad.infer.pipeline import CandidatePipeline, PipelineConfig
from steelad.patchcore.memory_bank import load_memory_bank


def _images_from_list(path: Path, limit: int) -> list[Path]:
    images = [
        Path(line.strip()).resolve()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    return images[:limit] if limit > 0 else images


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the bounded P6-D candidate stream.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/p6d_5070_candidate_stream.yaml")
    parser.add_argument("--image-list", default="runs/validation_sets/raw_stratified_500.txt")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--out-dir", default="runs/p6d_candidate_stream_demo")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--queue-depth", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--reader-workers", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()

    cfg = load_config(args.config, args.profile)
    memory, _ = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    images = _images_from_list(Path(args.image_list), int(args.limit))
    options = PipelineConfig(
        queue_depth=args.queue_depth,
        reader_workers=args.reader_workers,
        cpu_finalize_workers=1,
    )
    result = CandidatePipeline(cfg, engine, args.out_dir, options).run(images)
    print(
        json.dumps(
            {
                "manifest": str(result.manifest_path),
                "images": result.completed,
                "elapsed_seconds": result.elapsed_seconds,
                "fps": result.completed / result.elapsed_seconds,
                "order_exact": result.output_order_exact,
                "missing": result.missing_indices,
                "duplicates": result.duplicate_indices,
                "fallback_count": engine.backend_observability(speed_sensitive=True)[
                    "fallback_count"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
