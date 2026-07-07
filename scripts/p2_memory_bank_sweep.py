from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

try:
    from p2_common import counts_by_image, score_summary
except ModuleNotFoundError:
    from scripts.p2_common import counts_by_image, score_summary
from steelad.config import load_config
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import (
    combine_with_supplement_proposals,
    dark_blob_supplement_proposals,
    proposals_from_anomaly_map,
)
from steelad.utils.jsonl import write_jsonl
from steelad.utils.metadata import file_sha256, utc_now_iso
from steelad.utils.profiling import (
    divide_stage_timing_ms,
    merge_stage_timings_ms,
    normalize_stage_timing_ms,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(values_s: list[float]) -> dict[str, float]:
    if not values_s:
        return {"mean_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "fps": 0.0}
    mean_s = statistics.fmean(values_s)
    return {
        "mean_ms": mean_s * 1000.0,
        "min_ms": min(values_s) * 1000.0,
        "max_ms": max(values_s) * 1000.0,
        "fps": 1.0 / mean_s if mean_s > 0 else 0.0,
    }


def _postprocess_count(cfg, gray: np.ndarray, amap: np.ndarray, roi_xyxy: list[int]) -> int:
    roi = ValidROI(*roi_xyxy)
    proposals = proposals_from_anomaly_map(amap, roi, cfg.postprocess)
    dark_blob = dark_blob_supplement_proposals(gray, roi, cfg.postprocess)
    if dark_blob:
        proposals = combine_with_supplement_proposals(proposals, dark_blob, cfg.postprocess)
    return len(proposals)


def _compress_memory(
    source_path: Path,
    target: int,
    output_dir: Path,
    method: str,
    seed: int,
) -> dict[str, Any]:
    memory, meta = load_memory_bank(source_path)
    source_n = int(memory.shape[0])
    target = min(int(target), source_n)
    if method == "identity" or target == source_n:
        indices = torch.arange(source_n)
        selected = memory
        actual_method = "identity"
    elif method == "even":
        np_idx = np.linspace(0, source_n - 1, target, dtype=np.int64)
        indices = torch.from_numpy(np_idx)
        selected = memory[indices]
        actual_method = "even"
    elif method == "seeded_random":
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        indices = torch.randperm(source_n, generator=generator)[:target].sort().values
        selected = memory[indices]
        actual_method = "seeded_random"
    else:
        raise ValueError(f"Unsupported compression method: {method}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"memory_bank_{target}.pt"
    payload = {key: value for key, value in meta.items() if key != "memory"}
    payload.update(
        {
            "memory": selected.contiguous(),
            "embedding_dim": int(selected.shape[1]),
            "source_memory_bank": str(source_path.resolve()),
            "source_memory_bank_sha256": file_sha256(source_path),
            "source_vectors": source_n,
            "target_vectors": int(selected.shape[0]),
            "compression_method": actual_method,
            "compression_seed": seed,
            "selected_indices": indices.tolist(),
            "p2_warning": "Backbone INT8 cannot reuse this bank. Rebuild memory and recalibrate thresholds.",
            "created_at": utc_now_iso(),
        }
    )
    torch.save(payload, output_path)
    return {
        "target": target,
        "path": str(output_path.resolve()),
        "sha256": file_sha256(output_path),
        "method": actual_method,
        "source_vectors": source_n,
        "target_vectors": int(selected.shape[0]),
    }


def _benchmark_candidate(cfg, checkpoint: Path, memory_path: Path, image_path: Path, warmup: int, repeats: int) -> dict[str, Any]:
    memory, _meta = load_memory_bank(memory_path)
    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    gray = load_gray(image_path)
    for _ in range(max(0, warmup)):
        engine.infer_image_map(image_path)
        _sync()
    map_times: list[float] = []
    post_times: list[float] = []
    proposal_count = 0
    last_amap = None
    last_roi = None
    for _ in range(repeats):
        _sync()
        started = time.perf_counter()
        last_amap, last_roi = engine.infer_image_map(image_path)
        _sync()
        map_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        proposal_count = _postprocess_count(cfg, gray, last_amap, last_roi)
        post_times.append(time.perf_counter() - started)
    stage_samples = []
    for _ in range(min(3, max(1, repeats))):
        _sync()
        _amap, _roi, timing = engine.infer_image_map(
            image_path,
            profile_timing=True,
            profile_sync=True,
            return_timing=True,
        )
        stage_samples.append(normalize_stage_timing_ms(timing))
    map_stats = _stats(map_times)
    post_stats = _stats(post_times)
    candidate_ms = map_stats["mean_ms"] + post_stats["mean_ms"]
    return {
        "image": str(image_path.resolve()),
        "warmup": warmup,
        "repeats": repeats,
        "proposal_count": proposal_count,
        "core_anomaly_map": map_stats,
        "proposal_postprocess": post_stats,
        "candidate_no_save_estimate": {
            "mean_ms": candidate_ms,
            "fps": 1000.0 / candidate_ms if candidate_ms > 0 else 0.0,
        },
        "stage_timing_ms": {
            key: statistics.fmean(sample.get(key, 0.0) for sample in stage_samples)
            for key in stage_samples[0]
        }
        if stage_samples
        else {},
    }


def _overlay_diff(baseline: Path, current: Path) -> dict[str, Any]:
    if not baseline.exists() or not current.exists():
        return {"available": False}
    a = cv2.imread(str(baseline), cv2.IMREAD_COLOR)
    b = cv2.imread(str(current), cv2.IMREAD_COLOR)
    if a is None or b is None or a.shape != b.shape:
        return {"available": False, "reason": "missing_or_shape_mismatch"}
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16))
    changed = np.any(diff > 0, axis=2)
    return {
        "available": True,
        "mean_abs": float(diff.mean()),
        "max_abs": int(diff.max()),
        "changed_pixel_ratio": float(changed.mean()),
    }


def _run_demo(
    cfg,
    checkpoint: Path,
    memory_path: Path,
    image_paths: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    memory, _meta = load_memory_bank(memory_path)
    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    per_image = []
    stage_total = normalize_stage_timing_ms(None)
    for image_path in image_paths:
        started = time.perf_counter()
        image_rows, timing = infer_one_image(
            cfg,
            engine,
            image_path,
            out_dir,
            profile_timing=True,
            profile_sync=False,
            return_timing=True,
        )
        _sync()
        elapsed = time.perf_counter() - started
        rows.extend(image_rows)
        stage_total = merge_stage_timings_ms(stage_total, timing)
        per_image.append(
            {
                "image_id": image_path.stem,
                "proposal_count": sum(1 for row in image_rows if not row.get("empty")),
                "infer_seconds": elapsed,
                "stage_timing_ms": timing,
            }
        )
    manifest_path = out_dir / "proposals.jsonl"
    write_jsonl(manifest_path, rows)
    summary = {
        "manifest": str(manifest_path.resolve()),
        "proposal_count": sum(item["proposal_count"] for item in per_image),
        "counts_by_image": counts_by_image(rows),
        "top_score_summary": score_summary(rows),
        "per_image": per_image,
        "candidate_stage_timing_ms_total": stage_total,
        "candidate_stage_timing_ms_mean": divide_stage_timing_ms(stage_total, len(image_paths)),
    }
    (out_dir / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P2 memory bank compression sweep.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--targets", default="5913,4096,2048,1024")
    parser.add_argument("--method", choices=["seeded_random", "even"], default="seeded_random")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark-image", default="data/raw_unlabeled/1002.jpg")
    parser.add_argument("--image-ids", default="1016,1040,1042,1090,1139,1188,1209")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output-root", default="runs/p2_memory_bank_sweep")
    parser.add_argument("--artifact-dir", default="artifacts/memory_bank/p2_sweep")
    args = parser.parse_args()

    cfg = load_config(Path(args.config), Path(args.profile))
    cfg.postprocess["outputs"] = {
        "save_crops": False,
        "save_masks": False,
        "save_heatmaps": False,
        "save_overlay": True,
    }
    source_memory = Path(args.memory_bank).resolve()
    checkpoint = Path(args.checkpoint).resolve()
    output_root = Path(args.output_root).resolve()
    artifact_dir = Path(args.artifact_dir).resolve()
    targets = [int(item.strip()) for item in args.targets.split(",") if item.strip()]
    image_paths = [(Path(args.input_dir) / f"{image_id.strip()}.jpg").resolve() for image_id in args.image_ids.split(",")]
    benchmark_image = Path(args.benchmark_image).resolve()

    compressed = [_compress_memory(source_memory, target, artifact_dir, args.method, args.seed) for target in targets]
    results = []
    baseline_demo_dir: Path | None = None
    for item in compressed:
        target = item["target_vectors"]
        memory_path = Path(item["path"])
        target_dir = output_root / str(target)
        benchmark = _benchmark_candidate(cfg, checkpoint, memory_path, benchmark_image, args.warmup, args.repeats)
        demo = _run_demo(cfg, checkpoint, memory_path, image_paths, target_dir)
        overlay_diff = {}
        if baseline_demo_dir is None:
            baseline_demo_dir = target_dir
        else:
            for image_path in image_paths:
                overlay_diff[image_path.stem] = _overlay_diff(
                    baseline_demo_dir / "overlays" / f"{image_path.stem}.png",
                    target_dir / "overlays" / f"{image_path.stem}.png",
                )
        result = {
            "memory": item,
            "benchmark": benchmark,
            "demo": demo,
            "overlay_diff_vs_baseline": overlay_diff,
        }
        (target_dir / "p2_memory_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        results.append(result)

    summary = {
        "source_memory_bank": str(source_memory),
        "source_memory_bank_sha256": file_sha256(source_memory),
        "method": args.method,
        "seed": args.seed,
        "targets": targets,
        "benchmark_image": str(benchmark_image),
        "image_ids": [path.stem for path in image_paths],
        "results": results,
        "notes": [
            "This sweep changes only the PatchCore memory bank loaded by the PyTorch path.",
            "Backbone INT8 is not enabled. If backbone INT8 is tested later, rebuild memory bank and recalibrate thresholds.",
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "sweep_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Memory bank sweep summary: {summary_path}")


if __name__ == "__main__":
    main()
