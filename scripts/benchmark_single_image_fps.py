from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from steelad.config import load_config
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI
from steelad.infer.engine import PatchCoreInferEngine
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import (
    combine_with_supplement_proposals,
    dark_blob_supplement_proposals,
    proposals_from_anomaly_map,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _stats(seconds: list[float]) -> dict[str, float]:
    mean_s = statistics.fmean(seconds) if seconds else 0.0
    return {
        "mean_ms": mean_s * 1000.0,
        "min_ms": min(seconds) * 1000.0 if seconds else 0.0,
        "max_ms": max(seconds) * 1000.0 if seconds else 0.0,
        "p50_ms": _percentile(seconds, 0.50) * 1000.0,
        "p95_ms": _percentile(seconds, 0.95) * 1000.0,
        "fps": (1.0 / mean_s) if mean_s > 0 else 0.0,
    }


def _time_call(fn) -> tuple[float, Any]:
    _sync()
    started = time.perf_counter()
    result = fn()
    _sync()
    return time.perf_counter() - started, result


def _proposal_postprocess(cfg, gray, amap, roi_xyxy: list[int]) -> int:
    roi = ValidROI(*roi_xyxy)
    proposals = proposals_from_anomaly_map(amap, roi, cfg.postprocess)
    dark_blob_proposals = dark_blob_supplement_proposals(gray, roi, cfg.postprocess)
    if dark_blob_proposals:
        proposals = combine_with_supplement_proposals(proposals, dark_blob_proposals, cfg.postprocess)
    return len(proposals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark warm single-image SteelAD FPS.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--image", default="data/raw_unlabeled/1002.jpg")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", default="runs/demo_1002_fps/benchmark_fps.json")
    parser.add_argument("--quiet", action="store_true", help="Only print the concise FPS summary.")
    args = parser.parse_args()

    load_started = time.perf_counter()
    cfg = load_config(Path(args.config), Path(args.profile))
    memory, memory_meta = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    _sync()
    load_seconds = time.perf_counter() - load_started

    image_path = Path(args.image).resolve()
    gray = load_gray(image_path)

    last_amap = None
    last_roi_xyxy: list[int] | None = None
    for _ in range(max(args.warmup, 0)):
        last_amap, last_roi_xyxy = engine.infer_image_map(image_path)
        _sync()

    map_times: list[float] = []
    for _ in range(args.repeats):
        elapsed, result = _time_call(lambda: engine.infer_image_map(image_path))
        last_amap, last_roi_xyxy = result
        map_times.append(elapsed)

    if last_amap is None or last_roi_xyxy is None:
        last_amap, last_roi_xyxy = engine.infer_image_map(image_path)

    post_times: list[float] = []
    proposal_count = 0
    for _ in range(args.repeats):
        elapsed, proposal_count = _time_call(lambda: _proposal_postprocess(cfg, gray, last_amap, last_roi_xyxy))
        post_times.append(elapsed)

    map_stats = _stats(map_times)
    post_stats = _stats(post_times)
    candidate_mean_s = (map_stats["mean_ms"] + post_stats["mean_ms"]) / 1000.0
    candidate_fps = 1.0 / candidate_mean_s if candidate_mean_s > 0 else 0.0

    output = {
        "image": str(image_path),
        "image_shape_hw": list(gray.shape),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "warmup": args.warmup,
        "repeats": args.repeats,
        "load_seconds": load_seconds,
        "memory_vectors": int(memory.shape[0]),
        "memory_embedding_dim": int(memory.shape[1]),
        "memory_metadata_keys": sorted(k for k in memory_meta.keys() if k != "memory"),
        "proposal_count": int(proposal_count),
        "core_anomaly_map": map_stats,
        "proposal_postprocess": post_stats,
        "candidate_no_save_estimate": {
            "mean_ms": candidate_mean_s * 1000.0,
            "fps": candidate_fps,
        },
        "notes": {
            "core_anomaly_map": "Model is already loaded. Includes image read, ROI detection, tiling, backbone, KNN, and anomaly map fusion.",
            "proposal_postprocess": "Runs proposal extraction on the last anomaly map. Excludes file writing, crop saving, mask saving, classifier, and box drawing.",
            "candidate_no_save_estimate": "core_anomaly_map mean + proposal_postprocess mean.",
        },
    }

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.quiet:
        print(json.dumps(output, ensure_ascii=False, indent=2))
        print("")
    print("==== FPS 推理性能 ====")
    print(f"图片: {image_path.name} ({gray.shape[1]}x{gray.shape[0]})")
    print(f"设备: {output['device']}")
    print(f"预热/重复: {args.warmup}/{args.repeats}")
    print(f"模型加载时间: {load_seconds:.3f}s （不计入 FPS）")
    print(f"核心 anomaly map 推理: {map_stats['mean_ms']:.3f} ms/张, {map_stats['fps']:.3f} FPS")
    print(f"候选后处理: {post_stats['mean_ms']:.3f} ms/张")
    print(f"候选检测合计（不写文件/不分类/不画图）: {candidate_mean_s * 1000.0:.3f} ms/张, {candidate_fps:.3f} FPS")
    print(f"候选数量: {proposal_count}")
    print(f"结果 JSON: {output_path}")


if __name__ == "__main__":
    main()
