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
    proposals_from_anomaly_map,
)
from steelad.utils.profiling import (
    STAGE_TIMING_KEYS,
    StageProfiler,
    empty_stage_timing_ms,
    merge_stage_timings_ms,
    normalize_stage_timing_ms,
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


def _stage_stats(samples: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for key in STAGE_TIMING_KEYS:
        values = [float(sample.get(key, 0.0)) for sample in samples]
        out[key] = {
            "mean_ms": statistics.fmean(values) if values else 0.0,
            "min_ms": min(values) if values else 0.0,
            "max_ms": max(values) if values else 0.0,
            "p50_ms": _percentile(values, 0.50),
            "p90_ms": _percentile(values, 0.90),
            "p95_ms": _percentile(values, 0.95),
            "p99_ms": _percentile(values, 0.99),
        }
    return out


def _stage_mean(samples: list[dict[str, float]]) -> dict[str, float]:
    if not samples:
        return empty_stage_timing_ms()
    out = empty_stage_timing_ms()
    for key in STAGE_TIMING_KEYS:
        out[key] = statistics.fmean(float(sample.get(key, 0.0)) for sample in samples)
    return out


def _time_call(fn) -> tuple[float, Any]:
    _sync()
    started = time.perf_counter()
    result = fn()
    _sync()
    return time.perf_counter() - started, result


def _proposal_postprocess(
    cfg,
    engine: PatchCoreInferEngine,
    gray,
    amap,
    roi_xyxy: list[int],
    profile_timing: bool = False,
) -> tuple[int, dict[str, float]]:
    roi = ValidROI(*roi_xyxy)
    profiler = StageProfiler(profile_timing)
    risk_context = engine.postprocess_risk_context(gray, roi, amap, profiler=profiler)
    proposals = proposals_from_anomaly_map(
        amap,
        roi,
        cfg.postprocess,
        profiler=profiler,
        x_intervals=risk_context.get("cc_intervals"),
    )
    with profiler.measure("dark_blob"):
        dark_blob_proposals = engine.dark_blob_supplement_proposals(
            gray,
            roi,
            cfg.postprocess,
            x_intervals=risk_context.get("dark_blob_intervals"),
            precomputed_dark_residual=risk_context.get("dark_residual_crop"),
        )
    if dark_blob_proposals:
        proposals = combine_with_supplement_proposals(
            proposals,
            dark_blob_proposals,
            cfg.postprocess,
            profiler=profiler,
        )
    engine.last_tile_stats["postprocess_risk_intervals"] = engine.last_postprocess_risk_intervals
    return len(proposals), profiler.snapshot_ms()


def _apply_tiling_cli_overrides(cfg, args: argparse.Namespace) -> None:
    if args.tile_strategy is not None:
        cfg.tiling["strategy"] = args.tile_strategy
    stride_overrides = {
        "512x512": args.tile_512_stride,
        "768x512": args.tile_768_stride,
    }
    for scale in cfg.tiling.get("scales", []):
        name = str(scale.get("name", "")).lower()
        tile_w = int(scale.get("tile_wh", [0])[0])
        key = "512x512" if tile_w == 512 or name in {"512", "512x512"} else None
        if tile_w == 768 or name in {"768", "768x512", "512x768"}:
            key = "768x512"
        if key and stride_overrides[key] is not None:
            scale["stride_xy"] = [int(stride_overrides[key]), int(scale["stride_xy"][1])]


def _apply_patchcore_cli_overrides(cfg, args: argparse.Namespace) -> None:
    knn_cfg = cfg.patchcore.setdefault("knn", {})
    if args.knn_backend is not None:
        knn_cfg["backend"] = args.knn_backend
    if args.knn_query_block is not None:
        knn_cfg["query_block"] = int(args.knn_query_block)
    if args.knn_memory_block is not None:
        knn_cfg["memory_block"] = int(args.knn_memory_block)
    anomaly_cfg = cfg.patchcore.setdefault("anomaly_map", {})
    if args.map_rebuild_backend is not None:
        anomaly_cfg["rebuild_backend"] = args.map_rebuild_backend


def _apply_postprocess_cli_overrides(cfg, args: argparse.Namespace) -> None:
    if args.aux_map_backend is not None:
        cfg.runtime["aux_map_backend"] = args.aux_map_backend
    if args.no_aux_map_fallback:
        cfg.runtime["aux_map_fallback_on_error"] = False
    dark_blob_cfg = cfg.postprocess.setdefault("dark_blob", {})
    if args.dark_blob_backend is not None:
        dark_blob_cfg["backend"] = args.dark_blob_backend
    if args.no_dark_blob_backend_fallback:
        dark_blob_cfg["backend_fallback_on_error"] = False
    trigger_cfg = dark_blob_cfg.setdefault("trigger", {})
    if args.enable_dark_blob_trigger:
        trigger_cfg["enabled"] = True
    if args.dark_blob_trigger_downsample_max_side is not None:
        trigger_cfg["downsample_max_side"] = int(args.dark_blob_trigger_downsample_max_side)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark warm single-image SteelAD FPS.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--image", default="data/raw_unlabeled/1002.jpg")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--profile-stages", action="store_true")
    parser.add_argument("--stage-profile-repeats", type=int, default=3)
    parser.add_argument("--feature-backend", choices=["pytorch", "tensorrt", "compare"], default=None)
    parser.add_argument("--trt-512-engine", default=None)
    parser.add_argument("--trt-768-engine", default=None)
    parser.add_argument("--no-trt-fallback", action="store_true")
    parser.add_argument(
        "--tile-strategy",
        choices=["full_dual_scale", "only_512", "only_768", "refine_512_768", "gray_prefilter_dual"],
        default=None,
    )
    parser.add_argument("--tile-512-stride", type=int, default=None)
    parser.add_argument("--tile-768-stride", type=int, default=None)
    parser.add_argument(
        "--knn-backend",
        choices=["cdist", "normalized_gemm", "fp16_gemm_stream_top1"],
        default=None,
    )
    parser.add_argument("--knn-query-block", type=int, default=None)
    parser.add_argument("--knn-memory-block", type=int, default=None)
    parser.add_argument("--map-rebuild-backend", choices=["cpu_scipy", "gpu_fused"], default=None)
    parser.add_argument("--aux-map-backend", choices=["cv2", "torch"], default=None)
    parser.add_argument("--no-aux-map-fallback", action="store_true")
    parser.add_argument("--dark-blob-backend", choices=["cv2", "torch"], default=None)
    parser.add_argument("--no-dark-blob-backend-fallback", action="store_true")
    parser.add_argument("--enable-dark-blob-trigger", action="store_true")
    parser.add_argument("--dark-blob-trigger-downsample-max-side", type=int, default=None)
    parser.add_argument("--output", default="runs/demo_1002_fps/benchmark_fps.json")
    parser.add_argument("--stage-profile-output", default=None)
    parser.add_argument("--quiet", action="store_true", help="Only print the concise FPS summary.")
    args = parser.parse_args()

    load_started = time.perf_counter()
    cfg = load_config(Path(args.config), Path(args.profile))
    if args.feature_backend is not None:
        cfg.runtime["feature_backend"] = args.feature_backend
    if args.trt_512_engine:
        cfg.runtime["trt_512_engine"] = args.trt_512_engine
    if args.trt_768_engine:
        cfg.runtime["trt_768_engine"] = args.trt_768_engine
    if args.no_trt_fallback:
        cfg.runtime["trt_fallback_on_error"] = False
    _apply_tiling_cli_overrides(cfg, args)
    _apply_patchcore_cli_overrides(cfg, args)
    _apply_postprocess_cli_overrides(cfg, args)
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
        elapsed, result = _time_call(lambda: _proposal_postprocess(cfg, engine, gray, last_amap, last_roi_xyxy))
        proposal_count, _timing = result
        post_times.append(elapsed)

    profile_repeats = 0
    map_stage_samples: list[dict[str, float]] = []
    post_stage_samples: list[dict[str, float]] = []
    if args.profile_stages:
        profile_repeats = max(1, int(args.stage_profile_repeats))
        profile_repeats = min(profile_repeats, max(args.repeats, 1))
        for _ in range(profile_repeats):
            _elapsed, result = _time_call(
                lambda: engine.infer_image_map(image_path, profile_timing=True, profile_sync=True, return_timing=True)
            )
            last_amap, last_roi_xyxy, map_timing = result
            map_stage_samples.append(normalize_stage_timing_ms(map_timing))
            profile_amap = last_amap
            profile_roi_xyxy = last_roi_xyxy
            _elapsed, result = _time_call(
                lambda amap=profile_amap, roi=profile_roi_xyxy: _proposal_postprocess(
                    cfg,
                    engine,
                    gray,
                    amap,
                    roi,
                    profile_timing=True,
                )
            )
            proposal_count, post_timing = result
            post_stage_samples.append(normalize_stage_timing_ms(post_timing))

    stage_samples = [
        merge_stage_timings_ms(map_timing, post_timing)
        for map_timing, post_timing in zip(map_stage_samples, post_stage_samples, strict=True)
    ]

    map_stats = _stats(map_times)
    post_stats = _stats(post_times)
    candidate_mean_s = (map_stats["mean_ms"] + post_stats["mean_ms"]) / 1000.0
    candidate_fps = 1.0 / candidate_mean_s if candidate_mean_s > 0 else 0.0
    backend_observability = engine.backend_observability(speed_sensitive=True)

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
        "memory_metadata_keys": sorted(k for k in memory_meta if k != "memory"),
        "feature_backend": cfg.runtime.get("feature_backend", "pytorch"),
        "tile_strategy": cfg.tiling.get("strategy", "full_dual_scale"),
        "tile_scales": cfg.tiling.get("scales", []),
        "knn_backend": cfg.patchcore.get("knn", {}).get("backend", "cdist"),
        "knn_query_block": cfg.patchcore.get("knn", {}).get("query_block"),
        "knn_memory_block": cfg.patchcore.get("knn", {}).get("memory_block"),
        "map_rebuild_backend": cfg.patchcore.get("anomaly_map", {}).get("rebuild_backend", "cpu_scipy"),
        "aux_map_backend": cfg.runtime.get("aux_map_backend", "cv2"),
        "aux_map_fallback_on_error": bool(cfg.runtime.get("aux_map_fallback_on_error", True)),
        "dark_blob_backend": cfg.postprocess.get("dark_blob", {}).get("backend", "cv2"),
        "dark_blob_backend_fallback_on_error": bool(
            cfg.postprocess.get("dark_blob", {}).get("backend_fallback_on_error", True)
        ),
        "dark_blob_trigger_enabled": bool(
            cfg.postprocess.get("dark_blob", {}).get("trigger", {}).get("enabled", False)
        ),
        "last_tile_stats": engine.last_tile_stats,
        "trt_fallback_on_error": bool(cfg.runtime.get("trt_fallback_on_error", True)),
        **backend_observability,
        "proposal_count": int(proposal_count),
        "core_anomaly_map": map_stats,
        "proposal_postprocess": post_stats,
        "candidate_no_save_estimate": {
            "mean_ms": candidate_mean_s * 1000.0,
            "fps": candidate_fps,
        },
        "stage_profile_repeats": profile_repeats,
        "stage_profile_enabled": bool(args.profile_stages),
        "stage_timing_ms": _stage_mean(stage_samples),
        "stage_timing_stats": _stage_stats(stage_samples),
        "notes": {
            "core_anomaly_map": "Model is already loaded. Includes image read, ROI detection, tiling, backbone, KNN, and anomaly map fusion.",
            "proposal_postprocess": "Runs proposal extraction on the last anomaly map. Excludes file writing, crop saving, mask saving, classifier, and box drawing.",
            "candidate_no_save_estimate": "core_anomaly_map mean + proposal_postprocess mean.",
        },
    }

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.profile_stages:
        stage_profile_path = (
            Path(args.stage_profile_output).resolve()
            if args.stage_profile_output
            else output_path.parent / "stage_profile.json"
        )
        stage_profile = {
            "image": str(image_path),
            "image_shape_hw": list(gray.shape),
            "device": output["device"],
            "warmup": args.warmup,
            "benchmark_repeats": args.repeats,
            "stage_profile_repeats": profile_repeats,
            "stage_profile_uses_cuda_sync": torch.cuda.is_available(),
            "proposal_count": int(proposal_count),
            "candidate_no_save_estimate": output["candidate_no_save_estimate"],
            **backend_observability,
            "stage_timing_ms": output["stage_timing_ms"],
            "stage_timing_stats": output["stage_timing_stats"],
            "samples_ms": stage_samples,
            "notes": {
                "separate_from_fps": "Stage profiling runs after FPS timing and uses CUDA synchronization for precise stage attribution.",
                "candidate_path": "Excludes crop saving, classifier, draw outputs, and file-writing stages.",
            },
        }
        stage_profile_path.parent.mkdir(parents=True, exist_ok=True)
        stage_profile_path.write_text(json.dumps(stage_profile, ensure_ascii=False, indent=2), encoding="utf-8")
        output["stage_profile_path"] = str(stage_profile_path)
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
    if output["profile_invalid_for_speed"]:
        print("fast profile fallback detected: profile_invalid_for_speed=true")
    print(f"结果 JSON: {output_path}")
    if args.profile_stages:
        print(f"Stage profile JSON: {output.get('stage_profile_path')}")


if __name__ == "__main__":
    main()
