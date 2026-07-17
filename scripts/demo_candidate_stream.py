from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from steelad.config import load_config, load_yaml_dict
from steelad.data.image_io import load_gray
from steelad.infer.classify_adapter import classify_proposals_with_external_classifier
from steelad.infer.engine import PatchCoreInferEngine, materialize_crop_images
from steelad.infer.pipeline import CandidatePipeline, PipelineConfig
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.utils.jsonl import read_jsonl
from steelad.utils.metadata import file_sha256, write_run_metadata

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _natural_image_key(path: Path) -> tuple[int, int | str, str]:
    try:
        return (0, int(path.stem), path.name.lower())
    except ValueError:
        return (1, path.stem.lower(), path.name.lower())


def _images_from_list(path: Path) -> list[Path]:
    images = [
        Path(line.strip()).resolve()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    missing = [str(image) for image in images if not image.is_file()]
    if missing:
        raise FileNotFoundError(f"Images from list not found: {missing[:5]}")
    return images


def _resolve_images(
    input_dir: Path,
    image_ids: list[str],
    image_paths: list[str],
    image_list: str | None,
) -> list[Path]:
    if image_list:
        if image_ids or image_paths:
            raise ValueError("--image-list cannot be combined with --image-id or --image")
        images = _images_from_list(Path(image_list).resolve())
    else:
        images = []
        for image_id in image_ids:
            matches = [
                path
                for path in input_dir.glob(f"{image_id}.*")
                if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
            ]
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"Image id must resolve to exactly one supported image: {image_id} -> {matches}"
                )
            images.append(matches[0].resolve())
        for raw_path in image_paths:
            path = Path(raw_path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            images.append(path)
        if not images:
            images = sorted(
                (
                    path.resolve()
                    for path in input_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
                ),
                key=_natural_image_key,
            )

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in images:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    if not unique:
        raise ValueError("No supported input images found")
    return unique


def _stats(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "p50_ms": float(np.quantile(array, 0.50)) if values else 0.0,
        "p90_ms": float(np.quantile(array, 0.90)) if values else 0.0,
        "p99_ms": float(np.quantile(array, 0.99)) if values else 0.0,
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
    }


def _pipeline_timing_summary(result) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    per_image: list[dict[str, Any]] = []
    for item in result.per_image:
        timing = {key: float(value) for key, value in item.timing.items() if not key.endswith("_ns")}
        timing["service_latency_ms"] = sum(
            timing.get(key, 0.0)
            for key in ("reader_ms", "gpu_stage_ms", "cpu_finalize_ms", "writer_ms")
        )
        per_image.append(
            {
                "index": item.index,
                "image_id": item.image_path.stem,
                "image_path": str(item.image_path),
                "proposal_count": item.proposal_count,
                **timing,
            }
        )

    summary = {
        "candidate_only": True,
        "classification_excluded": True,
        "review_and_image_writes_excluded": True,
        "image_count": result.completed,
        "elapsed_seconds": result.elapsed_seconds,
        "steady_state_fps": result.completed / result.elapsed_seconds,
        "service_latency": _stats([row["service_latency_ms"] for row in per_image]),
        "end_to_end_latency": _stats([row["pipeline_latency_ms"] for row in per_image]),
        "reader": _stats([row["reader_ms"] for row in per_image]),
        "gpu_stage": _stats([row["gpu_stage_ms"] for row in per_image]),
        "cpu_finalize": _stats([row["cpu_finalize_ms"] for row in per_image]),
        "writer": _stats([row["writer_ms"] for row in per_image]),
        "output_order_exact": result.output_order_exact,
        "missing_indices": result.missing_indices,
        "duplicate_indices": result.duplicate_indices,
        "thread_names_after_join": result.thread_names_after_join,
        "max_queue_sizes": result.max_queue_sizes,
    }
    return summary, per_image


def _materialize_classifier_crops(manifest_path: Path) -> dict[str, np.ndarray]:
    rows_by_image: dict[Path, list[dict[str, Any]]] = {}
    for row in read_jsonl(manifest_path):
        if row.get("empty"):
            continue
        image_path = Path(str(row["image_path"])).resolve()
        rows_by_image.setdefault(image_path, []).append(row)

    crop_images: dict[str, np.ndarray] = {}
    for image_path, rows in rows_by_image.items():
        materialize_crop_images(load_gray(image_path), rows, crop_images=crop_images)
    return crop_images


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the deployable P6-D candidate pipeline.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/p6d_5070_candidate_stream.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--image-id", action="append", default=[])
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--image-list")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--classify", action="store_true")
    parser.add_argument("--no-trt-fallback", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir() and not args.image_list and not args.image:
        raise FileNotFoundError(input_dir)
    images = _resolve_images(input_dir, args.image_id, args.image, args.image_list)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[P6-D] 初始化，images={len(images)}")
    init_started = time.perf_counter()
    cfg = load_config(args.config, args.profile)
    if args.no_trt_fallback:
        cfg.runtime["trt_fallback_on_error"] = False
    memory, memory_meta = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    init_seconds = time.perf_counter() - init_started

    warmup_ms: list[float] = []
    for _ in range(max(0, args.warmup)):
        warm_started = time.perf_counter()
        engine.infer_image_map(images[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        warmup_ms.append((time.perf_counter() - warm_started) * 1000.0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print("[P6-D] 候选流水线运行中...")
    options = PipelineConfig.from_config(cfg)
    result = CandidatePipeline(cfg, engine, out_dir, options).run(images)
    timing_summary, per_image = _pipeline_timing_summary(result)
    observability = engine.backend_observability(speed_sensitive=True)
    fallback_summary = {
        "fallback_count": int(observability["fallback_count"]),
        "fallback_reasons": observability["fallback_reasons"],
        "fallback_events": observability["fallback_events"],
        "degraded_fast_path": bool(observability["degraded_fast_path"]),
        "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
        "speed_report_eligible": not bool(observability["degraded_fast_path"])
        and not bool(observability["profile_invalid_for_speed"]),
    }
    timing_path = out_dir / "pipeline_timing_summary.json"
    fallback_path = out_dir / "fallback_summary.json"
    _write_json(timing_path, timing_summary)
    _write_json(fallback_path, fallback_summary)

    classifier_stats: dict[str, Any] | None = None
    classified_path: Path | None = None
    if args.classify:
        print("[P6-D] 按 bbox 读取原图并执行 PyTorch 分类...")
        crop_images = _materialize_classifier_crops(result.manifest_path)
        classifier_cfg = dict(cfg.classifier_bridge)
        classifier_cfg.update(load_yaml_dict(args.classifier_config))
        classifier_cfg["input_mode"] = "in_memory"
        classifier_cfg.pop("inference_engine", None)
        classifier_cfg.pop("engine_options", None)
        classified_path = out_dir / "classified_proposals.jsonl"
        classifier_stats = classify_proposals_with_external_classifier(
            result.manifest_path,
            classified_path,
            classifier_cfg,
            crop_images=crop_images,
        )
        classifier_stats["candidate_timing_excluded"] = True
        classifier_stats["pyd_tensorrt_enabled"] = False
        classifier_stats["crop_jpg_written"] = False

    proposal_count = sum(item.proposal_count for item in result.per_image)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else 0.0
    )
    outputs = {
        "proposals": str(result.manifest_path),
        "batch_summary": str(out_dir / "batch_summary.json"),
        "run_metadata": str(out_dir / "run_metadata.json"),
        "pipeline_timing_summary": str(timing_path),
        "fallback_summary": str(fallback_path),
        "classified_proposals": str(classified_path) if classified_path else None,
    }
    summary = {
        "stage": "p6d_candidate_pipeline_deployment",
        "profile": str(Path(args.profile)),
        "image_ids": [path.stem for path in images],
        "image_count": len(images),
        "proposal_count": proposal_count,
        "run_dir": str(out_dir),
        "model_load_seconds": init_seconds,
        "warmup_ms": warmup_ms,
        "warmup_excluded": True,
        "candidate_elapsed_seconds": result.elapsed_seconds,
        "candidate_steady_state_fps": timing_summary["steady_state_fps"],
        "classification_enabled": bool(args.classify),
        "classification_excluded_from_candidate_timing": True,
        "classifier_stats": classifier_stats,
        "pipeline_timing": timing_summary,
        "fallback": fallback_summary,
        "backend_observability": observability,
        "peak_vram_mb": peak_vram_mb,
        "per_image": per_image,
        "outputs": outputs,
        "total_script_seconds": time.perf_counter() - started,
    }
    _write_json(out_dir / "batch_summary.json", summary)
    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "p6d_candidate_pipeline_deployment",
            "profile": str(Path(args.profile).resolve()),
            "images": [str(path) for path in images],
            "out_dir": str(out_dir),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_hash": file_sha256(args.checkpoint),
            "memory_bank": str(Path(args.memory_bank).resolve()),
            "memory_bank_hash": file_sha256(args.memory_bank),
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata_keys": sorted(key for key in memory_meta if key != "memory"),
            "image_count": len(images),
            "proposal_count": proposal_count,
            "classification_enabled": bool(args.classify),
            "classification_excluded_from_candidate_timing": True,
            "pyd_tensorrt_classification_enabled": False,
            "crop_jpg_written": False,
            **observability,
            "outputs": outputs,
        },
    )

    print(
        f"[P6-D] 完成 images={len(images)}, proposals={proposal_count}, "
        f"candidate_fps={timing_summary['steady_state_fps']:.3f}"
    )
    print(
        f"[P6-D] fallback_count={fallback_summary['fallback_count']}, "
        f"degraded_fast_path={str(fallback_summary['degraded_fast_path']).lower()}, "
        f"profile_invalid_for_speed={str(fallback_summary['profile_invalid_for_speed']).lower()}"
    )
    print(f"[P6-D] 输出目录: {out_dir}")


if __name__ == "__main__":
    main()
