from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.utils.jsonl import read_jsonl
from steelad.utils.profiling import STAGE_TIMING_KEYS


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stats_ms(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "p50_ms": _percentile(values, 0.50),
        "p90_ms": _percentile(values, 0.90),
        "p99_ms": _percentile(values, 0.99),
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
    }


def _stage_stats(samples: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        key: _stats_ms([float(sample.get(key, 0.0)) for sample in samples])
        for key in STAGE_TIMING_KEYS
    }


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right) or len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right, strict=True))
    left_variance = sum((value - left_mean) ** 2 for value in left)
    right_variance = sum((value - right_mean) ** 2 for value in right)
    denominator = (left_variance * right_variance) ** 0.5
    return numerator / denominator if denominator else None


def _latency_correlations(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    latency = [float(row["candidate_online_ms"]) for row in rows]
    return {
        f"candidate_online_vs_{field}": _pearson(
            latency,
            [float(row[field]) for row in rows],
        )
        for field in ("width", "roi_width", "tile_count", "proposal_count")
    }


def _resolve_image_list(path: Path, input_dir: Path) -> list[Path]:
    image_paths: list[Path] = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        candidate = Path(line)
        if not candidate.is_absolute():
            candidate = input_dir / candidate
        candidate = candidate.resolve()
        if not candidate.exists():
            raise FileNotFoundError(candidate)
        image_paths.append(candidate)
    if not image_paths:
        raise ValueError(f"No images resolved from {path}")
    return image_paths


def _disable_outputs(cfg: Any) -> None:
    for output_cfg in (cfg.runtime.setdefault("outputs", {}), cfg.postprocess.setdefault("outputs", {})):
        for key in ("save_crops", "save_masks", "save_heatmaps", "save_overlay"):
            output_cfg[key] = False


def _proposal_count(rows: list[dict[str, Any]]) -> int:
    return sum(1 for row in rows if not row.get("empty"))


def _hot_benchmark(
    cfg: Any,
    engine: PatchCoreInferEngine,
    image_path: Path,
    out_dir: Path,
    warmup: int,
    repeats: int,
    profile_repeats: int,
) -> dict[str, Any]:
    for _ in range(max(warmup, 0)):
        infer_one_image(cfg, engine, image_path, out_dir, profile_timing=False)
        _sync()

    fast_samples: list[float] = []
    proposal_count = 0
    for _ in range(max(repeats, 1)):
        _sync()
        started_ns = time.perf_counter_ns()
        rows = infer_one_image(cfg, engine, image_path, out_dir, profile_timing=False)
        _sync()
        fast_samples.append((time.perf_counter_ns() - started_ns) / 1_000_000.0)
        proposal_count = _proposal_count(rows)

    profile_samples: list[dict[str, float]] = []
    for _ in range(max(profile_repeats, 1)):
        json_buffers: list[str] = []
        crops: dict[str, Any] = {}
        rows, timing = infer_one_image(
            cfg,
            engine,
            image_path,
            out_dir,
            profile_timing=True,
            return_timing=True,
            crop_images=crops,
            serialized_jsonl_out=json_buffers,
        )
        proposal_count = _proposal_count(rows)
        profile_samples.append(timing)

    return {
        "mode": "same_image_hot_cache",
        "image": str(image_path),
        "warmup": warmup,
        "repeats": repeats,
        "proposal_count": proposal_count,
        "profiling_false": _stats_ms(fast_samples),
        "profiling_true_stage_stats": _stage_stats(profile_samples),
        "profiling_true_samples_ms": profile_samples,
    }


def _profile_real_images(
    set_name: str,
    image_paths: list[Path],
    cfg: Any,
    engine: PatchCoreInferEngine,
    out_dir: Path,
    csv_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    set_dir = out_dir / set_name
    set_dir.mkdir(parents=True, exist_ok=True)
    proposal_path = set_dir / "profile_proposals.jsonl"
    all_rows: list[dict[str, Any]] = []
    timing_samples: list[dict[str, float]] = []
    csv_start = len(csv_rows)
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with proposal_path.open("w", encoding="utf-8", buffering=1024 * 1024) as manifest:
        for index, image_path in enumerate(image_paths, 1):
            buffers: list[str] = []
            crops: dict[str, Any] = {}
            rows, timing = infer_one_image(
                cfg,
                engine,
                image_path,
                set_dir,
                profile_timing=True,
                return_timing=True,
                crop_images=crops,
                serialized_jsonl_out=buffers,
            )
            commit_started_ns = time.perf_counter_ns()
            manifest.write(buffers[0])
            manifest.flush()
            commit_ms = (time.perf_counter_ns() - commit_started_ns) / 1_000_000.0
            timing["commit_json_ms"] = commit_ms
            timing["candidate_commit_ms"] = timing["candidate_online_ms"] + commit_ms
            timing_samples.append(timing)
            all_rows.extend(rows)

            tile_stats = engine.last_tile_stats
            roi = tile_stats.get("roi_xyxy", [0, 0, 0, 0])
            shape = tile_stats.get("image_shape_hw", [0, 0])
            csv_rows.append(
                {
                    "set": set_name,
                    "image_index": index,
                    "image_id": image_path.stem,
                    "image_path": str(image_path),
                    "height": int(shape[0]),
                    "width": int(shape[1]),
                    "roi_width": int(roi[2]) - int(roi[0]),
                    "tile_count": int(tile_stats.get("total_selected_tiles", 0)),
                    "proposal_count": _proposal_count(rows),
                    "crop_count": len(crops),
                    **timing,
                }
            )
            if index % 50 == 0 or index == len(image_paths):
                print(f"profile {set_name}: {index}/{len(image_paths)}", flush=True)

    wall_seconds = time.perf_counter() - started_wall
    cpu_seconds = time.process_time() - started_cpu
    cpu_capacity = max(os.cpu_count() or 1, 1) * wall_seconds
    resource = {
        "wall_seconds": wall_seconds,
        "process_cpu_seconds": cpu_seconds,
        "process_cpu_utilization_percent": 100.0 * cpu_seconds / cpu_capacity if cpu_capacity else 0.0,
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
            if torch.cuda.is_available()
            else 0.0
        ),
    }
    summary = {
        "mode": "multi_image_real_read_profiled",
        "image_count": len(image_paths),
        "proposal_count": sum(_proposal_count([row]) for row in all_rows),
        "manifest": str(proposal_path),
        "candidate_stream_fps": len(image_paths) / wall_seconds if wall_seconds else 0.0,
        "stage_stats": _stage_stats(timing_samples),
        "latency_correlations": _latency_correlations(csv_rows[csv_start:]),
        "resource": resource,
        "backend_observability": engine.backend_observability(speed_sensitive=True),
    }
    return summary, all_rows


def _profile_false_real_images(
    set_name: str,
    image_paths: list[Path],
    cfg: Any,
    engine: PatchCoreInferEngine,
    out_dir: Path,
) -> dict[str, Any]:
    samples: list[float] = []
    proposal_count = 0
    started_wall = time.perf_counter()
    for index, image_path in enumerate(image_paths, 1):
        _sync()
        started_ns = time.perf_counter_ns()
        rows = infer_one_image(cfg, engine, image_path, out_dir, profile_timing=False)
        _sync()
        samples.append((time.perf_counter_ns() - started_ns) / 1_000_000.0)
        proposal_count += _proposal_count(rows)
        if index % 100 == 0 or index == len(image_paths):
            print(f"profiling=false {set_name}: {index}/{len(image_paths)}", flush=True)
    wall_seconds = time.perf_counter() - started_wall
    return {
        "mode": "multi_image_real_read_profiling_false",
        "image_count": len(image_paths),
        "proposal_count": proposal_count,
        **_stats_ms(samples),
        "candidate_stream_fps": len(image_paths) / wall_seconds if wall_seconds else 0.0,
        "backend_observability": engine.backend_observability(speed_sensitive=True),
    }


def _iou(left: list[int], right: list[int]) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 1.0


def _proposal_diff(
    new_rows_by_set: dict[str, list[dict[str, Any]]],
    baseline_paths: dict[str, Path],
) -> dict[str, Any]:
    output: dict[str, Any] = {"baseline": "p4d-fast-profile-validation-pass", "sets": {}}
    for set_name, new_rows in new_rows_by_set.items():
        baseline_rows = [row for row in read_jsonl(baseline_paths[set_name]) if not row.get("empty")]
        candidate_rows = [row for row in new_rows if not row.get("empty")]
        baseline_by_id = {str(row["proposal_id"]): row for row in baseline_rows}
        candidate_by_id = {str(row["proposal_id"]): row for row in candidate_rows}
        common = sorted(baseline_by_id.keys() & candidate_by_id.keys())
        ious = [
            _iou(baseline_by_id[key]["bbox_xyxy"], candidate_by_id[key]["bbox_xyxy"])
            for key in common
        ]
        score_deltas = [
            abs(float(baseline_by_id[key]["score"]) - float(candidate_by_id[key]["score"]))
            for key in common
        ]
        output["sets"][set_name] = {
            "baseline_count": len(baseline_rows),
            "candidate_count": len(candidate_rows),
            "delta": len(candidate_rows) - len(baseline_rows),
            "missing_proposal_ids": sorted(baseline_by_id.keys() - candidate_by_id.keys()),
            "extra_proposal_ids": sorted(candidate_by_id.keys() - baseline_by_id.keys()),
            "bbox_min_iou": min(ious) if ious else 1.0,
            "bbox_exact": all(value == 1.0 for value in ious),
            "score_max_abs_delta": max(score_deltas) if score_deltas else 0.0,
            "score_exact": all(value == 0.0 for value in score_deltas),
        }
    output["all_exact"] = all(
        item["delta"] == 0
        and not item["missing_proposal_ids"]
        and not item["extra_proposal_ids"]
        and item["bbox_exact"]
        and item["score_exact"]
        for item in output["sets"].values()
    )
    return output


def _historical_gap_decomposition(
    hot_image: Path,
    historical_benchmark: Path,
    historical_raw300: Path,
    current_hot: dict[str, Any],
    current_raw300: dict[str, Any],
) -> dict[str, Any]:
    benchmark = json.loads(historical_benchmark.read_text(encoding="utf-8"))
    raw = json.loads(historical_raw300.read_text(encoding="utf-8"))
    per_image = raw["candidate"]["per_image"]
    integrated_samples = [float(item["infer_seconds"]) * 1000.0 for item in per_image]
    same_image = next(item for item in per_image if item["image_id"] == hot_image.stem)
    hot_ms = float(benchmark["candidate_no_save_estimate"]["mean_ms"])
    integrated_p50_ms = _percentile(integrated_samples, 0.50)
    same_image_integrated_ms = float(same_image["infer_seconds"]) * 1000.0
    crop_ms = float(same_image["stage_timing_ms"]["crop_ms"])
    excluded_stage_prefixes = ("crop_", "classifier_", "draw_")
    staged_candidate_ms = sum(
        float(value)
        for key, value in same_image["stage_timing_ms"].items()
        if not key.startswith(excluded_stage_prefixes)
    )
    staged_work_delta_ms = staged_candidate_ms - hot_ms
    host_boundary_ms = same_image_integrated_ms - crop_ms - staged_candidate_ms
    dataset_mix_ms = integrated_p50_ms - same_image_integrated_ms
    gap_ms = integrated_p50_ms - hot_ms
    explained_ms = crop_ms + staged_work_delta_ms + host_boundary_ms + dataset_mix_ms
    unexplained_ms = gap_ms - explained_ms
    return {
        "comparison": "historical P4-D 121ms same-image benchmark vs raw300 integrated p50",
        "historical_hot_benchmark_ms": hot_ms,
        "historical_integrated_raw300_p50_ms": integrated_p50_ms,
        "historical_gap_ms": gap_ms,
        "components_ms": {
            "crop_materialization_same_image_ms": crop_ms,
            "candidate_staged_work_vs_hot_benchmark_ms": staged_work_delta_ms,
            "integrated_uninstrumented_host_boundary_ms": host_boundary_ms,
            "raw300_image_mix_vs_same_image_ms": dataset_mix_ms,
        },
        "explained_ms": explained_ms,
        "explanation_rate": explained_ms / gap_ms if gap_ms else 1.0,
        "unexplained_ms": unexplained_ms,
        "json_note": "P4-D historical integrated infer_seconds did not include the batch JSONL write.",
        "current_unified_measurement": {
            "hot_profiling_false_p50_ms": current_hot["profiling_false"]["p50_ms"],
            "raw300_candidate_kernel_p50_ms": current_raw300["stage_stats"]["candidate_kernel_ms"]["p50_ms"],
            "raw300_candidate_online_p50_ms": current_raw300["stage_stats"]["candidate_online_ms"]["p50_ms"],
            "raw300_crop_materialization_p50_ms": current_raw300["stage_stats"]["materialize_crop_images_ms"]["p50_ms"],
            "raw300_serialize_json_p50_ms": current_raw300["stage_stats"]["serialize_json_ms"]["p50_ms"],
            "raw300_commit_json_p50_ms": current_raw300["stage_stats"]["commit_json_ms"]["p50_ms"],
        },
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _resource_sample(
    cfg: Any,
    engine: PatchCoreInferEngine,
    image_paths: list[Path],
    out_dir: Path,
) -> dict[str, Any]:
    stop = threading.Event()
    gpu_samples: list[dict[str, float]] = []

    def sample_gpu() -> None:
        while not stop.is_set():
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0 and result.stdout.strip():
                utilization, memory = result.stdout.splitlines()[0].split(",")
                gpu_samples.append(
                    {
                        "gpu_utilization_percent": float(utilization.strip()),
                        "gpu_memory_used_mb": float(memory.strip()),
                    }
                )
            stop.wait(0.25)

    sampler = threading.Thread(target=sample_gpu, daemon=True)
    sampler.start()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    try:
        for image_path in image_paths:
            infer_one_image(cfg, engine, image_path, out_dir, profile_timing=False)
            _sync()
    finally:
        stop.set()
        sampler.join(timeout=5.0)
    wall_seconds = time.perf_counter() - started_wall
    cpu_seconds = time.process_time() - started_cpu
    return {
        "separate_from_official_timing": True,
        "image_count": len(image_paths),
        "sample_count": len(gpu_samples),
        "gpu_utilization_mean_percent": (
            statistics.fmean(item["gpu_utilization_percent"] for item in gpu_samples)
            if gpu_samples
            else None
        ),
        "gpu_utilization_max_percent": (
            max(item["gpu_utilization_percent"] for item in gpu_samples) if gpu_samples else None
        ),
        "gpu_memory_used_peak_mb": (
            max(item["gpu_memory_used_mb"] for item in gpu_samples) if gpu_samples else None
        ),
        "process_cpu_utilization_percent": (
            100.0 * cpu_seconds / (max(os.cpu_count() or 1, 1) * wall_seconds)
            if wall_seconds
            else 0.0
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile unified P6-A candidate timing boundaries.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--key-list", default="runs/validation_sets/key_set.txt")
    parser.add_argument("--raw300-list", default="runs/validation_sets/raw_stratified_300.txt")
    parser.add_argument("--raw500-list", default="runs/validation_sets/raw_stratified_500.txt")
    parser.add_argument("--hot-image", default="data/raw_unlabeled/1002.jpg")
    parser.add_argument("--out-dir", default="runs/p6a_unified_candidate_profile")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--hot-repeats", type=int, default=30)
    parser.add_argument("--hot-profile-repeats", type=int, default=5)
    parser.add_argument("--resource-images", type=int, default=30)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dir = Path(args.input_dir).resolve()
    image_sets = {
        "key_set": _resolve_image_list(Path(args.key_list), input_dir),
        "raw300": _resolve_image_list(Path(args.raw300_list), input_dir),
        "raw500": _resolve_image_list(Path(args.raw500_list), input_dir),
    }

    cfg = load_config(Path(args.config), Path(args.profile))
    _disable_outputs(cfg)
    memory, memory_meta = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    hot_image = Path(args.hot_image).resolve()
    hot = _hot_benchmark(
        cfg,
        engine,
        hot_image,
        out_dir / "hot",
        args.warmup,
        args.hot_repeats,
        args.hot_profile_repeats,
    )

    per_image: list[dict[str, Any]] = []
    profiled_sets: dict[str, Any] = {}
    proposal_rows: dict[str, list[dict[str, Any]]] = {}
    for set_name, image_paths in image_sets.items():
        profiled_sets[set_name], proposal_rows[set_name] = _profile_real_images(
            set_name,
            image_paths,
            cfg,
            engine,
            out_dir,
            per_image,
        )

    profiling_false: dict[str, Any] = {}
    for set_name in ("raw300", "raw500"):
        profiling_false[set_name] = _profile_false_real_images(
            set_name,
            image_sets[set_name],
            cfg,
            engine,
            out_dir / "profiling_false",
        )

    baseline = json.loads((out_dir / "p4d_profiling_false_baseline.json").read_text(encoding="utf-8"))
    regressions: dict[str, Any] = {}
    for set_name in ("raw300", "raw500"):
        baseline_p50 = float(baseline["sets"][set_name]["p50_ms"])
        current_p50 = float(profiling_false[set_name]["p50_ms"])
        regressions[set_name] = {
            "baseline_p50_ms": baseline_p50,
            "current_p50_ms": current_p50,
            "regression_fraction": (current_p50 - baseline_p50) / baseline_p50,
        }

    baseline_paths = {
        "key_set": Path("runs/p4d_fast_profile_validation/key_set/candidate/proposals.jsonl"),
        "raw300": Path("runs/p4d_fast_profile_validation/raw_300/candidate/proposals.jsonl"),
        "raw500": Path("runs/p4d_fast_profile_validation/raw_500/candidate/proposals.jsonl"),
    }
    proposal_diff = _proposal_diff(proposal_rows, baseline_paths)
    proposal_diff["profiling_false_performance"] = regressions
    proposal_diff["profiling_false_max_regression_fraction"] = max(
        item["regression_fraction"] for item in regressions.values()
    )

    nsys_path = shutil.which("nsys")
    nsys_preflight = {
        "available": nsys_path is not None,
        "path": nsys_path,
        "timeline_captured": False,
        "reason": None if nsys_path else "nsys executable was not found on PATH",
    }
    resource = _resource_sample(
        cfg,
        engine,
        image_sets["raw300"][: max(args.resource_images, 1)],
        out_dir / "resource_sampling",
    )
    boundary = {
        "stage": "p6a_unified_candidate_profile",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata_keys": sorted(key for key in memory_meta if key != "memory"),
        },
        "timing_contract": {
            "candidate_kernel_ms": "in-memory gray through proposal rows; excludes read, crop, JSON, and commit",
            "candidate_online_ms": "image path through read, candidate kernel, and JSON serialization buffer",
            "candidate_commit_ms": "candidate_online plus buffered JSONL write and flush",
            "crop_order": "materialize_crop_images runs after candidate_online closes",
            "gpu_stages": "CUDA Event with NVTX ranges when profiling=true",
            "profiling_false": "no stage timing dictionary, NVTX text, CUDA Event, or profiling synchronization",
        },
        "hot_cache": hot,
        "real_read_profiled": profiled_sets,
        "real_read_profiling_false": profiling_false,
        "resource_sampling": resource,
        "nsys_preflight": nsys_preflight,
    }
    fallback_summary = {
        "fallback_count": int(engine.backend_observability(speed_sensitive=True)["fallback_count"]),
        "fallback_reasons": engine.backend_observability(speed_sensitive=True)["fallback_reasons"],
        "degraded_fast_path": engine.backend_observability(speed_sensitive=True)["degraded_fast_path"],
        "profile_invalid_for_speed": engine.backend_observability(speed_sensitive=True)[
            "profile_invalid_for_speed"
        ],
        "per_set": {
            set_name: summary["backend_observability"]
            for set_name, summary in profiled_sets.items()
        },
    }
    gap = _historical_gap_decomposition(
        hot_image,
        Path("runs/fast_5070_candidate/benchmark_fps.json"),
        Path("runs/p4d_fast_profile_validation/raw_300/validation_summary.json"),
        hot,
        profiled_sets["raw300"],
    )

    _write_csv(out_dir / "per_image_timing.csv", per_image)
    for filename, payload in (
        ("boundary_profile.json", boundary),
        ("timing_gap_decomposition.json", gap),
        ("proposal_diff_vs_p4d.json", proposal_diff),
        ("fallback_summary.json", fallback_summary),
    ):
        (out_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "out_dir": str(out_dir),
                "proposal_exact": proposal_diff["all_exact"],
                "fallback_count": fallback_summary["fallback_count"],
                "max_profiling_false_regression": proposal_diff[
                    "profiling_false_max_regression_fraction"
                ],
                "gap_explanation_rate": gap["explanation_rate"],
                "unexplained_ms": gap["unexplained_ms"],
                "nsys": nsys_preflight,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
