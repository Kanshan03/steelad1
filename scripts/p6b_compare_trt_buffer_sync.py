from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank

P6A_RUNTIME = {
    "trt_reuse_io_buffers": False,
    "trt_skip_shape_if_unchanged": False,
    "trt_bind_addresses_once": False,
    "trt_avoid_redundant_input_ops": False,
    "tile_device_dtype": "float32",
    "async_h2d": True,
    "copy_stream": False,
    "cuda_graph": False,
}


@dataclass(frozen=True)
class Experiment:
    name: str
    isolated_change: str
    reference: str | None
    overrides: dict[str, object]
    dependency: str | None = None


EXPERIMENTS = (
    Experiment("p6a_baseline", "none", None, {}),
    Experiment(
        "output_buffer_reuse",
        "trt_reuse_io_buffers=true",
        "p6a_baseline",
        {"trt_reuse_io_buffers": True},
    ),
    Experiment(
        "shape_cache",
        "trt_skip_shape_if_unchanged=true",
        "p6a_baseline",
        {"trt_skip_shape_if_unchanged": True},
    ),
    Experiment(
        "binding_reuse",
        "trt_bind_addresses_once=true",
        "output_buffer_reuse",
        {"trt_reuse_io_buffers": True, "trt_bind_addresses_once": True},
        dependency="output_buffer_reuse fixes the output pointer; delta is measured against that run",
    ),
    Experiment(
        "tile_device_fp16",
        "tile_device_dtype=float16",
        "p6a_baseline",
        {"tile_device_dtype": "float16"},
    ),
    Experiment(
        "avoid_redundant_input_ops",
        "trt_avoid_redundant_input_ops=true",
        "tile_device_fp16",
        {"tile_device_dtype": "float16", "trt_avoid_redundant_input_ops": True},
        dependency="tile_device_fp16 makes the TensorRT input dtype/device/contiguity already correct",
    ),
    Experiment(
        "async_h2d_off",
        "async_h2d=false",
        "async_h2d_on",
        {"async_h2d": False},
    ),
    Experiment(
        "async_h2d_on",
        "async_h2d=true (independent repeat)",
        "async_h2d_off",
        {"async_h2d": True},
    ),
    Experiment(
        "copy_stream",
        "copy_stream=true",
        "async_h2d_on",
        {"async_h2d": True, "copy_stream": True},
        dependency="copy_stream requires pinned non-blocking H2D; delta is measured against async_h2d_on",
    ),
    Experiment(
        "combined_candidate",
        "selected buffer/shape/binding/FP16 switches",
        "p6a_baseline",
        {
            "trt_reuse_io_buffers": True,
            "trt_skip_shape_if_unchanged": True,
            "trt_bind_addresses_once": True,
            "trt_avoid_redundant_input_ops": False,
            "tile_device_dtype": "float16",
            "async_h2d": True,
            "copy_stream": False,
        },
        dependency=(
            "formal combined candidate; redundant input-op and copy-stream experiments remain isolated but are "
            "excluded because their gain was not repeatable"
        ),
    ),
)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "p50_ms": _percentile(values, 0.50),
        "p90_ms": _percentile(values, 0.90),
        "p99_ms": _percentile(values, 0.99),
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
    }


def _resolve_images(path: Path, input_dir: Path, limit: int) -> list[Path]:
    images: list[Path] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        image = Path(line)
        if not image.is_absolute():
            image = input_dir / image
        image = image.resolve()
        if not image.exists():
            raise FileNotFoundError(image)
        images.append(image)
        if limit > 0 and len(images) >= limit:
            break
    if not images:
        raise ValueError(f"No images resolved from {path}")
    return images


def _disable_outputs(cfg: Any) -> None:
    for output_cfg in (cfg.runtime.setdefault("outputs", {}), cfg.postprocess.setdefault("outputs", {})):
        for key in ("save_crops", "save_masks", "save_heatmaps", "save_overlay"):
            output_cfg[key] = False


def _canonical_rows(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _run_experiment(
    experiment: Experiment,
    base_cfg: Any,
    memory: torch.Tensor,
    checkpoint: Path,
    images: list[Path],
    out_dir: Path,
    warmup: int,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.runtime.update(P6A_RUNTIME)
    cfg.runtime.update(experiment.overrides)
    cfg.runtime["trt_fallback_on_error"] = False
    _disable_outputs(cfg)

    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    experiment_dir = out_dir / "ablations" / experiment.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    for image in images[: max(warmup, 0)]:
        infer_one_image(cfg, engine, image, experiment_dir, profile_timing=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    samples = {"candidate_kernel": [], "candidate_online": [], "candidate_commit": []}
    row_fingerprints: list[str] = []
    proposal_count = 0
    manifest_path = experiment_dir / "proposals.jsonl"
    started = time.perf_counter()
    with manifest_path.open("w", encoding="utf-8", buffering=1024 * 1024) as manifest:
        for index, image in enumerate(images, 1):
            serialized: list[str] = []
            rows, timing = infer_one_image(
                cfg,
                engine,
                image,
                experiment_dir,
                profile_timing=True,
                return_timing=True,
                serialized_jsonl_out=serialized,
            )
            commit_started = time.perf_counter_ns()
            manifest.write(serialized[0])
            manifest.flush()
            commit_ms = (time.perf_counter_ns() - commit_started) / 1_000_000.0
            samples["candidate_kernel"].append(float(timing["candidate_kernel_ms"]))
            samples["candidate_online"].append(float(timing["candidate_online_ms"]))
            samples["candidate_commit"].append(float(timing["candidate_online_ms"]) + commit_ms)
            proposal_count += sum(1 for row in rows if not row.get("empty"))
            row_fingerprints.append(_canonical_rows(rows))
            if index % 20 == 0 or index == len(images):
                print(f"{experiment.name}: {index}/{len(images)}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    observability = engine.backend_observability(speed_sensitive=True)
    result = {
        "experiment": experiment.name,
        "isolated_change": experiment.isolated_change,
        "reference": experiment.reference,
        "dependency": experiment.dependency,
        "switches": {**P6A_RUNTIME, **experiment.overrides},
        "image_count": len(images),
        "proposal_count": proposal_count,
        "timing": {name: _stats(values) for name, values in samples.items()},
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "fallback_count": int(observability["fallback_count"]),
        "degraded_fast_path": bool(observability["degraded_fast_path"]),
        "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
        "backend_observability": observability,
        "row_fingerprints": row_fingerprints,
        "manifest": str(manifest_path),
    }
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _flatten_result(result: dict[str, Any], by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    reference_name = result["reference"]
    reference = by_name.get(reference_name) if reference_name else None
    online_p50 = float(result["timing"]["candidate_online"]["p50_ms"])
    reference_p50 = (
        float(reference["timing"]["candidate_online"]["p50_ms"]) if reference is not None else online_p50
    )
    improvement_ms = reference_p50 - online_p50
    baseline = by_name["p6a_baseline"]
    exact = result["row_fingerprints"] == baseline["row_fingerprints"]
    row = {
        "experiment": result["experiment"],
        "isolated_change": result["isolated_change"],
        "reference": reference_name or "",
        "dependency": result["dependency"] or "",
        "switches": json.dumps(result["switches"], ensure_ascii=False, sort_keys=True),
        "image_count": result["image_count"],
        "proposal_count": result["proposal_count"],
        "proposal_rows_exact_vs_p6a": exact,
        "candidate_online_improvement_ms_vs_reference": improvement_ms,
        "candidate_online_improvement_fraction_vs_reference": improvement_ms / reference_p50 if reference_p50 else 0.0,
        "peak_vram_mb": result["peak_vram_mb"],
        "peak_vram_growth_fraction_vs_p6a": (
            float(result["peak_vram_mb"]) - float(baseline["peak_vram_mb"])
        )
        / max(float(baseline["peak_vram_mb"]), 1e-12),
        "fallback_count": result["fallback_count"],
        "degraded_fast_path": result["degraded_fast_path"],
        "profile_invalid_for_speed": result["profile_invalid_for_speed"],
    }
    for boundary in ("candidate_kernel", "candidate_online", "candidate_commit"):
        for percentile in ("p50_ms", "p90_ms", "p99_ms"):
            row[f"{boundary}_{percentile}"] = result["timing"][boundary][percentile]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated P6-B TensorRT buffer/transfer/sync ablations.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--image-list", default="runs/validation_sets/raw_stratified_300.txt")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--out-dir", default="runs/p6b_trt_buffer_sync")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    images = _resolve_images(Path(args.image_list), Path(args.input_dir).resolve(), int(args.limit))
    base_cfg = load_config(args.config, args.profile)
    memory, _ = load_memory_bank(args.memory_bank)
    requested = set(args.only or [])
    experiments = [item for item in EXPERIMENTS if not requested or item.name in requested]
    missing = requested - {item.name for item in experiments}
    if missing:
        raise ValueError(f"Unknown experiments: {sorted(missing)}")

    results: list[dict[str, Any]] = []
    for experiment in experiments:
        print(f"start {experiment.name}: {experiment.isolated_change}", flush=True)
        results.append(
            _run_experiment(
                experiment,
                base_cfg,
                memory,
                Path(args.checkpoint).resolve(),
                images,
                out_dir,
                int(args.warmup),
            )
        )

    by_name = {result["experiment"]: result for result in results}
    required_references = {
        str(result["reference"]) for result in results if result["reference"] and result["reference"] not in by_name
    }
    if required_references:
        raise ValueError(f"Selected experiments omit references: {sorted(required_references)}")
    rows = [_flatten_result(result, by_name) for result in results]
    csv_path = out_dir / "ablation_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    combined = by_name.get("combined_candidate")
    graph_assessment = {
        "evaluated": False,
        "enabled": False,
        "pass_required": False,
        "reason": (
            "CUDA Graph was not enabled: TensorRT workspace pointer stability is not exposed by this runtime; "
            "shape and binding counters are recorded before any future graph evaluation."
        ),
        "shape_pointer_evidence": (
            combined["backend_observability"].get("feature_backend_runtime", {}) if combined else {}
        ),
    }
    timing_summary = {
        "stage": "p6b_trt_buffer_sync",
        "image_list": str(Path(args.image_list).resolve()),
        "image_count": len(images),
        "classification_in_timing": False,
        "experiments": [
            {key: value for key, value in result.items() if key != "row_fingerprints"} for result in results
        ],
        "cuda_graph_assessment": graph_assessment,
    }
    (out_dir / "timing_summary.json").write_text(
        json.dumps(timing_summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps({"ablation_summary": str(csv_path), "timing_summary": str(out_dir / "timing_summary.json")}, indent=2))


if __name__ == "__main__":
    main()
