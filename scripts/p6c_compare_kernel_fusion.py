from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
import platform
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.utils.profiling import STAGE_TIMING_KEYS


@dataclass(frozen=True)
class Experiment:
    name: str
    isolated_change: str
    reference: str | None
    overrides: dict[str, object]


EXPERIMENTS = (
    Experiment(
        "p6a_baseline",
        "unmodified p6a-candidate-plan-ready runtime",
        None,
        {
            "shared_gray_roi_tensor": False,
            "aux_keep_on_gpu": False,
            "aux_workspace_reuse": False,
        },
    ),
    Experiment(
        "c1_shared_gray",
        "one gray ROI GPU tensor shared by photometric, small_contrast, and dark_blob",
        "p6a_baseline",
        {
            "shared_gray_roi_tensor": True,
            "aux_keep_on_gpu": False,
            "aux_workspace_reuse": False,
        },
    ),
    Experiment(
        "c1_gpu_aux_fusion",
        "photometric and small_contrast stay on GPU through auxiliary fusion",
        "c1_shared_gray",
        {
            "shared_gray_roi_tensor": True,
            "aux_keep_on_gpu": True,
            "aux_workspace_reuse": False,
        },
    ),
    Experiment(
        "c1_combined",
        "cached kernels/indices and reusable exact morphology workspace",
        "p6a_baseline",
        {
            "shared_gray_roi_tensor": True,
            "aux_keep_on_gpu": True,
            "aux_workspace_reuse": True,
        },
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


def _row_hash(rows: list[dict[str, Any]]) -> str:
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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
    stage_samples = {key: [] for key in STAGE_TIMING_KEYS}
    row_hashes: list[str] = []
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
            for key in STAGE_TIMING_KEYS:
                stage_samples[key].append(float(timing.get(key, 0.0)))
            proposal_count += sum(1 for row in rows if not row.get("empty"))
            row_hashes.append(_row_hash(rows))
            if index % 20 == 0 or index == len(images):
                print(f"{experiment.name}: {index}/{len(images)}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    observability = engine.backend_observability(speed_sensitive=True)
    result = {
        "experiment": experiment.name,
        "isolated_change": experiment.isolated_change,
        "reference": experiment.reference,
        "switches": experiment.overrides,
        "source_revision": _source_revision(),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "image_count": len(images),
        "proposal_count": proposal_count,
        "timing": {name: _stats(values) for name, values in samples.items()},
        "stage_timing": {key: _stats(values) for key, values in stage_samples.items()},
        "peak_vram_mb": (
            torch.cuda.max_memory_allocated() / (1024.0 * 1024.0) if torch.cuda.is_available() else 0.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "fallback_count": int(observability["fallback_count"]),
        "degraded_fast_path": bool(observability["degraded_fast_path"]),
        "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
        "backend_observability": observability,
        "row_hashes": row_hashes,
        "manifest": str(manifest_path),
    }
    (experiment_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _source_revision() -> str:
    import subprocess

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def _load_results(out_dir: Path) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for experiment in EXPERIMENTS:
        path = out_dir / "ablations" / experiment.name / "result.json"
        if path.exists():
            results[experiment.name] = json.loads(path.read_text(encoding="utf-8"))
    return results


def _flatten(result: dict[str, Any], by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    baseline = by_name.get("p6a_baseline")
    reference = by_name.get(str(result["reference"])) if result.get("reference") else None
    online_p50 = float(result["timing"]["candidate_online"]["p50_ms"])
    reference_p50 = (
        float(reference["timing"]["candidate_online"]["p50_ms"]) if reference else online_p50
    )
    baseline_p50 = (
        float(baseline["timing"]["candidate_online"]["p50_ms"]) if baseline else online_p50
    )
    return {
        "experiment": result["experiment"],
        "isolated_change": result["isolated_change"],
        "reference": result.get("reference") or "",
        "source_revision": result["source_revision"],
        "switches": json.dumps(result["switches"], sort_keys=True),
        "image_count": result["image_count"],
        "proposal_count": result["proposal_count"],
        "proposal_rows_exact_vs_p6a": (
            result["row_hashes"] == baseline["row_hashes"] if baseline else True
        ),
        "candidate_online_improvement_ms_vs_reference": reference_p50 - online_p50,
        "candidate_online_improvement_ms_vs_p6a": baseline_p50 - online_p50,
        "candidate_online_improvement_fraction_vs_p6a": (
            (baseline_p50 - online_p50) / baseline_p50 if baseline_p50 else 0.0
        ),
        "candidate_kernel_p50_ms": result["timing"]["candidate_kernel"]["p50_ms"],
        "candidate_online_p50_ms": online_p50,
        "candidate_online_p90_ms": result["timing"]["candidate_online"]["p90_ms"],
        "candidate_online_p99_ms": result["timing"]["candidate_online"]["p99_ms"],
        "candidate_commit_p50_ms": result["timing"]["candidate_commit"]["p50_ms"],
        "aux_photometric_p50_ms": result["stage_timing"]["aux_photometric_ms"]["p50_ms"],
        "aux_small_contrast_p50_ms": result["stage_timing"]["aux_small_contrast_ms"]["p50_ms"],
        "map_merge_p50_ms": result["stage_timing"]["map_merge_ms"]["p50_ms"],
        "knn_p50_ms": result["stage_timing"]["knn_ms"]["p50_ms"],
        "dark_blob_p50_ms": result["stage_timing"]["dark_blob_ms"]["p50_ms"],
        "peak_vram_mb": result["peak_vram_mb"],
        "fallback_count": result["fallback_count"],
        "degraded_fast_path": result["degraded_fast_path"],
        "profile_invalid_for_speed": result["profile_invalid_for_speed"],
    }


def _write_summary(out_dir: Path) -> None:
    by_name = _load_results(out_dir)
    rows = [_flatten(by_name[item.name], by_name) for item in EXPERIMENTS if item.name in by_name]
    if not rows:
        return
    with (out_dir / "ablation_summary.csv").open(encoding="utf-8-sig", mode="w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    timing_summary = {
        "stage": "p6c_exact_kernel_fusion",
        "classification_in_timing": False,
        "experiments": [
            {key: value for key, value in by_name[item.name].items() if key != "row_hashes"}
            for item in EXPERIMENTS
            if item.name in by_name
        ],
    }
    (out_dir / "timing_summary.json").write_text(
        json.dumps(timing_summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gated P6-C shared auxiliary-map ablations.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--image-list", default="runs/validation_sets/raw_stratified_300.txt")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--out-dir", default="runs/p6c_exact_kernel_fusion")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    requested = set(args.only or [])
    experiments = [item for item in EXPERIMENTS if not requested or item.name in requested]
    missing = requested - {item.name for item in experiments}
    if missing:
        raise ValueError(f"Unknown experiments: {sorted(missing)}")

    images = _resolve_images(Path(args.image_list), Path(args.input_dir).resolve(), int(args.limit))
    cfg = load_config(args.config, args.profile)
    memory, _ = load_memory_bank(args.memory_bank)
    for experiment in experiments:
        print(f"start {experiment.name}: {experiment.isolated_change}", flush=True)
        _run_experiment(
            experiment,
            cfg,
            memory,
            Path(args.checkpoint).resolve(),
            images,
            out_dir,
            int(args.warmup),
        )
        _write_summary(out_dir)
    print(json.dumps({"out_dir": str(out_dir), "experiments": [item.name for item in experiments]}, indent=2))


if __name__ == "__main__":
    main()
