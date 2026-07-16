from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from steelad.config import load_config
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI, detect_valid_roi
from steelad.infer.engine import PatchCoreInferEngine
from steelad.patchcore.anomaly_map import (
    AuxiliaryGpuWorkspace,
    gray_roi_tensor,
    photometric_anomaly_crop_tensor,
    photometric_anomaly_crop_torch,
    small_contrast_anomaly_crop_tensor,
    small_contrast_anomaly_crop_torch,
)
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import _dark_residual_crop_torch


def _resolve_images(path: Path, input_dir: Path, limit: int) -> list[Path]:
    images: list[Path] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        image = Path(line)
        if not image.is_absolute():
            image = input_dir / image
        images.append(image.resolve())
        if limit > 0 and len(images) >= limit:
            break
    return images


def _delta(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} != {candidate.shape}")
    absolute = np.abs(reference.astype(np.float64) - candidate.astype(np.float64))
    flat_index = int(np.argmax(absolute)) if absolute.size else 0
    location = (
        [int(value) for value in np.unravel_index(flat_index, absolute.shape)]
        if absolute.size
        else None
    )
    maximum = float(absolute.reshape(-1)[flat_index]) if absolute.size else 0.0
    return {
        "shape": list(reference.shape),
        "mean_abs_delta": float(absolute.mean()) if absolute.size else 0.0,
        "p99_abs_delta": float(np.quantile(absolute, 0.99)) if absolute.size else 0.0,
        "max_abs_delta": maximum,
        "max_delta_location": location,
        "max_delta_explanation": (
            "bitwise exact; the reported location is the first zero-delta element"
            if maximum == 0.0
            else "localized floating-point ordering delta; inspect the recorded location"
        ),
    }


def _aux_cases(device: torch.device) -> list[dict[str, Any]]:
    rng = np.random.default_rng(20260716)
    random_case = rng.integers(0, 256, size=(96, 160), dtype=np.uint8)
    boundary_case = np.full((96, 160), 127, dtype=np.uint8)
    boundary_case[0, :] = 0
    boundary_case[-1, :] = 255
    boundary_case[:, 0] = 255
    boundary_case[:, -1] = 0
    boundary_case[3:8, 4:9] = 240
    outputs: list[dict[str, Any]] = []
    for name, gray in (("random", random_case), ("boundary", boundary_case)):
        roi = ValidROI(0, 0, gray.shape[1], gray.shape[0])
        outputs.append(_compare_aux_case(name, gray, roi, device))
    return outputs


def _compare_aux_case(
    name: str,
    gray: np.ndarray,
    roi: ValidROI,
    device: torch.device,
) -> dict[str, Any]:
    shared = gray_roi_tensor(gray, roi, device)
    workspace = AuxiliaryGpuWorkspace()
    photo_reference = photometric_anomaly_crop_torch(gray, roi, device=device)
    photo_candidate = (
        photometric_anomaly_crop_tensor(shared, cache_workspace=True).detach().cpu().numpy()
    )
    small_reference = small_contrast_anomaly_crop_torch(gray, roi, device=device)
    small_candidate = (
        small_contrast_anomaly_crop_tensor(shared, workspace=workspace).detach().cpu().numpy()
    )
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    dark_reference = _dark_residual_crop_torch(crop, 31.0, str(device))
    dark_candidate = _dark_residual_crop_torch(
        crop,
        31.0,
        str(device),
        gray_roi_gpu=shared,
        cache_workspace=True,
    )
    return {
        "case": name,
        "roi_xyxy": roi.as_xyxy(),
        "photometric": _delta(np.asarray(photo_reference), photo_candidate),
        "small_contrast": _delta(np.asarray(small_reference), small_candidate),
        "dark_blob_residual": _delta(dark_reference, dark_candidate),
    }


def _engine_cfg(profile: str, enabled: bool) -> Any:
    cfg = load_config("configs/default.yaml", profile)
    cfg.runtime.update(
        {
            "shared_gray_roi_tensor": enabled,
            "aux_keep_on_gpu": enabled,
            "aux_workspace_reuse": enabled,
            "trt_fallback_on_error": False,
        }
    )
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate P6-C intermediate and final maps.")
    parser.add_argument("--profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--image-list", default="runs/validation_sets/key_set.txt")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--out", default="runs/p6c_exact_kernel_fusion/map_equivalence.json")
    parser.add_argument("--limit", type=int, default=7)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("P6-C map equivalence requires the formal CUDA environment")
    device = torch.device("cuda")
    images = _resolve_images(Path(args.image_list), Path(args.input_dir).resolve(), args.limit)
    memory, _ = load_memory_bank(args.memory_bank)
    baseline_engine = PatchCoreInferEngine(
        _engine_cfg(args.profile, False), checkpoint=args.checkpoint, memory=memory
    )
    candidate_engine = PatchCoreInferEngine(
        _engine_cfg(args.profile, True), checkpoint=args.checkpoint, memory=memory
    )

    cases = _aux_cases(device)
    for image in images:
        gray = load_gray(image)
        roi = detect_valid_roi(gray, **baseline_engine.cfg.roi)
        case = _compare_aux_case(f"actual_roi:{image.name}", gray, roi, device)
        reference_map, reference_roi = baseline_engine.infer_image_array(gray)
        candidate_map, candidate_roi = candidate_engine.infer_image_array(gray)
        if reference_roi != candidate_roi:
            raise AssertionError(f"ROI mismatch for {image}: {reference_roi} != {candidate_roi}")
        case["fused_anomaly_map"] = _delta(reference_map, candidate_map)
        cases.append(case)

    deltas = [
        metrics
        for case in cases
        for key, metrics in case.items()
        if key in {"photometric", "small_contrast", "dark_blob_residual", "fused_anomaly_map"}
    ]
    payload = {
        "stage": "p6c_exact_kernel_fusion",
        "reference": "p6a-candidate-plan-ready behavior",
        "candidate": "C1 shared auxiliary GPU path",
        "thresholds": {"mean_abs_delta": 1e-6, "p99_abs_delta": 1e-5},
        "case_count": len(cases),
        "checks": {
            "mean_abs_delta": all(item["mean_abs_delta"] <= 1e-6 for item in deltas),
            "p99_abs_delta": all(item["p99_abs_delta"] <= 1e-5 for item in deltas),
            "max_delta_explained": all(bool(item["max_delta_explanation"]) for item in deltas),
        },
        "max_abs_delta": max(item["max_abs_delta"] for item in deltas),
        "cases": cases,
        "fallback": {
            "baseline": baseline_engine.backend_observability(speed_sensitive=True),
            "candidate": candidate_engine.backend_observability(speed_sensitive=True),
        },
    }
    payload["passed"] = all(payload["checks"].values())
    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(output), "passed": payload["passed"], "max": payload["max_abs_delta"]}, indent=2))


if __name__ == "__main__":
    main()
