from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steelad.config import load_config, load_yaml_dict
from steelad.eval.report import draw_manifest_boxes
from steelad.infer.classify_adapter import classify_proposals_with_external_classifier
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import bbox_iou
from steelad.utils.jsonl import read_jsonl, write_jsonl
from steelad.utils.profiling import (
    divide_stage_timing_ms,
    merge_stage_timings_ms,
    normalize_stage_timing_ms,
)

BACKGROUND_KEYWORDS = ("背景",)


@dataclass
class RunResult:
    key: str
    profile: str
    run_dir: Path
    proposals_path: Path
    classified_path: Path
    summary: dict[str, Any]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _json_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _class_name(row: dict[str, Any]) -> str | None:
    value = row.get("classifier_class_name")
    return None if value is None else str(value)


def _is_background(row: dict[str, Any]) -> bool | None:
    class_name = _class_name(row)
    if class_name is None:
        return None
    return any(keyword in class_name for keyword in BACKGROUND_KEYWORDS)


def _is_non_background(row: dict[str, Any]) -> bool:
    return _is_background(row) is False


def _top3(row: dict[str, Any]) -> list[str]:
    top_k = row.get("classifier_top_k") or []
    return [str(item.get("class_name")) for item in top_k[:3] if isinstance(item, dict)]


def _bbox_area(bbox: list[int]) -> int:
    return max(0, int(bbox[2]) - int(bbox[0])) * max(0, int(bbox[3]) - int(bbox[1]))


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    return 0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))


def _proposal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not row.get("empty") and row.get("bbox_xyxy")]


def _rows_by_image(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _proposal_rows(rows):
        image_id = str(row.get("image_id") or Path(str(row.get("image_path"))).stem)
        grouped.setdefault(image_id, []).append(row)
    return grouped


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _std(values: list[float]) -> float:
    return float(np.std(np.asarray(values, dtype=np.float64))) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), q))


def _series_stats(values: list[float]) -> dict[str, float]:
    return {
        "mean": _mean(values),
        "std": _std(values),
        "p50": _quantile(values, 0.50),
        "p90": _quantile(values, 0.90),
        "p99": _quantile(values, 0.99),
        "max": max(values) if values else 0.0,
    }


def _resolve_image_list(path: Path, input_dir: Path) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        item = line.strip()
        if not item or item.startswith("#"):
            continue
        candidate = Path(item)
        if candidate.exists():
            image_path = candidate.resolve()
        elif (Path.cwd() / candidate).exists():
            image_path = (Path.cwd() / candidate).resolve()
        else:
            image_path = (input_dir / f"{item}.jpg").resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image list entry not found: {item} -> {image_path}")
        if image_path not in seen:
            paths.append(image_path)
            seen.add(image_path)
    if not paths:
        raise ValueError(f"No images found in {path}")
    return paths


def _disable_internal_artifact_writes(cfg) -> None:
    flags = {
        "save_crops": False,
        "save_masks": False,
        "save_heatmaps": False,
        "save_overlay": False,
    }
    cfg.runtime["mode"] = "online"
    cfg.runtime["outputs"] = dict(flags)
    cfg.postprocess["outputs"] = dict(flags)


def _apply_baseline_speed_backend_overrides(cfg, candidate_cfg) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    for key in ("feature_backend", "trt_512_engine", "trt_768_engine", "trt_fallback_on_error", "compare_trt_pytorch"):
        if key in candidate_cfg.runtime:
            cfg.runtime[key] = candidate_cfg.runtime[key]
            overrides[f"runtime.{key}"] = candidate_cfg.runtime[key]

    if "strategy" in candidate_cfg.tiling:
        cfg.tiling["strategy"] = candidate_cfg.tiling["strategy"]
        overrides["tiling.strategy"] = candidate_cfg.tiling["strategy"]

    candidate_knn = dict(candidate_cfg.patchcore.get("knn", {}))
    if candidate_knn:
        cfg.patchcore.setdefault("knn", {}).update(candidate_knn)
        overrides["patchcore.knn"] = candidate_knn

    candidate_map = dict(candidate_cfg.patchcore.get("anomaly_map", {}))
    map_overrides = {
        key: candidate_map[key]
        for key in ("rebuild_backend", "fallback_on_error")
        if key in candidate_map
    }
    if map_overrides:
        cfg.patchcore.setdefault("anomaly_map", {}).update(map_overrides)
        overrides["patchcore.anomaly_map"] = map_overrides
    return overrides


def _load_classifier_cfg(cfg, classifier_config: Path) -> dict[str, Any]:
    classifier_cfg = dict(cfg.classifier_bridge)
    classifier_cfg.update(load_yaml_dict(classifier_config))
    return classifier_cfg


def _classifier_none_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        item = dict(row)
        item.update(
            {
                "classifier_class_id": None,
                "classifier_class_name": None,
                "classifier_confidence": None,
                "classifier_top_k": [],
                "classifier_error": None,
            }
        )
        out.append(item)
    return out


def _run_profile(
    args: argparse.Namespace,
    key: str,
    profile: Path,
    image_paths: list[Path],
    memory: torch.Tensor,
) -> RunResult:
    cfg = load_config(Path(args.config), profile)
    baseline_overrides = {}
    if key == "baseline" and not args.strict_baseline_profile:
        candidate_cfg = load_config(Path(args.config), Path(args.candidate_profile))
        baseline_overrides = _apply_baseline_speed_backend_overrides(cfg, candidate_cfg)
    _disable_internal_artifact_writes(cfg)

    run_dir = Path(args.out_dir).resolve() / key
    run_dir.mkdir(parents=True, exist_ok=True)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    if args.warmup > 0:
        for _ in range(args.warmup):
            engine.infer_image_map(image_paths[0])
            _sync()

    rows: list[dict[str, Any]] = []
    crop_images: dict[str, np.ndarray] | None = {} if args.classify else None
    per_image: list[dict[str, Any]] = []
    stage_total = normalize_stage_timing_ms(None)
    started = time.perf_counter()
    for image_path in image_paths:
        image_started = time.perf_counter()
        image_rows, timing = infer_one_image(
            cfg,
            engine,
            image_path,
            run_dir,
            profile_timing=True,
            profile_sync=False,
            return_timing=True,
            crop_images=crop_images,
        )
        _sync()
        elapsed = time.perf_counter() - image_started
        rows.extend(image_rows)
        stage_total = merge_stage_timings_ms(stage_total, timing)
        per_image.append(
            {
                "image_id": image_path.stem,
                "image_path": str(image_path),
                "proposal_count": sum(1 for row in image_rows if not row.get("empty")),
                "infer_seconds": elapsed,
                "candidate_kernel_seconds": float(timing["candidate_kernel_ms"]) / 1000.0,
                "candidate_online_seconds": float(timing["candidate_online_ms"]) / 1000.0,
                "materialize_crop_images_seconds": float(timing["materialize_crop_images_ms"]) / 1000.0,
                "serialize_json_seconds": float(timing["serialize_json_ms"]) / 1000.0,
                "stage_timing_ms": timing,
                "tile_stats": engine.last_tile_stats,
            }
        )
    infer_seconds = time.perf_counter() - started

    proposals_path = run_dir / "proposals.jsonl"
    commit_started = time.perf_counter()
    write_jsonl(proposals_path, rows)
    commit_json_seconds = time.perf_counter() - commit_started

    classified_path = run_dir / "classified_proposals.jsonl"
    classifier_stats: dict[str, Any]
    if args.classify:
        classifier_stats = classify_proposals_with_external_classifier(
            proposals_path,
            classified_path,
            _load_classifier_cfg(cfg, Path(args.classifier_config)),
            crop_images=crop_images or {},
        )
    else:
        write_jsonl(classified_path, _classifier_none_rows(rows))
        classifier_stats = {"enabled": False}

    localization_draw = draw_manifest_boxes(
        proposals_path,
        run_dir / "localization_boxes_raw",
        include_background=True,
        use_expanded_bbox=False,
        clip_to_roi=True,
        draw_roi=True,
    )
    boxed_draw = draw_manifest_boxes(
        classified_path,
        run_dir / "boxed_overlays",
        include_background=True,
        use_expanded_bbox=True,
        clip_to_roi=True,
        draw_roi=True,
    )
    image_count = len(image_paths)
    summary = {
        "key": key,
        "profile": str(profile),
        "run_dir": str(run_dir),
        "image_count": image_count,
        "proposal_count": sum(item["proposal_count"] for item in per_image),
        "infer_seconds": infer_seconds,
        "infer_seconds_per_image": infer_seconds / max(image_count, 1),
        "candidate_kernel_seconds_per_image": sum(
            item["candidate_kernel_seconds"] for item in per_image
        )
        / max(image_count, 1),
        "candidate_online_seconds_per_image": sum(
            item["candidate_online_seconds"] for item in per_image
        )
        / max(image_count, 1),
        "materialize_crop_images_seconds_per_image": sum(
            item["materialize_crop_images_seconds"] for item in per_image
        )
        / max(image_count, 1),
        "serialize_json_seconds_per_image": sum(
            item["serialize_json_seconds"] for item in per_image
        )
        / max(image_count, 1),
        "commit_json_seconds": commit_json_seconds,
        "candidate_commit_seconds_per_image": (
            sum(item["candidate_online_seconds"] for item in per_image) + commit_json_seconds
        )
        / max(image_count, 1),
        "per_image": per_image,
        "stage_timing_ms_total": stage_total,
        "stage_timing_ms_mean_per_image": divide_stage_timing_ms(stage_total, image_count),
        "classifier_stats": classifier_stats,
        "backend_observability": engine.backend_observability(speed_sensitive=False),
        "internal_artifact_writes_disabled": True,
        "baseline_speed_backend_overrides": baseline_overrides,
        "outputs": {
            "proposals": str(proposals_path),
            "classified_proposals": str(classified_path),
            "localization_overlays_dir": str(run_dir / "localization_boxes_raw"),
            "boxed_overlays_dir": str(run_dir / "boxed_overlays"),
        },
        "draw_outputs": {
            "localization": localization_draw,
            "boxed": boxed_draw,
        },
    }
    (run_dir / "variant_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return RunResult(
        key=key,
        profile=str(profile),
        run_dir=run_dir,
        proposals_path=proposals_path,
        classified_path=classified_path,
        summary=summary,
    )


def _match_image_rows(
    reference: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    iou_threshold: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    used: set[int] = set()
    matches: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    for ref_index, ref in enumerate(reference):
        ref_bbox = [int(value) for value in ref["bbox_xyxy"]]
        best_iou = -1.0
        best_index: int | None = None
        for cand_index, cand in enumerate(candidate):
            if cand_index in used:
                continue
            cand_bbox = [int(value) for value in cand["bbox_xyxy"]]
            iou = bbox_iou(ref_bbox, cand_bbox)
            if iou > best_iou:
                best_iou = iou
                best_index = cand_index
        if best_index is None or best_iou < iou_threshold:
            missed.append(
                {
                    "reference_index": ref_index,
                    "nearest_candidate_index": best_index,
                    "nearest_iou": 0.0 if best_iou < 0.0 else float(best_iou),
                    "reference": ref,
                    "nearest_candidate": candidate[best_index] if best_index is not None else None,
                }
            )
            continue

        used.add(best_index)
        cand = candidate[best_index]
        cand_bbox = [int(value) for value in cand["bbox_xyxy"]]
        ref_cx, ref_cy = _bbox_center(ref_bbox)
        cand_cx, cand_cy = _bbox_center(cand_bbox)
        ref_score = _score(ref)
        cand_score = _score(cand)
        matches.append(
            {
                "reference_index": ref_index,
                "candidate_index": best_index,
                "reference_proposal_id": ref.get("proposal_id"),
                "candidate_proposal_id": cand.get("proposal_id"),
                "reference_bbox": ref_bbox,
                "candidate_bbox": cand_bbox,
                "iou": float(best_iou),
                "center_distance_px": math.hypot(ref_cx - cand_cx, ref_cy - cand_cy),
                "area_ratio": _bbox_area(cand_bbox) / max(_bbox_area(ref_bbox), 1),
                "reference_score": ref_score,
                "candidate_score": cand_score,
                "score_abs_delta": abs(cand_score - ref_score),
                "score_relative_delta": (cand_score - ref_score) / max(abs(ref_score), 1e-6),
                "score_relative_error": abs(cand_score - ref_score) / max(abs(ref_score), 1e-6),
                "reference_class": _class_name(ref),
                "candidate_class": _class_name(cand),
                "background_match": _is_background(ref) == _is_background(cand),
                "top1_match": _class_name(ref) == _class_name(cand),
                "top3_exact_match": _top3(ref) == _top3(cand),
                "reference": ref,
                "candidate": cand,
            }
        )

    extra = [
        {"candidate_index": cand_index, "candidate": cand}
        for cand_index, cand in enumerate(candidate)
        if cand_index not in used
    ]
    return matches, missed, extra


def _overlay_diff(baseline: Path, candidate: Path, both_empty: bool = False) -> dict[str, Any]:
    if not baseline.exists() or not candidate.exists():
        if both_empty:
            return {"available": True, "reason": "both_empty", "mean_abs": 0.0, "max_abs": 0, "changed_pixel_ratio": 0.0}
        return {"available": False}
    a = cv2.imread(str(baseline), cv2.IMREAD_COLOR)
    b = cv2.imread(str(candidate), cv2.IMREAD_COLOR)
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


def _flatten_report_row(kind: str, image_id: str, item: dict[str, Any]) -> dict[str, Any]:
    row = item["reference"] if kind == "missed" else item["candidate"]
    bbox = row.get("bbox_xyxy") or [0, 0, 0, 0]
    out = {
        "image_id": image_id,
        "proposal_id": row.get("proposal_id"),
        "bbox_xyxy": bbox,
        "score": _score(row),
        "score_peak": row.get("score_peak"),
        "score_mean": row.get("score_mean"),
        "classifier_class_id": row.get("classifier_class_id"),
        "classifier_class_name": row.get("classifier_class_name"),
        "classifier_confidence": row.get("classifier_confidence"),
        "classifier_top_k": row.get("classifier_top_k"),
        "is_background": _is_background(row),
        "area_px": _bbox_area([int(value) for value in bbox]) if bbox else 0,
        "severity": f"{kind}_non_background" if _is_non_background(row) else f"{kind}_background_or_unclassified",
    }
    if kind == "missed":
        out["nearest_iou"] = item.get("nearest_iou", 0.0)
        nearest = item.get("nearest_candidate")
        out["nearest_candidate_proposal_id"] = nearest.get("proposal_id") if isinstance(nearest, dict) else None
        out["nearest_candidate_bbox_xyxy"] = nearest.get("bbox_xyxy") if isinstance(nearest, dict) else None
    return out


def _aggregate_match_stats(matches: list[dict[str, Any]]) -> dict[str, Any]:
    ious = [float(match["iou"]) for match in matches]
    centers = [float(match["center_distance_px"]) for match in matches]
    area_ratios = [float(match["area_ratio"]) for match in matches]
    return {
        "matched_count": len(matches),
        "min_iou": min(ious) if ious else 0.0,
        "mean_iou": _mean(ious),
        "p50_iou": _quantile(ious, 0.50),
        "p90_iou": _quantile(ious, 0.90),
        "p99_iou": _quantile(ious, 0.99),
        "max_center_distance_px": max(centers) if centers else 0.0,
        "mean_center_distance_px": _mean(centers),
        "max_area_ratio": max(area_ratios) if area_ratios else 0.0,
        "min_area_ratio": min(area_ratios) if area_ratios else 0.0,
        "mean_area_ratio": _mean(area_ratios),
    }


def _aggregate_score_stats(matches: list[dict[str, Any]], ref_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]) -> dict[str, Any]:
    score_abs = [float(match["score_abs_delta"]) for match in matches]
    score_rel = [float(match["score_relative_error"]) for match in matches]
    top_ref = max((_score(row) for row in ref_rows), default=0.0)
    top_cand = max((_score(row) for row in cand_rows), default=0.0)
    return {
        "baseline_scores": _series_stats([_score(row) for row in ref_rows]),
        "candidate_scores": _series_stats([_score(row) for row in cand_rows]),
        "matched_score_abs_delta": _series_stats(score_abs),
        "matched_score_relative_error": _series_stats(score_rel),
        "top_score_relative_delta": (top_cand - top_ref) / max(abs(top_ref), 1e-6) if (top_ref or top_cand) else 0.0,
    }


def _aggregate_classifier_stats(matches: list[dict[str, Any]], missed: list[dict[str, Any]], extra: list[dict[str, Any]]) -> dict[str, Any]:
    background_matches = [bool(match["background_match"]) for match in matches]
    top1_matches = [bool(match["top1_match"]) for match in matches]
    top3_matches = [bool(match["top3_exact_match"]) for match in matches]
    non_background_missed = sum(1 for item in missed if _is_non_background(item["reference"]))
    extra_non_background = sum(1 for item in extra if _is_non_background(item["candidate"]))
    return {
        "matched_count": len(matches),
        "background_match_count": sum(background_matches),
        "background_match_rate": sum(background_matches) / max(len(background_matches), 1),
        "background_mismatch_count": sum(1 for value in background_matches if not value),
        "top1_match_count": sum(top1_matches),
        "top1_match_rate": sum(top1_matches) / max(len(top1_matches), 1),
        "top1_mismatch_count": sum(1 for value in top1_matches if not value),
        "top3_exact_match_count": sum(top3_matches),
        "top3_exact_match_rate": sum(top3_matches) / max(len(top3_matches), 1),
        "top3_mismatch_count": sum(1 for value in top3_matches if not value),
        "non_background_missed_count": non_background_missed,
        "extra_non_background_count": extra_non_background,
    }


def _diff_runs(
    baseline: RunResult,
    candidate: RunResult,
    image_paths: list[Path],
    iou_threshold: float,
) -> dict[str, Any]:
    baseline_rows = list(read_jsonl(baseline.classified_path))
    candidate_rows = list(read_jsonl(candidate.classified_path))
    baseline_by_image = _rows_by_image(baseline_rows)
    candidate_by_image = _rows_by_image(candidate_rows)

    all_matches: list[dict[str, Any]] = []
    missed_rows: list[dict[str, Any]] = []
    extra_rows: list[dict[str, Any]] = []
    per_image: list[dict[str, Any]] = []
    overlay_diff: dict[str, Any] = {}

    for image_path in image_paths:
        image_id = image_path.stem
        ref = baseline_by_image.get(image_id, [])
        cand = candidate_by_image.get(image_id, [])
        matches, missed, extra = _match_image_rows(ref, cand, iou_threshold)
        for match in matches:
            match["image_id"] = image_id
        all_matches.extend(matches)
        missed_rows.extend(_flatten_report_row("missed", image_id, item) for item in missed)
        extra_rows.extend(_flatten_report_row("extra", image_id, item) for item in extra)

        bbox_stats = _aggregate_match_stats(matches)
        score_stats = _aggregate_score_stats(matches, ref, cand)
        classifier_stats = _aggregate_classifier_stats(matches, missed, extra)
        image_overlay = _overlay_diff(
            baseline.run_dir / "localization_boxes_raw" / f"{image_id}.png",
            candidate.run_dir / "localization_boxes_raw" / f"{image_id}.png",
            both_empty=not ref and not cand,
        )
        overlay_diff[image_id] = image_overlay
        per_image.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "baseline_proposal_count": len(ref),
                "candidate_proposal_count": len(cand),
                "proposal_count_delta": len(cand) - len(ref),
                "baseline_non_empty": bool(ref),
                "candidate_non_empty": bool(cand),
                "matched_count": len(matches),
                "missed_count": len(missed),
                "extra_count": len(extra),
                "non_background_missed_count": classifier_stats["non_background_missed_count"],
                "extra_non_background_count": classifier_stats["extra_non_background_count"],
                "bbox_min_iou": bbox_stats["min_iou"],
                "bbox_mean_iou": bbox_stats["mean_iou"],
                "bbox_p50_iou": bbox_stats["p50_iou"],
                "bbox_max_center_distance_px": bbox_stats["max_center_distance_px"],
                "bbox_mean_center_distance_px": bbox_stats["mean_center_distance_px"],
                "bbox_min_area_ratio": bbox_stats["min_area_ratio"],
                "bbox_max_area_ratio": bbox_stats["max_area_ratio"],
                "bbox_mean_area_ratio": bbox_stats["mean_area_ratio"],
                "baseline_score_mean": score_stats["baseline_scores"]["mean"],
                "baseline_score_std": score_stats["baseline_scores"]["std"],
                "baseline_score_p50": score_stats["baseline_scores"]["p50"],
                "baseline_score_p90": score_stats["baseline_scores"]["p90"],
                "baseline_score_p99": score_stats["baseline_scores"]["p99"],
                "baseline_score_max": score_stats["baseline_scores"]["max"],
                "candidate_score_mean": score_stats["candidate_scores"]["mean"],
                "candidate_score_std": score_stats["candidate_scores"]["std"],
                "candidate_score_p50": score_stats["candidate_scores"]["p50"],
                "candidate_score_p90": score_stats["candidate_scores"]["p90"],
                "candidate_score_p99": score_stats["candidate_scores"]["p99"],
                "candidate_score_max": score_stats["candidate_scores"]["max"],
                "top_score_relative_delta": score_stats["top_score_relative_delta"],
                "classifier_background_match_rate": classifier_stats["background_match_rate"],
                "classifier_top1_match_rate": classifier_stats["top1_match_rate"],
                "classifier_top3_exact_match_rate": classifier_stats["top3_exact_match_rate"],
                "classifier_background_mismatch_count": classifier_stats["background_mismatch_count"],
                "classifier_top1_mismatch_count": classifier_stats["top1_mismatch_count"],
                "classifier_top3_mismatch_count": classifier_stats["top3_mismatch_count"],
                "localization_overlay_available": bool(image_overlay.get("available")),
                "localization_overlay_changed_pixel_ratio": image_overlay.get("changed_pixel_ratio"),
            }
        )

    all_ref = [row for rows in baseline_by_image.values() for row in rows]
    all_cand = [row for rows in candidate_by_image.values() for row in rows]
    proposal_diff = {
        "baseline_count": len(all_ref),
        "candidate_count": len(all_cand),
        "delta": len(all_cand) - len(all_ref),
        "baseline_empty_images": sum(1 for item in per_image if not item["baseline_non_empty"]),
        "candidate_empty_images": sum(1 for item in per_image if not item["candidate_non_empty"]),
        "per_image": [
            {
                "image_id": item["image_id"],
                "baseline_proposal_count": item["baseline_proposal_count"],
                "candidate_proposal_count": item["candidate_proposal_count"],
                "proposal_count_delta": item["proposal_count_delta"],
                "baseline_non_empty": item["baseline_non_empty"],
                "candidate_non_empty": item["candidate_non_empty"],
            }
            for item in per_image
        ],
    }
    bbox_diff = {
        **_aggregate_match_stats(all_matches),
        "iou_threshold": iou_threshold,
        "worst_matches": sorted(
            [
                {
                    key: value
                    for key, value in match.items()
                    if key not in {"reference", "candidate"}
                }
                for match in all_matches
            ],
            key=lambda item: float(item["iou"]),
        )[:50],
    }
    matched_score_abs = [float(match["score_abs_delta"]) for match in all_matches]
    matched_score_rel = [float(match["score_relative_error"]) for match in all_matches]
    score_diff = {
        "baseline_scores": _series_stats([_score(row) for row in all_ref]),
        "candidate_scores": _series_stats([_score(row) for row in all_cand]),
        "matched_score_abs_delta": _series_stats(matched_score_abs),
        "matched_score_relative_error": _series_stats(matched_score_rel),
        "top_score_relative_delta": _series_stats([float(item["top_score_relative_delta"]) for item in per_image]),
        "per_image": [
            {
                "image_id": item["image_id"],
                "baseline_score_mean": item["baseline_score_mean"],
                "candidate_score_mean": item["candidate_score_mean"],
                "top_score_relative_delta": item["top_score_relative_delta"],
            }
            for item in per_image
        ],
    }
    background_matches = [bool(match["background_match"]) for match in all_matches]
    top1_matches = [bool(match["top1_match"]) for match in all_matches]
    top3_matches = [bool(match["top3_exact_match"]) for match in all_matches]
    classifier_diff = {
        "classification_enabled": any(row.get("classifier_class_name") for row in [*all_ref, *all_cand]),
        "matched_count": len(all_matches),
        "background_match_count": sum(background_matches),
        "background_match_rate": sum(background_matches) / max(len(background_matches), 1),
        "background_mismatch_count": sum(1 for value in background_matches if not value),
        "top1_match_count": sum(top1_matches),
        "top1_match_rate": sum(top1_matches) / max(len(top1_matches), 1),
        "top1_mismatch_count": sum(1 for value in top1_matches if not value),
        "top3_exact_match_count": sum(top3_matches),
        "top3_exact_match_rate": sum(top3_matches) / max(len(top3_matches), 1),
        "top3_mismatch_count": sum(1 for value in top3_matches if not value),
        "non_background_missed_count": sum(1 for row in missed_rows if row["is_background"] is False),
        "extra_non_background_count": sum(1 for row in extra_rows if row["is_background"] is False),
        "missed_count": len(missed_rows),
        "extra_count": len(extra_rows),
        "per_image": [
            {
                "image_id": item["image_id"],
                "background_match_rate": item["classifier_background_match_rate"],
                "top1_match_rate": item["classifier_top1_match_rate"],
                "top3_exact_match_rate": item["classifier_top3_exact_match_rate"],
                "non_background_missed_count": item["non_background_missed_count"],
                "extra_non_background_count": item["extra_non_background_count"],
            }
            for item in per_image
        ],
    }
    return {
        "per_image": per_image,
        "proposal_diff": proposal_diff,
        "bbox_diff": bbox_diff,
        "score_diff": score_diff,
        "classifier_diff": classifier_diff,
        "missed_rows": missed_rows,
        "extra_rows": extra_rows,
        "overlay_diff": overlay_diff,
        "matches": all_matches,
    }


def _copy_overlay_pair(
    baseline: RunResult,
    candidate: RunResult,
    image_id: str,
    dst_dir: Path,
    rank: int,
    label: str,
) -> dict[str, Any]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, Any] = {"image_id": image_id, "group": label}
    sources = {
        "baseline_localization": baseline.run_dir / "localization_boxes_raw" / f"{image_id}.png",
        "candidate_localization": candidate.run_dir / "localization_boxes_raw" / f"{image_id}.png",
        "baseline_boxed": baseline.run_dir / "boxed_overlays" / f"{image_id}.png",
        "candidate_boxed": candidate.run_dir / "boxed_overlays" / f"{image_id}.png",
    }
    for source_key, source in sources.items():
        if not source.exists():
            copied[source_key] = None
            continue
        dst = dst_dir / f"{rank:04d}_{image_id}_{source_key}.png"
        shutil.copy2(source, dst)
        copied[source_key] = str(dst)
    return copied


def _write_overlay_review(
    out_dir: Path,
    baseline: RunResult,
    candidate: RunResult,
    diff: dict[str, Any],
    max_per_group: int,
    seed: int,
    keep_overlays: bool,
) -> dict[str, Any]:
    review_root = out_dir / "overlay_review"
    review_root.mkdir(parents=True, exist_ok=True)
    per_image = list(diff["per_image"])
    missed_ids = [
        str(item["image_id"])
        for item in per_image
        if int(item["non_background_missed_count"]) > 0 or int(item["missed_count"]) > 0
    ][:max_per_group]
    extra_ids = [
        str(item["image_id"])
        for item in per_image
        if int(item["extra_non_background_count"]) > 0 or int(item["extra_count"]) > 0
    ][:max_per_group]
    high_score_ids = [
        str(item["image_id"])
        for item in sorted(
            per_image,
            key=lambda row: max(float(row["baseline_score_max"]), float(row["candidate_score_max"])),
            reverse=True,
        )
    ][:max_per_group]
    rng = random.Random(seed)
    random_ids = [str(item["image_id"]) for item in per_image]
    rng.shuffle(random_ids)
    random_ids = random_ids[:max_per_group]
    groups = {
        "missed": missed_ids,
        "extra": extra_ids,
        "high-score": high_score_ids,
        "random": random_ids,
    }
    records: list[dict[str, Any]] = []
    for group, image_ids in groups.items():
        group_dir = review_root / group
        group_dir.mkdir(parents=True, exist_ok=True)
        for rank, image_id in enumerate(image_ids, start=1):
            record = {"group": group, "image_id": image_id}
            if keep_overlays:
                record.update(_copy_overlay_pair(baseline, candidate, image_id, group_dir, rank, group))
            records.append(record)
    payload = {
        "review_root": str(review_root),
        "groups": groups,
        "keep_overlays": bool(keep_overlays),
        "records": records,
    }
    (review_root / "selection.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def _write_per_image_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["image_id"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json_cell(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def _remove_overlay_dirs(run: RunResult) -> None:
    for child in ("localization_boxes_raw", "boxed_overlays"):
        target = (run.run_dir / child).resolve()
        run_root = run.run_dir.resolve()
        if target.exists() and (target == run_root or run_root in target.parents):
            shutil.rmtree(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate baseline formal profile against fast candidate profile.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--baseline-profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--candidate-profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--image-list", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--keep-overlays", action="store_true")
    parser.add_argument("--classify", action="store_true")
    parser.add_argument(
        "--strict-baseline-profile",
        action="store_true",
        help="Run baseline exactly as --baseline-profile without P3-E speed-backend parity overrides.",
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--overlay-review-max-per-group", type=int, default=20)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--python-exe", default=None, help="Accepted for wrapper compatibility; current process is used.")
    args = parser.parse_args()

    if args.python_exe and Path(args.python_exe).resolve() != Path(sys.executable).resolve():
        print("--python-exe is accepted for compatibility; p4_validate_fast_profile.py runs in the current interpreter.")

    started = time.perf_counter()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths = _resolve_image_list(Path(args.image_list), Path(args.input_dir).resolve())
    memory, memory_meta = load_memory_bank(args.memory_bank)

    baseline = _run_profile(args, "baseline", Path(args.baseline_profile), image_paths, memory)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    candidate = _run_profile(args, "candidate", Path(args.candidate_profile), image_paths, memory)
    diff = _diff_runs(baseline, candidate, image_paths, float(args.iou_threshold))
    overlay_review = _write_overlay_review(
        out_dir,
        baseline,
        candidate,
        diff,
        int(args.overlay_review_max_per_group),
        int(args.random_seed),
        bool(args.keep_overlays),
    )

    _write_per_image_csv(out_dir / "per_image_metrics.csv", diff["per_image"])
    (out_dir / "proposal_diff_vs_baseline.json").write_text(
        json.dumps(diff["proposal_diff"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "bbox_diff_vs_baseline.json").write_text(
        json.dumps(diff["bbox_diff"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "score_diff_vs_baseline.json").write_text(
        json.dumps(diff["score_diff"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "classifier_diff_vs_baseline.json").write_text(
        json.dumps(diff["classifier_diff"], ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    write_jsonl(out_dir / "missed_candidate_report.jsonl", diff["missed_rows"])
    write_jsonl(out_dir / "extra_candidate_report.jsonl", diff["extra_rows"])

    summary = {
        "stage": "p4c_fast_validation_runner",
        "image_list": str(Path(args.image_list).resolve()),
        "image_count": len(image_paths),
        "image_ids": [path.stem for path in image_paths],
        "baseline_profile": str(Path(args.baseline_profile)),
        "candidate_profile": str(Path(args.candidate_profile)),
        "baseline": baseline.summary,
        "candidate": candidate.summary,
        "memory_vectors": int(memory.shape[0]),
        "memory_embedding_dim": int(memory.shape[1]),
        "memory_metadata_keys": sorted(key for key in memory_meta if key != "memory"),
        "proposal": diff["proposal_diff"],
        "bbox": {key: value for key, value in diff["bbox_diff"].items() if key != "worst_matches"},
        "score": {key: value for key, value in diff["score_diff"].items() if key != "per_image"},
        "classifier": diff["classifier_diff"],
        "overlay_diff": diff["overlay_diff"],
        "overlay_review": overlay_review,
        "threshold_status": {
            "proposal_count_equal": diff["proposal_diff"]["delta"] == 0,
            "bbox_min_iou_is_1": float(diff["bbox_diff"]["min_iou"]) == 1.0,
            "classifier_background_100pct": float(diff["classifier_diff"]["background_match_rate"]) == 1.0,
            "classifier_top1_100pct": float(diff["classifier_diff"]["top1_match_rate"]) == 1.0,
            "classifier_top3_100pct": float(diff["classifier_diff"]["top3_exact_match_rate"]) == 1.0,
            "non_background_missed_zero": int(diff["classifier_diff"]["non_background_missed_count"]) == 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "outputs": {
            "validation_summary": str(out_dir / "validation_summary.json"),
            "per_image_metrics": str(out_dir / "per_image_metrics.csv"),
            "proposal_diff": str(out_dir / "proposal_diff_vs_baseline.json"),
            "bbox_diff": str(out_dir / "bbox_diff_vs_baseline.json"),
            "score_diff": str(out_dir / "score_diff_vs_baseline.json"),
            "classifier_diff": str(out_dir / "classifier_diff_vs_baseline.json"),
            "missed_report": str(out_dir / "missed_candidate_report.jsonl"),
            "extra_report": str(out_dir / "extra_candidate_report.jsonl"),
            "overlay_review": str(out_dir / "overlay_review"),
        },
    }
    (out_dir / "validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    if not args.keep_overlays:
        _remove_overlay_dirs(baseline)
        _remove_overlay_dirs(candidate)

    print(
        json.dumps(
            {
                "run_dir": str(out_dir),
                "baseline_proposals": diff["proposal_diff"]["baseline_count"],
                "candidate_proposals": diff["proposal_diff"]["candidate_count"],
                "bbox_min_iou": diff["bbox_diff"]["min_iou"],
                "background_match_rate": diff["classifier_diff"]["background_match_rate"],
                "top1_match_rate": diff["classifier_diff"]["top1_match_rate"],
                "top3_exact_match_rate": diff["classifier_diff"]["top3_exact_match_rate"],
                "non_background_missed_count": diff["classifier_diff"]["non_background_missed_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
