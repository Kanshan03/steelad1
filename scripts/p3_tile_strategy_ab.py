from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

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

FIXED_IMAGE_IDS = "1016,1040,1042,1090,1139,1188,1209"
BACKGROUND_KEYWORDS = ("背景",)


@dataclass(frozen=True)
class StrategySpec:
    strategy_id: str
    label: str
    tile_strategy: str
    tile_512_stride: int | None = None
    tile_768_stride: int | None = None


def _strategy_catalog() -> dict[str, StrategySpec]:
    specs = [
        StrategySpec("A0", "baseline_dual_full", "full_dual_scale"),
        StrategySpec("A1", "only_512_full", "only_512"),
        StrategySpec("A2", "only_768_full", "only_768"),
        StrategySpec("A3", "512_full_768_refine", "refine_512_768"),
        StrategySpec("A4", "gray_prefilter_dual", "gray_prefilter_dual"),
        StrategySpec("A5_448", "512_stride_448", "full_dual_scale", tile_512_stride=448),
        StrategySpec("A5_512", "512_stride_512", "full_dual_scale", tile_512_stride=512),
        StrategySpec("A6_640", "768_stride_640", "full_dual_scale", tile_768_stride=640),
        StrategySpec("A6_768", "768_stride_768", "full_dual_scale", tile_768_stride=768),
    ]
    out: dict[str, StrategySpec] = {}
    for spec in specs:
        out[spec.strategy_id.lower()] = spec
        out[spec.label.lower()] = spec
    return out


def _resolve_strategy_specs(text: str) -> list[StrategySpec]:
    catalog = _strategy_catalog()
    out: list[StrategySpec] = []
    for part in text.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in catalog:
            raise ValueError(f"Unknown strategy: {part}")
        spec = catalog[key]
        if spec not in out:
            out.append(spec)
    if not out:
        raise ValueError("No strategies selected")
    return out


def _resolve_images(input_dir: Path, image_ids: str) -> list[Path]:
    paths: list[Path] = []
    for image_id in [part.strip() for part in image_ids.split(",") if part.strip()]:
        path = input_dir / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path.resolve())
    return paths


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _scale_key(scale: dict[str, Any]) -> str | None:
    name = str(scale.get("name", "")).strip().lower().replace("_", "x")
    tile_wh = scale.get("tile_wh") or []
    tile_w = int(tile_wh[0]) if tile_wh else 0
    if tile_w == 512 or name in {"512", "512x512"}:
        return "512x512"
    if tile_w == 768 or name in {"768", "768x512", "512x768"}:
        return "768x512"
    return None


def _apply_strategy(cfg, spec: StrategySpec) -> None:
    cfg.tiling["strategy"] = spec.tile_strategy
    for scale in cfg.tiling.get("scales", []):
        key = _scale_key(scale)
        if key == "512x512" and spec.tile_512_stride is not None:
            scale["stride_xy"] = [int(spec.tile_512_stride), int(scale["stride_xy"][1])]
        if key == "768x512" and spec.tile_768_stride is not None:
            scale["stride_xy"] = [int(spec.tile_768_stride), int(scale["stride_xy"][1])]


def _candidate_no_save_ms(stage_timing: dict[str, float]) -> float:
    keys = [
        "read_gray_ms",
        "roi_ms",
        "tile_extract_ms",
        "tensor_preprocess_ms",
        "h2d_ms",
        "backbone_ms",
        "embedding_ms",
        "knn_ms",
        "map_interpolate_ms",
        "map_merge_ms",
        "aux_photometric_ms",
        "aux_small_contrast_ms",
        "threshold_ms",
        "cc_ms",
        "nms_ms",
        "dark_blob_ms",
    ]
    return float(sum(float(stage_timing.get(key, 0.0)) for key in keys))


def _proposal_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not row.get("empty") and row.get("bbox_xyxy")]


def _score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _bbox_area(bbox: list[int]) -> int:
    return max(0, int(bbox[2]) - int(bbox[0])) * max(0, int(bbox[3]) - int(bbox[1]))


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    return 0.5 * (float(bbox[0]) + float(bbox[2])), 0.5 * (float(bbox[1]) + float(bbox[3]))


def _is_background(row: dict[str, Any]) -> bool:
    class_name = str(row.get("classifier_class_name") or "")
    return any(keyword in class_name for keyword in BACKGROUND_KEYWORDS)


def _top3(row: dict[str, Any]) -> list[str]:
    top_k = row.get("classifier_top_k") or []
    return [str(item.get("class_name")) for item in top_k[:3] if isinstance(item, dict)]


def _match_rows(reference: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[int]]:
    used: set[int] = set()
    matches: list[dict[str, Any]] = []
    for ref_index, ref in enumerate(reference):
        ref_bbox = [int(value) for value in ref["bbox_xyxy"]]
        best_iou = -1.0
        best_index = None
        for cand_index, cand in enumerate(candidate):
            if cand_index in used:
                continue
            cand_bbox = [int(value) for value in cand["bbox_xyxy"]]
            iou = bbox_iou(ref_bbox, cand_bbox)
            if iou > best_iou:
                best_iou = iou
                best_index = cand_index
        if best_index is None:
            matches.append({"reference_index": ref_index, "candidate_index": None, "iou": 0.0})
            continue
        used.add(best_index)
        cand = candidate[best_index]
        cand_bbox = [int(value) for value in cand["bbox_xyxy"]]
        ref_cx, ref_cy = _bbox_center(ref_bbox)
        cand_cx, cand_cy = _bbox_center(cand_bbox)
        area_ratio = _bbox_area(cand_bbox) / max(_bbox_area(ref_bbox), 1)
        ref_score = _score(ref)
        cand_score = _score(cand)
        matches.append(
            {
                "reference_index": ref_index,
                "candidate_index": best_index,
                "iou": float(best_iou),
                "reference_proposal_id": ref.get("proposal_id"),
                "candidate_proposal_id": cand.get("proposal_id"),
                "reference_bbox": ref_bbox,
                "candidate_bbox": cand_bbox,
                "reference_score": ref_score,
                "candidate_score": cand_score,
                "score_abs_delta": abs(ref_score - cand_score),
                "score_relative_error": abs(ref_score - cand_score) / max(abs(ref_score), 1e-6),
                "center_distance_px": math.hypot(ref_cx - cand_cx, ref_cy - cand_cy),
                "area_ratio": float(area_ratio),
                "reference_class": ref.get("classifier_class_name"),
                "candidate_class": cand.get("classifier_class_name"),
                "top1_match": ref.get("classifier_class_name") == cand.get("classifier_class_name"),
                "top3_exact_match": _top3(ref) == _top3(cand),
                "background_match": _is_background(ref) == _is_background(cand),
            }
        )
    return matches, used


def _rows_by_image(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _proposal_rows(rows):
        image_id = str(row.get("image_id") or Path(str(row.get("image_path"))).stem)
        grouped.setdefault(image_id, []).append(row)
    return grouped


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float32), q))


def _diff_manifests(reference_path: Path, candidate_path: Path, iou_threshold: float) -> dict[str, Any]:
    reference_rows = list(read_jsonl(reference_path))
    candidate_rows = list(read_jsonl(candidate_path))
    ref_by_image = _rows_by_image(reference_rows)
    cand_by_image = _rows_by_image(candidate_rows)
    all_image_ids = sorted(set(ref_by_image) | set(cand_by_image))

    all_matches: list[dict[str, Any]] = []
    missed: list[dict[str, Any]] = []
    extra_total = 0
    per_image: list[dict[str, Any]] = []
    for image_id in all_image_ids:
        ref = ref_by_image.get(image_id, [])
        cand = cand_by_image.get(image_id, [])
        matches, used = _match_rows(ref, cand)
        all_matches.extend({**match, "image_id": image_id} for match in matches)
        extra_count = max(0, len(cand) - len(used))
        extra_total += extra_count
        for match in matches:
            if match["candidate_index"] is not None and float(match["iou"]) >= iou_threshold:
                continue
            ref_row = ref[int(match["reference_index"])]
            bbox = [int(value) for value in ref_row["bbox_xyxy"]]
            missed.append(
                {
                    "image_id": image_id,
                    "proposal_id": ref_row.get("proposal_id"),
                    "bbox_xyxy": bbox,
                    "score": _score(ref_row),
                    "score_peak": ref_row.get("score_peak"),
                    "score_mean": ref_row.get("score_mean"),
                    "classifier_class_name": ref_row.get("classifier_class_name"),
                    "classifier_confidence": ref_row.get("classifier_confidence"),
                    "is_background": _is_background(ref_row),
                    "area_px": _bbox_area(bbox),
                    "matched_iou": float(match["iou"]),
                    "severity": "key_non_background_missed"
                    if not _is_background(ref_row)
                    else "background_reference_missed",
                }
            )
        per_image.append(
            {
                "image_id": image_id,
                "reference_count": len(ref),
                "candidate_count": len(cand),
                "delta": len(cand) - len(ref),
                "matched_at_iou": sum(
                    1
                    for match in matches
                    if match["candidate_index"] is not None and float(match["iou"]) >= iou_threshold
                ),
                "missed_count": sum(
                    1
                    for match in matches
                    if match["candidate_index"] is None or float(match["iou"]) < iou_threshold
                ),
                "extra_count": extra_count,
            }
        )

    matched = [match for match in all_matches if match.get("candidate_index") is not None]
    matched_iou = [float(match["iou"]) for match in matched]
    score_abs = [float(match["score_abs_delta"]) for match in matched]
    score_rel = [float(match["score_relative_error"]) for match in matched]
    center_dist = [float(match["center_distance_px"]) for match in matched]
    area_ratios = [float(match["area_ratio"]) for match in matched]
    background_matches = [bool(match["background_match"]) for match in matched]
    top1_matches = [bool(match["top1_match"]) for match in matched]
    top3_matches = [bool(match["top3_exact_match"]) for match in matched]

    ref_count = sum(len(rows) for rows in ref_by_image.values())
    cand_count = sum(len(rows) for rows in cand_by_image.values())
    return {
        "reference_manifest": str(reference_path),
        "candidate_manifest": str(candidate_path),
        "iou_threshold": iou_threshold,
        "proposal": {
            "reference_count": ref_count,
            "candidate_count": cand_count,
            "delta": cand_count - ref_count,
            "matched_count": len(matched),
            "missed_count": len(missed),
            "extra_count": extra_total,
            "per_image": per_image,
        },
        "bbox": {
            "min_iou": min(matched_iou) if matched_iou else 0.0,
            "mean_iou": _mean(matched_iou),
            "p50_iou": _quantile(matched_iou, 0.50),
            "max_center_distance_px": max(center_dist) if center_dist else 0.0,
            "mean_center_distance_px": _mean(center_dist),
            "min_area_ratio": min(area_ratios) if area_ratios else 0.0,
            "max_area_ratio": max(area_ratios) if area_ratios else 0.0,
        },
        "score": {
            "mean_abs_delta": _mean(score_abs),
            "p90_abs_delta": _quantile(score_abs, 0.90),
            "p99_abs_delta": _quantile(score_abs, 0.99),
            "max_abs_delta": max(score_abs) if score_abs else 0.0,
            "mean_relative_error": _mean(score_rel),
            "max_relative_error": max(score_rel) if score_rel else 0.0,
        },
        "classifier": {
            "matched_count": len(matched),
            "background_match_rate": sum(background_matches) / max(len(background_matches), 1),
            "top1_match_rate": sum(top1_matches) / max(len(top1_matches), 1),
            "top3_exact_match_rate": sum(top3_matches) / max(len(top3_matches), 1),
            "background_mismatch_count": sum(1 for value in background_matches if not value),
            "top1_mismatch_count": sum(1 for value in top1_matches if not value),
        },
        "missed": missed,
        "matches": all_matches,
    }


def _copy_tree_files(src_dir: Path, dst_dir: Path, pattern: str = "*.png") -> int:
    if not src_dir.exists():
        return 0
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for src in sorted(src_dir.glob(pattern)):
        shutil.copy2(src, dst_dir / src.name)
        count += 1
    return count


def _write_overlay_review(run_dir: Path, strategy_runs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    review_root = run_dir / "per_strategy_key_overlay"
    review_records = []
    for run_key, record in sorted(strategy_runs.items()):
        strategy_dir = Path(record["run_dir"])
        dst = review_root / run_key
        raw_count = _copy_tree_files(strategy_dir / "localization_boxes_raw", dst / "localization_boxes_raw")
        boxed_count = _copy_tree_files(strategy_dir / "boxed_overlays", dst / "boxed_overlays")
        heatmap_count = _copy_tree_files(strategy_dir / "heatmaps", dst / "heatmaps")
        review_records.append(
            {
                "run_key": run_key,
                "strategy": record["strategy"],
                "backend": record["backend"],
                "raw_overlay_count": raw_count,
                "boxed_overlay_count": boxed_count,
                "heatmap_count": heatmap_count,
                "review_dir": str(dst),
            }
        )
    payload = {
        "review_root": str(review_root),
        "records": review_records,
        "notes": [
            "Review localization_boxes_raw for missed candidate localization.",
            "Review boxed_overlays for classifier background/non-background changes.",
        ],
    }
    (run_dir / "key_overlay_review.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _load_classifier_cfg(cfg, classifier_config: Path) -> dict[str, Any]:
    classifier_cfg = dict(cfg.classifier_bridge)
    classifier_cfg.update(load_yaml_dict(classifier_config))
    return classifier_cfg


def _run_strategy(
    args: argparse.Namespace,
    spec: StrategySpec,
    backend: str,
    image_paths: list[Path],
    memory: torch.Tensor,
    run_dir: Path,
) -> dict[str, Any]:
    cfg = load_config(Path(args.config), Path(args.profile))
    cfg.runtime["feature_backend"] = backend
    cfg.runtime["trt_512_engine"] = args.trt_512_engine
    cfg.runtime["trt_768_engine"] = args.trt_768_engine
    cfg.runtime["trt_fallback_on_error"] = bool(args.allow_trt_fallback)
    cfg.runtime["mode"] = "review"
    _apply_strategy(cfg, spec)

    key = f"{backend}_{spec.strategy_id}_{spec.label}"
    out_dir = run_dir / "strategies" / key
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    if args.warmup > 0:
        for _ in range(args.warmup):
            engine.infer_image_map(image_paths[0])
            _sync()

    rows: list[dict[str, Any]] = []
    crop_images: dict[str, np.ndarray] = {}
    per_image: list[dict[str, Any]] = []
    stage_total = normalize_stage_timing_ms(None)
    infer_started = time.perf_counter()
    for image_path in image_paths:
        image_started = time.perf_counter()
        image_rows, timing = infer_one_image(
            cfg,
            engine,
            image_path,
            out_dir,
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
                "proposal_count": sum(1 for row in image_rows if not row.get("empty")),
                "infer_seconds": elapsed,
                "stage_timing_ms": timing,
                "tile_stats": engine.last_tile_stats,
            }
        )
    infer_seconds = time.perf_counter() - infer_started

    proposals_path = out_dir / "proposals.jsonl"
    write_jsonl(proposals_path, rows)

    classifier_started = time.perf_counter()
    classified_path = out_dir / "classified_proposals.jsonl"
    classifier_stats = classify_proposals_with_external_classifier(
        proposals_path,
        classified_path,
        _load_classifier_cfg(cfg, Path(args.classifier_config)),
        crop_images=crop_images,
    )
    classifier_seconds = time.perf_counter() - classifier_started

    draw_manifest_boxes(
        classified_path,
        out_dir / "boxed_overlays",
        include_background=True,
        use_expanded_bbox=True,
        clip_to_roi=True,
        draw_roi=True,
    )
    draw_manifest_boxes(
        proposals_path,
        out_dir / "localization_boxes_raw",
        include_background=True,
        use_expanded_bbox=False,
        clip_to_roi=True,
        draw_roi=True,
    )

    proposal_count = sum(item["proposal_count"] for item in per_image)
    image_count = len(image_paths)
    stage_mean = divide_stage_timing_ms(stage_total, image_count)
    selected_tiles = [
        int((item.get("tile_stats") or {}).get("total_selected_tiles") or 0)
        for item in per_image
    ]
    available_tiles = [
        int((item.get("tile_stats") or {}).get("total_available_tiles") or 0)
        for item in per_image
    ]
    summary = {
        "run_key": key,
        "strategy_id": spec.strategy_id,
        "strategy": spec.label,
        "backend": backend,
        "run_dir": str(out_dir),
        "proposal_count": proposal_count,
        "image_count": image_count,
        "infer_seconds": infer_seconds,
        "infer_seconds_per_image": infer_seconds / max(image_count, 1),
        "classifier_seconds": classifier_seconds,
        "candidate_no_save_stage_ms_mean": _candidate_no_save_ms(stage_mean),
        "stage_timing_ms_mean": stage_mean,
        "mean_selected_tiles": _mean([float(value) for value in selected_tiles]),
        "mean_available_tiles": _mean([float(value) for value in available_tiles]),
        "tile_reduction_ratio": 1.0 - (_mean([float(value) for value in selected_tiles]) / max(_mean([float(value) for value in available_tiles]), 1.0)),
        "per_image": per_image,
        "classifier_stats": classifier_stats,
        "outputs": {
            "proposals": str(proposals_path),
            "classified_proposals": str(classified_path),
            "boxed_overlays_dir": str(out_dir / "boxed_overlays"),
            "localization_overlays_dir": str(out_dir / "localization_boxes_raw"),
        },
    }
    (out_dir / "strategy_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_summary_csv(run_dir: Path, records: list[dict[str, Any]], diffs: dict[str, dict[str, Any]]) -> Path:
    path = run_dir / "tile_strategy_ab_summary.csv"
    fieldnames = [
        "run_key",
        "backend",
        "strategy_id",
        "strategy",
        "proposal_count",
        "proposal_delta_vs_trt_a0",
        "missed_count",
        "extra_count",
        "min_bbox_iou",
        "max_score_relative_error",
        "background_match_rate",
        "top1_match_rate",
        "infer_seconds_per_image",
        "candidate_no_save_stage_ms_mean",
        "mean_selected_tiles",
        "mean_available_tiles",
        "tile_reduction_ratio",
        "run_dir",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            diff = diffs.get(record["run_key"], {})
            writer.writerow(
                {
                    "run_key": record["run_key"],
                    "backend": record["backend"],
                    "strategy_id": record["strategy_id"],
                    "strategy": record["strategy"],
                    "proposal_count": record["proposal_count"],
                    "proposal_delta_vs_trt_a0": diff.get("proposal", {}).get("delta", 0),
                    "missed_count": diff.get("proposal", {}).get("missed_count", 0),
                    "extra_count": diff.get("proposal", {}).get("extra_count", 0),
                    "min_bbox_iou": diff.get("bbox", {}).get("min_iou", 1.0),
                    "max_score_relative_error": diff.get("score", {}).get("max_relative_error", 0.0),
                    "background_match_rate": diff.get("classifier", {}).get("background_match_rate", 1.0),
                    "top1_match_rate": diff.get("classifier", {}).get("top1_match_rate", 1.0),
                    "infer_seconds_per_image": record["infer_seconds_per_image"],
                    "candidate_no_save_stage_ms_mean": record["candidate_no_save_stage_ms_mean"],
                    "mean_selected_tiles": record["mean_selected_tiles"],
                    "mean_available_tiles": record["mean_available_tiles"],
                    "tile_reduction_ratio": record["tile_reduction_ratio"],
                    "run_dir": record["run_dir"],
                }
            )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P3-C tile strategy A/B on the fixed validation images.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--image-ids", default=FIXED_IMAGE_IDS)
    parser.add_argument(
        "--strategies",
        default="A0,A1,A2,A3,A4,A5_448,A5_512,A6_640,A6_768",
    )
    parser.add_argument("--main-backend", choices=["tensorrt", "pytorch"], default="tensorrt")
    parser.add_argument("--include-pytorch-baseline", action="store_true")
    parser.add_argument("--trt-512-engine", default="artifacts/trt/steelad_embed_512_fp16.engine")
    parser.add_argument("--trt-768-engine", default="artifacts/trt/steelad_embed_768_fp16.engine")
    parser.add_argument("--allow-trt-fallback", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--out-dir", default="runs/p3c_tile_strategy_ab")
    args = parser.parse_args()

    image_paths = _resolve_images(Path(args.input_dir).resolve(), args.image_ids)
    specs = _resolve_strategy_specs(args.strategies)
    run_dir = Path(args.out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    memory, memory_meta = load_memory_bank(args.memory_bank)

    records: list[dict[str, Any]] = []
    strategy_runs: dict[str, dict[str, Any]] = {}
    if args.include_pytorch_baseline:
        pytorch_record = _run_strategy(args, _strategy_catalog()["a0"], "pytorch", image_paths, memory, run_dir)
        records.append(pytorch_record)
        strategy_runs[pytorch_record["run_key"]] = pytorch_record

    for spec in specs:
        record = _run_strategy(args, spec, args.main_backend, image_paths, memory, run_dir)
        records.append(record)
        strategy_runs[record["run_key"]] = record

    reference_key = f"{args.main_backend}_A0_baseline_dual_full"
    if reference_key not in strategy_runs:
        raise RuntimeError(f"A0 baseline for main backend is required, missing {reference_key}")
    reference_manifest = Path(strategy_runs[reference_key]["outputs"]["classified_proposals"])

    diffs: dict[str, dict[str, Any]] = {}
    missed_rows: list[dict[str, Any]] = []
    for key, record in strategy_runs.items():
        candidate_manifest = Path(record["outputs"]["classified_proposals"])
        diff = _diff_manifests(reference_manifest, candidate_manifest, args.iou_threshold)
        diffs[key] = diff
        for missed in diff["missed"]:
            missed_rows.append(
                {
                    "run_key": key,
                    "backend": record["backend"],
                    "strategy": record["strategy"],
                    **missed,
                }
            )

    proposal_diff = {key: value["proposal"] for key, value in diffs.items()}
    bbox_diff = {key: value["bbox"] for key, value in diffs.items()}
    score_diff = {key: value["score"] for key, value in diffs.items()}
    classifier_diff = {key: value["classifier"] for key, value in diffs.items()}

    (run_dir / "proposal_diff_vs_baseline.json").write_text(
        json.dumps(proposal_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "bbox_diff_vs_baseline.json").write_text(
        json.dumps(bbox_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "score_diff_vs_baseline.json").write_text(
        json.dumps(score_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "classifier_diff_vs_baseline.json").write_text(
        json.dumps(classifier_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_jsonl(run_dir / "missed_candidate_report.jsonl", missed_rows)
    overlay_review = _write_overlay_review(run_dir, strategy_runs)
    summary_csv = _write_summary_csv(run_dir, records, diffs)

    full_report = {
        "stage": "p3c_tile_strategy_ab",
        "image_ids": [path.stem for path in image_paths],
        "main_backend": args.main_backend,
        "include_pytorch_baseline": bool(args.include_pytorch_baseline),
        "reference_key": reference_key,
        "memory_vectors": int(memory.shape[0]),
        "memory_metadata_keys": sorted(key for key in memory_meta if key != "memory"),
        "summary_csv": str(summary_csv),
        "overlay_review": overlay_review,
        "records": records,
        "diffs": diffs,
    }
    (run_dir / "tile_strategy_ab_report.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"summary_csv": str(summary_csv), "run_dir": str(run_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
