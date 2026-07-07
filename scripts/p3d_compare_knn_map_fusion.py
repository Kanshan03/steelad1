from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from p3_tile_strategy_ab import (
    _candidate_no_save_ms,
    _copy_tree_files,
    _diff_manifests,
    _load_classifier_cfg,
)

from steelad.config import load_config
from steelad.eval.report import draw_manifest_boxes
from steelad.infer.classify_adapter import classify_proposals_with_external_classifier
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.utils.jsonl import write_jsonl
from steelad.utils.profiling import (
    divide_stage_timing_ms,
    merge_stage_timings_ms,
    normalize_stage_timing_ms,
)

FIXED_IMAGE_IDS = "1016,1040,1042,1090,1139,1188,1209"


@dataclass(frozen=True)
class VariantSpec:
    key: str
    label: str
    knn_backend: str
    map_rebuild_backend: str
    query_block: int | None = None
    memory_block: int | None = None


def _resolve_images(input_dir: Path, image_ids: str) -> list[Path]:
    paths: list[Path] = []
    for image_id in [part.strip() for part in image_ids.split(",") if part.strip()]:
        path = input_dir / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path.resolve())
    if not paths:
        raise ValueError("No images selected")
    return paths


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _remove_child(run_dir: Path, child: str) -> None:
    target = (run_dir / child).resolve()
    if not target.exists():
        return
    run_root = run_dir.resolve()
    if run_root not in target.parents and target != run_root:
        raise RuntimeError(f"Refusing to remove path outside run dir: {target}")
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()


def _cfg_for_variant(args: argparse.Namespace, spec: VariantSpec):
    cfg = load_config(Path(args.config), Path(args.profile))
    cfg.runtime["mode"] = "review"
    cfg.runtime["feature_backend"] = args.feature_backend
    cfg.runtime["trt_512_engine"] = args.trt_512_engine
    cfg.runtime["trt_768_engine"] = args.trt_768_engine
    cfg.runtime["trt_fallback_on_error"] = bool(args.allow_trt_fallback)
    cfg.tiling["strategy"] = "full_dual_scale"

    knn_cfg = cfg.patchcore.setdefault("knn", {})
    knn_cfg["backend"] = spec.knn_backend
    knn_cfg["fallback_backend"] = "normalized_gemm"
    knn_cfg["fallback_on_error"] = True
    if spec.query_block is not None:
        knn_cfg["query_block"] = int(spec.query_block)
    else:
        knn_cfg.pop("query_block", None)
    if spec.memory_block is not None:
        knn_cfg["memory_block"] = int(spec.memory_block)
    else:
        knn_cfg.pop("memory_block", None)

    anomaly_cfg = cfg.patchcore.setdefault("anomaly_map", {})
    anomaly_cfg["rebuild_backend"] = spec.map_rebuild_backend
    anomaly_cfg["fallback_on_error"] = True
    return cfg


def _run_variant(
    args: argparse.Namespace,
    spec: VariantSpec,
    image_paths: list[Path],
    memory: torch.Tensor,
    run_root: Path,
) -> dict[str, Any]:
    cfg = _cfg_for_variant(args, spec)
    out_dir = run_root / spec.key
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
    started = time.perf_counter()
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
    infer_seconds = time.perf_counter() - started

    proposals_path = out_dir / "proposals.jsonl"
    write_jsonl(proposals_path, rows)
    classified_path = out_dir / "classified_proposals.jsonl"
    classifier_stats = classify_proposals_with_external_classifier(
        proposals_path,
        classified_path,
        _load_classifier_cfg(cfg, Path(args.classifier_config)),
        crop_images=crop_images,
    )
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

    if not args.keep_extra_outputs:
        for child in ["masks", "overlays", "logs", "demo_logs"]:
            _remove_child(out_dir, child)

    image_count = len(image_paths)
    stage_mean = divide_stage_timing_ms(stage_total, image_count)
    summary = {
        "key": spec.key,
        "label": spec.label,
        "run_dir": str(out_dir),
        "feature_backend": args.feature_backend,
        "tile_strategy": cfg.tiling.get("strategy", "full_dual_scale"),
        "knn_backend": spec.knn_backend,
        "knn_query_block": spec.query_block,
        "knn_memory_block": spec.memory_block,
        "map_rebuild_backend": spec.map_rebuild_backend,
        "image_count": image_count,
        "proposal_count": sum(item["proposal_count"] for item in per_image),
        "infer_seconds": infer_seconds,
        "infer_seconds_per_image": infer_seconds / max(image_count, 1),
        "candidate_no_save_stage_ms_mean": _candidate_no_save_ms(stage_mean),
        "stage_timing_ms_mean": stage_mean,
        "per_image": per_image,
        "classifier_stats": classifier_stats,
        "outputs": {
            "proposals": str(proposals_path),
            "classified_proposals": str(classified_path),
            "boxed_overlays_dir": str(out_dir / "boxed_overlays"),
            "localization_overlays_dir": str(out_dir / "localization_boxes_raw"),
        },
    }
    (out_dir / "variant_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _write_overlay_review(out_dir: Path, variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    review_root = out_dir / "overlay_review"
    records = []
    for key, summary in sorted(variants.items()):
        src = Path(summary["run_dir"])
        dst = review_root / key
        raw_count = _copy_tree_files(src / "localization_boxes_raw", dst / "localization_boxes_raw")
        boxed_count = _copy_tree_files(src / "boxed_overlays", dst / "boxed_overlays")
        heatmap_count = _copy_tree_files(src / "heatmaps", dst / "heatmaps")
        records.append(
            {
                "variant": key,
                "raw_overlay_count": raw_count,
                "boxed_overlay_count": boxed_count,
                "heatmap_count": heatmap_count,
                "review_dir": str(dst),
            }
        )
    payload = {
        "review_root": str(review_root),
        "records": records,
        "notes": [
            "Compare baseline and candidate localization_boxes_raw for missed candidate localization.",
            "Compare boxed_overlays for classifier background/non-background changes.",
        ],
    }
    (out_dir / "key_overlay_review.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _run_knn_fallback_test(args: argparse.Namespace, image_path: Path, memory: torch.Tensor) -> dict[str, Any]:
    spec = VariantSpec(
        key="fallback_probe",
        label="invalid_knn_backend_falls_back",
        knn_backend="__invalid_knn_backend__",
        map_rebuild_backend="cpu_scipy",
    )
    cfg = _cfg_for_variant(args, spec)
    cfg.runtime["feature_backend"] = "pytorch"
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    try:
        engine.infer_image_map(image_path)
        return {
            "ok": True,
            "fallback_backend": "normalized_gemm",
            "knn_fallback_count": int(engine.knn_fallback_count),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P3-D KNN/anomaly map fusion comparison.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--image-ids", default=FIXED_IMAGE_IDS)
    parser.add_argument("--feature-backend", choices=["pytorch", "tensorrt"], default="tensorrt")
    parser.add_argument("--trt-512-engine", default="artifacts/trt/steelad_embed_512_fp16.engine")
    parser.add_argument("--trt-768-engine", default="artifacts/trt/steelad_embed_768_fp16.engine")
    parser.add_argument("--allow-trt-fallback", action="store_true")
    parser.add_argument("--candidate-knn-backend", default="fp16_gemm_stream_top1")
    parser.add_argument("--candidate-query-block", type=int, default=8192)
    parser.add_argument("--candidate-memory-block", type=int, default=2048)
    parser.add_argument("--candidate-map-backend", choices=["cpu_scipy", "gpu_fused"], default="gpu_fused")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--keep-extra-outputs", action="store_true")
    parser.add_argument("--out-dir", default="runs/p3d_knn_map_fusion")
    args = parser.parse_args()

    image_paths = _resolve_images(Path(args.input_dir).resolve(), args.image_ids)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    memory, memory_meta = load_memory_bank(args.memory_bank)

    baseline_spec = VariantSpec(
        key="baseline",
        label="normalized_gemm_cpu_scipy",
        knn_backend="normalized_gemm",
        map_rebuild_backend="cpu_scipy",
    )
    candidate_spec = VariantSpec(
        key="candidate",
        label="stream_top1_gpu_fused_map",
        knn_backend=args.candidate_knn_backend,
        map_rebuild_backend=args.candidate_map_backend,
        query_block=args.candidate_query_block,
        memory_block=args.candidate_memory_block,
    )
    baseline = _run_variant(args, baseline_spec, image_paths, memory, out_dir)
    candidate = _run_variant(args, candidate_spec, image_paths, memory, out_dir)

    diff = _diff_manifests(
        Path(baseline["outputs"]["classified_proposals"]),
        Path(candidate["outputs"]["classified_proposals"]),
        args.iou_threshold,
    )
    proposal_diff = diff["proposal"]
    bbox_diff = diff["bbox"]
    score_diff = diff["score"]
    classifier_diff = diff["classifier"]
    non_background_missed = [
        item for item in diff["missed"] if item.get("severity") == "key_non_background_missed"
    ]
    overlay_review = _write_overlay_review(out_dir, {"baseline": baseline, "candidate": candidate})
    fallback_test = _run_knn_fallback_test(args, image_paths[0], memory)

    (out_dir / "proposal_diff_vs_baseline.json").write_text(
        json.dumps(proposal_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "bbox_diff_vs_baseline.json").write_text(
        json.dumps(bbox_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "score_diff_vs_baseline.json").write_text(
        json.dumps(score_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "classifier_diff_vs_baseline.json").write_text(
        json.dumps(classifier_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_jsonl(out_dir / "missed_candidate_report.jsonl", diff["missed"])
    (out_dir / "fallback_test.json").write_text(
        json.dumps(fallback_test, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    threshold_status = {
        "ok": abs(int(proposal_diff["delta"])) <= 1 and len(non_background_missed) == 0,
        "proposal_delta_le_1": abs(int(proposal_diff["delta"])) <= 1,
        "non_background_missed_count": len(non_background_missed),
        "knn_fallback_test_ok": bool(fallback_test.get("ok")) and int(fallback_test.get("knn_fallback_count", 0)) > 0,
    }
    report = {
        "stage": "p3d_knn_map_fusion",
        "image_ids": [path.stem for path in image_paths],
        "memory_vectors": int(memory.shape[0]),
        "memory_metadata_keys": sorted(key for key in memory_meta if key != "memory"),
        "baseline": baseline,
        "candidate": candidate,
        "diff": diff,
        "overlay_review": overlay_review,
        "fallback_test": fallback_test,
        "threshold_status": threshold_status,
    }
    (out_dir / "p3d_knn_map_fusion_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(threshold_status, ensure_ascii=False, indent=2))
    print(f"P3-D output: {out_dir}")
    if not threshold_status["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
