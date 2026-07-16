from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from steelad.utils.profiling import (
    divide_stage_timing_ms,
    merge_stage_timings_ms,
    normalize_stage_timing_ms,
)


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


def _resolve_images(input_dir: Path, image_ids: list[str], image_paths: list[str]) -> list[Path]:
    paths: list[Path] = []
    for image_id in image_ids:
        path = input_dir / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(f"Image id not found: {image_id} -> {path}")
        paths.append(path.resolve())
    for image_path in image_paths:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image path not found: {image_path}")
        paths.append(path.resolve())

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    if not unique:
        raise ValueError("No images specified. Use --image-id or --image.")
    return unique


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
    parser = argparse.ArgumentParser(description="Quiet batch SteelAD demo runner.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument("--image-id", action="append", default=[])
    parser.add_argument("--image", action="append", default=[])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--keep-extra-outputs", action="store_true")
    parser.add_argument("--hide-timing", action="store_true")
    parser.add_argument("--show-key-timing", action="store_true")
    parser.add_argument("--runtime-mode", choices=["review", "online"], default=None)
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
    args = parser.parse_args()

    script_started = time.perf_counter()
    input_dir = Path(args.input_dir).resolve()
    image_paths = _resolve_images(input_dir, args.image_id, args.image)
    image_ids = [path.stem for path in image_paths]
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    def done_line(label: str, seconds: float | None = None, extra: str | None = None) -> None:
        suffix = ""
        show_seconds = (not args.hide_timing) or (args.show_key_timing and label in {"候选推理", "缺陷分类"})
        if seconds is not None and show_seconds:
            suffix += f": {seconds:.3f}s"
        if extra:
            suffix += f", {extra}" if suffix else f": {extra}"
        print(f"[{label}] 完成{suffix}")

    print("[初始化] 加载运行环境和模型...")
    load_started = time.perf_counter()
    import torch

    from steelad.config import load_config, load_yaml_dict
    from steelad.eval.report import draw_manifest_boxes
    from steelad.infer.classify_adapter import classify_proposals_with_external_classifier
    from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
    from steelad.patchcore.memory_bank import load_memory_bank
    from steelad.utils.jsonl import write_jsonl
    from steelad.utils.metadata import file_sha256, write_run_metadata

    cfg = load_config(Path(args.config), Path(args.profile))
    if args.runtime_mode is not None:
        cfg.runtime["mode"] = args.runtime_mode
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
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_seconds = time.perf_counter() - load_started
    done_line("初始化", load_seconds)

    if args.warmup > 0:
        print(f"[预热] {args.warmup} 次...")
        warm_started = time.perf_counter()
        for _ in range(args.warmup):
            engine.infer_image_map(image_paths[0])
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warm_started
        done_line("预热", warmup_seconds)
    else:
        warmup_seconds = 0.0

    print(f"[候选推理] 批量推理 {len(image_paths)} 张图并生成 heatmap/crops/json...")
    infer_started = time.perf_counter()
    rows: list[dict] = []
    per_image: list[dict] = []
    crop_images = {}
    candidate_stage_total = normalize_stage_timing_ms(None)
    for index, image_path in enumerate(image_paths, start=1):
        image_started = time.perf_counter()
        image_rows, image_stage_timing = infer_one_image(
            cfg,
            engine,
            image_path,
            out_dir,
            profile_timing=True,
            profile_sync=False,
            return_timing=True,
            crop_images=crop_images,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        image_seconds = time.perf_counter() - image_started
        image_proposals = sum(1 for row in image_rows if not row.get("empty"))
        rows.extend(image_rows)
        candidate_stage_total = merge_stage_timings_ms(candidate_stage_total, image_stage_timing)
        per_image.append(
            {
                "image_id": image_path.stem,
                "image": str(image_path),
                "proposal_count": image_proposals,
                "infer_seconds": round(image_seconds, 3),
                "candidate_kernel_seconds": image_stage_timing["candidate_kernel_ms"] / 1000.0,
                "candidate_online_seconds": image_stage_timing["candidate_online_ms"] / 1000.0,
                "materialize_crop_images_seconds": image_stage_timing[
                    "materialize_crop_images_ms"
                ]
                / 1000.0,
                "stage_timing_ms": image_stage_timing,
                "tile_stats": engine.last_tile_stats,
            }
        )
        if not args.hide_timing:
            print(f"  {index}/{len(image_paths)} {image_path.name}: {image_seconds:.3f}s, proposals={image_proposals}")

    manifest_path = out_dir / "proposals.jsonl"
    commit_started = time.perf_counter()
    write_jsonl(manifest_path, rows)
    commit_json_seconds = time.perf_counter() - commit_started
    infer_seconds = time.perf_counter() - infer_started
    proposal_count = sum(item["proposal_count"] for item in per_image)
    backend_observability = engine.backend_observability(speed_sensitive=False)
    done_line("候选推理", infer_seconds, f"images={len(image_paths)}, proposals={proposal_count}")

    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "demo_batch_images",
            "images": [str(path) for path in image_paths],
            "out_dir": str(out_dir),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_hash": file_sha256(args.checkpoint),
            "memory_bank": str(Path(args.memory_bank).resolve()),
            "memory_bank_hash": file_sha256(args.memory_bank),
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata_keys": sorted(k for k in memory_meta if k != "memory"),
            "image_count": len(image_paths),
            "proposal_rows": len(rows),
            **backend_observability,
        },
    )

    print("[缺陷分类] 批量分类所有候选 crop...")
    classifier_started = time.perf_counter()
    classified_manifest_path = out_dir / "classified_proposals.jsonl"
    classifier_cfg = dict(cfg.classifier_bridge)
    classifier_cfg.update(load_yaml_dict(Path(args.classifier_config)))
    classifier_stats = classify_proposals_with_external_classifier(
        manifest_path,
        classified_manifest_path,
        classifier_cfg,
        crop_images=crop_images,
    )
    classifier_seconds = time.perf_counter() - classifier_started
    done_line("缺陷分类", classifier_seconds)

    if str(cfg.runtime.get("mode", "review")).lower() == "online":
        draw_seconds = 0.0
    else:
        print("[展示图] 生成 boxed_overlays 和 localization_boxes_raw...")
        draw_started = time.perf_counter()
        draw_manifest_boxes(
            classified_manifest_path,
            out_dir / "boxed_overlays",
            include_background=True,
            use_expanded_bbox=True,
            clip_to_roi=True,
            draw_roi=True,
        )
        draw_manifest_boxes(
            manifest_path,
            out_dir / "localization_boxes_raw",
            include_background=True,
            use_expanded_bbox=False,
            clip_to_roi=True,
            draw_roi=True,
        )
        draw_seconds = time.perf_counter() - draw_started
        done_line("展示图", draw_seconds)
    draw_stage_timing = normalize_stage_timing_ms({"draw_ms": draw_seconds * 1000.0})
    stage_timing_total = merge_stage_timings_ms(
        candidate_stage_total,
        classifier_stats.get("stage_timing_ms"),
        draw_stage_timing,
    )

    if not args.keep_extra_outputs:
        for child in [
            "masks",
            "overlays",
            "logs",
            "demo_logs",
            "boxed_overlays/boxed_overlay_index.csv",
            "localization_boxes_raw/boxed_overlay_index.csv",
        ]:
            _remove_child(out_dir, child)

    total_seconds = time.perf_counter() - script_started
    review_outputs_enabled = str(cfg.runtime.get("mode", "review")).lower() != "online"
    outputs = {
        "proposals": str(manifest_path),
        "classified_proposals": str(classified_manifest_path),
        "boxed_overlays_dir": str(out_dir / "boxed_overlays") if review_outputs_enabled else None,
        "localization_overlays_dir": str(out_dir / "localization_boxes_raw") if review_outputs_enabled else None,
        "heatmaps_dir": str(out_dir / "heatmaps"),
        "crops_dir": str(out_dir / "crops"),
    }
    summary = {
        "image_ids": image_ids,
        "image_count": len(image_paths),
        "run_dir": str(out_dir),
        "proposal_count": proposal_count,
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
        **backend_observability,
        "model_load_seconds": round(load_seconds, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "infer_images_seconds": round(infer_seconds, 3),
        "commit_json_seconds": commit_json_seconds,
        "candidate_kernel_seconds_per_image": sum(
            item["candidate_kernel_seconds"] for item in per_image
        )
        / max(len(image_paths), 1),
        "candidate_online_seconds_per_image": sum(
            item["candidate_online_seconds"] for item in per_image
        )
        / max(len(image_paths), 1),
        "candidate_commit_seconds_per_image": (
            sum(item["candidate_online_seconds"] for item in per_image) + commit_json_seconds
        )
        / max(len(image_paths), 1),
        "classifier_seconds": round(classifier_seconds, 3),
        "draw_outputs_seconds": round(draw_seconds, 3),
        "total_script_seconds": round(total_seconds, 3),
        "per_image": per_image,
        "candidate_stage_timing_ms_total": candidate_stage_total,
        "candidate_stage_timing_ms_mean": divide_stage_timing_ms(candidate_stage_total, len(image_paths)),
        "classifier_stats": classifier_stats,
        "in_memory_crop_count": len(crop_images),
        "stage_timing_ms_total": stage_timing_total,
        "stage_timing_ms_mean_per_image": divide_stage_timing_ms(stage_timing_total, len(image_paths)),
        "outputs": outputs,
    }
    summary_path = out_dir / "batch_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("")
    print("==== 批量演示结果 ====")
    print(f"图片数量: {len(image_paths)}")
    print(f"图片编号: {', '.join(image_ids)}")
    print(f"候选数量: {proposal_count}")
    if args.hide_timing and args.show_key_timing:
        print(f"候选推理总时长: {infer_seconds:.3f}s")
        print(f"分类总时长: {classifier_seconds:.3f}s")
    if not args.hide_timing:
        print(f"候选推理总时长: {infer_seconds:.3f}s")
        print(f"分类总时长: {classifier_seconds:.3f}s")
        print(f"脚本总耗时: {total_seconds:.3f}s")
    print(f"结果目录: {out_dir}")
    print(f"分类框图目录: {outputs['boxed_overlays_dir']}")
    print(f"候选定位图目录: {outputs['localization_overlays_dir']}")
    print(f"Heatmap 目录: {outputs['heatmaps_dir']}")
    print(f"结果 JSON: {summary_path}")


if __name__ == "__main__":
    main()
