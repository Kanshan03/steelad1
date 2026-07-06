from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from steelad.utils.profiling import merge_stage_timings_ms, normalize_stage_timing_ms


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Quiet single-image SteelAD demo runner.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--image", default="data/raw_unlabeled/1002.jpg")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--run-classifier", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--keep-extra-outputs", action="store_true")
    parser.add_argument("--hide-timing", action="store_true", help="Do not print timing values to the console.")
    parser.add_argument(
        "--show-key-timing",
        action="store_true",
        help="When timing is hidden, still print candidate inference and classifier timings.",
    )
    parser.add_argument("--runtime-mode", choices=["review", "online"], default=None)
    args = parser.parse_args()

    script_started = time.perf_counter()
    image_path = Path(args.image).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    image_id = image_path.stem

    key_timing_labels = {"候选推理", "缺陷分类"}

    def done_line(label: str, seconds: float | None = None, extra: str | None = None) -> None:
        suffix = ""
        show_seconds = (not args.hide_timing) or (args.show_key_timing and label in key_timing_labels)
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
            engine.infer_image_map(image_path)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        warmup_seconds = time.perf_counter() - warm_started
        done_line("预热", warmup_seconds)
    else:
        warmup_seconds = 0.0

    print("[候选推理] 运行单图推理并生成 heatmap/crops/json...")
    infer_started = time.perf_counter()
    crop_images = {}
    rows, infer_stage_timing = infer_one_image(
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
    manifest_path = out_dir / "proposals.jsonl"
    write_jsonl(manifest_path, rows)
    infer_seconds = time.perf_counter() - infer_started
    proposal_count = sum(1 for row in rows if not row.get("empty"))
    done_line("候选推理", infer_seconds, f"proposals={proposal_count}")

    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "demo_single_image",
            "image": str(image_path),
            "out_dir": str(out_dir),
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "checkpoint_hash": file_sha256(args.checkpoint),
            "memory_bank": str(Path(args.memory_bank).resolve()),
            "memory_bank_hash": file_sha256(args.memory_bank),
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata_keys": sorted(k for k in memory_meta if k != "memory"),
            "proposal_rows": len(rows),
        },
    )

    validation = None
    if args.validate:
        from steelad.eval.report import summarize_manifest

        print("[结果校验] 校验 manifest...")
        validate_started = time.perf_counter()
        validation = summarize_manifest(manifest_path)
        validate_seconds = time.perf_counter() - validate_started
        done_line("结果校验", validate_seconds)
    else:
        validate_seconds = 0.0

    classified_manifest_path = out_dir / "classified_proposals.jsonl"
    classifier_seconds = 0.0
    box_manifest = manifest_path
    if args.run_classifier:
        print("[缺陷分类] 运行分类模型...")
        classifier_started = time.perf_counter()
        classifier_cfg = dict(cfg.classifier_bridge)
        classifier_cfg.update(load_yaml_dict(Path(args.classifier_config)))
        classifier_stats = classify_proposals_with_external_classifier(
            manifest_path,
            classified_manifest_path,
            classifier_cfg,
            crop_images=crop_images,
        )
        classifier_seconds = time.perf_counter() - classifier_started
        box_manifest = classified_manifest_path
        done_line("缺陷分类", classifier_seconds)
    else:
        classifier_stats = {"stage_timing_ms": normalize_stage_timing_ms(None)}

    if str(cfg.runtime.get("mode", "review")).lower() == "online":
        draw_seconds = 0.0
    else:
        print("[展示图] 生成 boxed_overlays 和 localization_boxes_raw...")
        draw_started = time.perf_counter()
        draw_manifest_boxes(
            box_manifest,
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
    stage_timing_total = merge_stage_timings_ms(
        infer_stage_timing,
        classifier_stats.get("stage_timing_ms"),
        {"draw_outputs_ms": draw_seconds * 1000.0},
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

    review_outputs_enabled = str(cfg.runtime.get("mode", "review")).lower() != "online"
    boxed_overlay = out_dir / "boxed_overlays" / f"{image_id}.png" if review_outputs_enabled else None
    localization_overlay = out_dir / "localization_boxes_raw" / f"{image_id}.png" if review_outputs_enabled else None
    heatmap = out_dir / "heatmaps" / f"{image_id}.png"
    total_seconds = time.perf_counter() - script_started

    timing_steps = [
        {"stage": "load_model", "label": "模型加载", "seconds": round(load_seconds, 3)},
        {"stage": "warmup", "label": "预热", "seconds": round(warmup_seconds, 3)},
        {"stage": "infer_image", "label": "候选推理和产物生成", "seconds": round(infer_seconds, 3)},
    ]
    if args.validate:
        timing_steps.append({"stage": "validate_manifest", "label": "结果校验", "seconds": round(validate_seconds, 3)})
    if args.run_classifier:
        timing_steps.append({"stage": "classify_proposals", "label": "缺陷分类", "seconds": round(classifier_seconds, 3)})
    timing_steps.append({"stage": "draw_outputs", "label": "生成展示图", "seconds": round(draw_seconds, 3)})

    summary = {
        "image": str(image_path),
        "image_id": image_id,
        "run_dir": str(out_dir),
        "proposal_count": proposal_count,
        "model_load_seconds": round(load_seconds, 3),
        "warmup_seconds": round(warmup_seconds, 3),
        "infer_image_seconds": round(infer_seconds, 3),
        "draw_outputs_seconds": round(draw_seconds, 3),
        "classifier_seconds": round(classifier_seconds, 3) if args.run_classifier else None,
        "stage_timing_ms": stage_timing_total,
        "classifier_stats": classifier_stats if args.run_classifier else None,
        "in_memory_crop_count": len(crop_images),
        "total_script_seconds": round(total_seconds, 3),
        "timing_steps": timing_steps,
        "validation": validation,
        "outputs": {
            "proposals": str(manifest_path),
            "classified_proposals": str(classified_manifest_path) if classified_manifest_path.exists() else None,
            "boxed_overlay": str(boxed_overlay) if boxed_overlay is not None and boxed_overlay.exists() else None,
            "classified_overlay": str(boxed_overlay)
            if args.run_classifier and boxed_overlay is not None and boxed_overlay.exists()
            else None,
            "localization_overlay": str(localization_overlay)
            if localization_overlay is not None and localization_overlay.exists()
            else None,
            "heatmap": str(heatmap) if heatmap.exists() else None,
            "crops_dir": str(out_dir / "crops") if (out_dir / "crops").exists() else None,
        },
    }
    summary_path = out_dir / "timing_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("")
    print("==== 演示结果 ====")
    print(f"图片: {image_id}")
    print(f"候选数量: {proposal_count}")
    print(f"分类结果: {'已启用' if args.run_classifier else '未启用'}")
    if args.hide_timing and args.show_key_timing:
        print(f"候选推理时长: {infer_seconds:.3f}s")
        if args.run_classifier:
            print(f"分类时长: {classifier_seconds:.3f}s")
    if not args.hide_timing:
        print(f"模型加载+初始化: {load_seconds:.3f}s")
        print(f"预热: {warmup_seconds:.3f}s")
        print(f"单图候选推理+产物生成: {infer_seconds:.3f}s")
        if args.run_classifier:
            print(f"缺陷分类: {classifier_seconds:.3f}s")
        print(f"展示图生成: {draw_seconds:.3f}s")
        print(f"脚本总耗时: {total_seconds:.3f}s")
    print(f"结果目录: {out_dir}")
    print(f"展示框图: {summary['outputs']['boxed_overlay']}")
    print(f"候选定位图: {summary['outputs']['localization_overlay']}")
    print(f"Heatmap: {summary['outputs']['heatmap']}")
    print(f"结果 JSON: {summary_path}")


if __name__ == "__main__":
    main()
