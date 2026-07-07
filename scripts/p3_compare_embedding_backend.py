from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from steelad.config import load_config
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI, detect_valid_roi
from steelad.data.tiling import extract_tile, generate_horizontal_tiles
from steelad.infer.engine import PatchCoreInferEngine, _TileTensorBatchBuffers
from steelad.models.embedding_backend import PyTorchEmbeddingBackend, TensorRTEmbeddingBackend
from steelad.patchcore.knn import knn_l2_scores
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import (
    Proposal,
    bbox_iou,
    combine_with_supplement_proposals,
    dark_blob_supplement_proposals,
    proposals_from_anomaly_map,
)


def _resolve_images(input_dir: Path, image_ids: list[str]) -> list[Path]:
    paths = []
    for image_id in image_ids:
        path = input_dir / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path.resolve())
    return paths


def _quantile_np(values: np.ndarray, q: float) -> float:
    if values.size == 0:
        return 0.0
    return float(np.quantile(values, q))


def _stats_np(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"mean": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "mean": float(values.mean()),
        "p99": _quantile_np(values, 0.99),
        "max": float(values.max()),
    }


def _torch_quantile_1d(values: torch.Tensor, q: float) -> float:
    if values.numel() == 0:
        return 0.0
    flat = values.reshape(-1)
    k = max(1, min(flat.numel(), int(flat.numel() * float(q) + 0.5)))
    return float(flat.kthvalue(k).values.item())


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return 1.0
    try:
        from scipy.stats import spearmanr

        value = spearmanr(a, b).statistic
        return float(value) if math.isfinite(float(value)) else 0.0
    except Exception:
        ar = np.argsort(np.argsort(a))
        br = np.argsort(np.argsort(b))
        return float(np.corrcoef(ar, br)[0, 1])


def _proposal_postprocess(cfg, gray: np.ndarray, amap: np.ndarray, roi_xyxy: list[int]) -> list[Proposal]:
    roi = ValidROI(*roi_xyxy)
    proposals = proposals_from_anomaly_map(amap, roi, cfg.postprocess)
    dark_blob_proposals = dark_blob_supplement_proposals(gray, roi, cfg.postprocess)
    if dark_blob_proposals:
        proposals = combine_with_supplement_proposals(proposals, dark_blob_proposals, cfg.postprocess)
    return proposals


def _proposal_summary(proposals: list[Proposal]) -> dict[str, Any]:
    return {
        "count": len(proposals),
        "scores": [float(p.score) for p in proposals],
        "bboxes": [p.bbox_xyxy for p in proposals],
    }


def _match_proposals(reference: list[Proposal], candidate: list[Proposal]) -> dict[str, Any]:
    used: set[int] = set()
    matches = []
    for ref_index, ref in enumerate(reference):
        best_iou = -1.0
        best_index = None
        for cand_index, cand in enumerate(candidate):
            if cand_index in used:
                continue
            iou = bbox_iou(ref.bbox_xyxy, cand.bbox_xyxy)
            if iou > best_iou:
                best_iou = iou
                best_index = cand_index
        if best_index is None:
            matches.append({"reference_index": ref_index, "candidate_index": None, "iou": 0.0})
            continue
        used.add(best_index)
        cand = candidate[best_index]
        score_rel_error = abs(ref.score - cand.score) / max(abs(ref.score), 1e-6)
        ref_cx = 0.5 * (ref.bbox_xyxy[0] + ref.bbox_xyxy[2])
        ref_cy = 0.5 * (ref.bbox_xyxy[1] + ref.bbox_xyxy[3])
        cand_cx = 0.5 * (cand.bbox_xyxy[0] + cand.bbox_xyxy[2])
        cand_cy = 0.5 * (cand.bbox_xyxy[1] + cand.bbox_xyxy[3])
        center_distance = math.hypot(ref_cx - cand_cx, ref_cy - cand_cy)
        matches.append(
            {
                "reference_index": ref_index,
                "candidate_index": best_index,
                "iou": float(best_iou),
                "reference_bbox": ref.bbox_xyxy,
                "candidate_bbox": cand.bbox_xyxy,
                "reference_score": float(ref.score),
                "candidate_score": float(cand.score),
                "score_relative_error": float(score_rel_error),
                "center_distance_px": float(center_distance),
            }
        )
    matched_ious = [float(item["iou"]) for item in matches if item["candidate_index"] is not None]
    score_errors = [
        float(item["score_relative_error"]) for item in matches if item["candidate_index"] is not None
    ]
    center_distances = [
        float(item["center_distance_px"]) for item in matches if item["candidate_index"] is not None
    ]
    return {
        "matches": matches,
        "matched_count": len(matched_ious),
        "min_matched_iou": min(matched_ious) if matched_ious else 0.0,
        "mean_matched_iou": float(np.mean(matched_ious)) if matched_ious else 0.0,
        "max_score_relative_error": max(score_errors) if score_errors else 0.0,
        "max_center_distance_px": max(center_distances) if center_distances else 0.0,
        "unmatched_candidate_count": max(0, len(candidate) - len(used)),
    }


class _EmbeddingAccumulator:
    def __init__(self) -> None:
        self.element_count = 0
        self.abs_sum = 0.0
        self.p99_abs_errors: list[float] = []
        self.max_abs_error = 0.0
        self.cos_count = 0
        self.cos_sum = 0.0
        self.p1_cosines: list[float] = []
        self.idx_match_count = 0
        self.idx_total = 0
        self.distance_ref: list[np.ndarray] = []
        self.distance_candidate: list[np.ndarray] = []
        self.distance_abs_deltas: list[np.ndarray] = []
        self.records: list[dict[str, Any]] = []

    def add(
        self,
        image_id: str,
        scale: str,
        ref: torch.Tensor,
        cand: torch.Tensor,
        ref_dist: torch.Tensor,
        cand_dist: torch.Tensor,
        ref_idx: torch.Tensor,
        cand_idx: torch.Tensor,
    ) -> None:
        diff = (ref.detach().float() - cand.detach().float()).abs().reshape(-1)
        cos = torch.nn.functional.cosine_similarity(
            ref.detach().float().reshape(-1, ref.shape[-1]),
            cand.detach().float().reshape(-1, cand.shape[-1]),
            dim=1,
        )
        diff_cpu = diff.detach().cpu()
        cos_cpu = cos.detach().cpu()
        self.element_count += int(diff_cpu.numel())
        self.abs_sum += float(diff_cpu.sum().item())
        self.p99_abs_errors.append(_torch_quantile_1d(diff_cpu, 0.99) if diff_cpu.numel() else 0.0)
        self.max_abs_error = max(self.max_abs_error, float(diff_cpu.max().item()) if diff_cpu.numel() else 0.0)
        self.cos_count += int(cos_cpu.numel())
        self.cos_sum += float(cos_cpu.sum().item())
        self.p1_cosines.append(_torch_quantile_1d(cos_cpu, 0.01) if cos_cpu.numel() else 1.0)

        ref_idx_cpu = ref_idx.detach().cpu()
        cand_idx_cpu = cand_idx.detach().cpu()
        self.idx_match_count += int((ref_idx_cpu == cand_idx_cpu).sum().item())
        self.idx_total += int(ref_idx_cpu.numel())

        ref_d = ref_dist.detach().cpu().float().reshape(-1).numpy()
        cand_d = cand_dist.detach().cpu().float().reshape(-1).numpy()
        delta = np.abs(ref_d - cand_d)
        self.distance_ref.append(ref_d)
        self.distance_candidate.append(cand_d)
        self.distance_abs_deltas.append(delta)
        self.records.append(
            {
                "image_id": image_id,
                "scale": scale,
                "shape": list(ref.shape),
                "mean_abs_error": float(diff_cpu.mean().item()) if diff_cpu.numel() else 0.0,
                "p99_abs_error": self.p99_abs_errors[-1],
                "max_abs_error": float(diff_cpu.max().item()) if diff_cpu.numel() else 0.0,
                "mean_cosine_similarity": float(cos_cpu.mean().item()) if cos_cpu.numel() else 1.0,
                "p1_cosine_similarity": self.p1_cosines[-1],
                "top1_index_match_rate": float((ref_idx_cpu == cand_idx_cpu).float().mean().item())
                if ref_idx_cpu.numel()
                else 1.0,
                "patch_distance": _stats_np(delta),
            }
        )

    def summary(self) -> dict[str, Any]:
        distance_ref = np.concatenate(self.distance_ref) if self.distance_ref else np.array([], dtype=np.float32)
        distance_candidate = (
            np.concatenate(self.distance_candidate) if self.distance_candidate else np.array([], dtype=np.float32)
        )
        distance_delta = (
            np.concatenate(self.distance_abs_deltas) if self.distance_abs_deltas else np.array([], dtype=np.float32)
        )
        return {
            "embedding": {
                "mean_abs_error": self.abs_sum / max(self.element_count, 1),
                "p99_abs_error": max(self.p99_abs_errors) if self.p99_abs_errors else 0.0,
                "max_abs_error": self.max_abs_error,
                "mean_cosine_similarity": self.cos_sum / max(self.cos_count, 1),
                "p1_cosine_similarity": min(self.p1_cosines) if self.p1_cosines else 1.0,
                "element_count": self.element_count,
            },
            "patch_score": {
                "top1_nearest_index_match_rate": self.idx_match_count / max(self.idx_total, 1),
                "patch_distance_mean_abs_delta": float(distance_delta.mean()) if distance_delta.size else 0.0,
                "patch_distance_p99_abs_delta": _quantile_np(distance_delta, 0.99),
                "patch_distance_max_abs_delta": float(distance_delta.max()) if distance_delta.size else 0.0,
                "spearman_rank_correlation": _spearman(distance_ref, distance_candidate),
                "patch_count": int(distance_delta.size),
            },
            "per_batch": self.records,
        }


def _compare_embeddings(args: argparse.Namespace, image_paths: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = load_config(Path(args.config), Path(args.profile))
    cfg.runtime["feature_backend"] = "pytorch"
    device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
    memory, _meta = load_memory_bank(args.memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    pytorch_backend = PyTorchEmbeddingBackend(
        engine.backbone,
        normalize=cfg.model.get("normalize_embedding", True),
    )
    trt_backend = TensorRTEmbeddingBackend(
        {
            "512x512": args.trt_512_engine,
            "768x512": args.trt_768_engine,
        },
        device=device,
        fallback_backend=pytorch_backend,
        fallback_on_error=bool(args.allow_trt_fallback),
    )
    buffers = _TileTensorBatchBuffers(device, pin_memory=bool(cfg.hardware.pin_memory))
    acc = _EmbeddingAccumulator()
    fallback_test: dict[str, Any] = {"skipped": True, "reason": "No tile batch prepared"}

    for image_path in image_paths:
        gray = load_gray(image_path)
        h, w = gray.shape
        roi = detect_valid_roi(gray, **cfg.roi)
        for scale in cfg.tiling["scales"]:
            tile_wh = tuple(scale["tile_wh"])
            tiles = generate_horizontal_tiles(
                image_wh=(w, h),
                roi=roi,
                tile_wh=tile_wh,
                stride_xy=tuple(scale["stride_xy"]),
                scale_name=scale["name"],
            )
            tile_grays = [extract_tile(gray, tile, tile_wh, cfg.tiling.get("pad_mode", "reflect")) for tile in tiles]
            max_batch_tiles = int(cfg.tiling.get("max_batch_tiles_per_scale") or len(tiles))
            max_batch_tiles = max(1, max_batch_tiles)
            for start in range(0, len(tile_grays), max_batch_tiles):
                batch_grays = tile_grays[start : start + max_batch_tiles]
                record, cpu_x = buffers.prepare_cpu(
                    batch_grays,
                    scale_name=str(scale["name"]),
                    tile_wh=tile_wh,
                    max_batch=max_batch_tiles,
                )
                x = buffers.to_device(record, cpu_x)
                if fallback_test.get("skipped"):
                    bad_backend = TensorRTEmbeddingBackend(
                        {"512x512": "__missing_512.engine__", "768x512": "__missing_768.engine__"},
                        device=device,
                        fallback_backend=pytorch_backend,
                        fallback_on_error=True,
                    )
                    try:
                        out = bad_backend.infer_embeddings(x, str(scale["name"]))
                        fallback_test = {
                            "ok": True,
                            "fallback_used": bool(bad_backend.last_error),
                            "last_error": bad_backend.last_error,
                            "output_shape": list(out.shape),
                        }
                    except Exception as exc:
                        fallback_test = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

                ref = pytorch_backend.infer_embeddings(x, str(scale["name"]))
                cand = trt_backend.infer_embeddings(x, str(scale["name"]))
                batch_size, patch_count, embedding_dim = ref.shape
                ref_dist, ref_idx = knn_l2_scores(
                    ref.reshape(batch_size * patch_count, embedding_dim),
                    engine.memory,
                    memory_t=engine.memory_t,
                    **engine.knn_cfg,
                )
                cand_dist, cand_idx = knn_l2_scores(
                    cand.reshape(batch_size * patch_count, embedding_dim),
                    engine.memory,
                    memory_t=engine.memory_t,
                    **engine.knn_cfg,
                )
                acc.add(
                    image_id=image_path.stem,
                    scale=str(scale["name"]),
                    ref=ref,
                    cand=cand,
                    ref_dist=ref_dist,
                    cand_dist=cand_dist,
                    ref_idx=ref_idx,
                    cand_idx=cand_idx,
                )
    return acc.summary(), fallback_test


def _cfg_for_backend(args: argparse.Namespace, backend: str):
    cfg = load_config(Path(args.config), Path(args.profile))
    cfg.runtime["feature_backend"] = backend
    cfg.runtime["trt_512_engine"] = args.trt_512_engine
    cfg.runtime["trt_768_engine"] = args.trt_768_engine
    cfg.runtime["trt_fallback_on_error"] = bool(args.allow_trt_fallback)
    return cfg


def _compare_maps_and_proposals(args: argparse.Namespace, image_paths: list[Path]) -> tuple[dict[str, Any], dict[str, Any]]:
    memory, _meta = load_memory_bank(args.memory_bank)
    cfg_pt = _cfg_for_backend(args, "pytorch")
    cfg_trt = _cfg_for_backend(args, "tensorrt")
    engine_pt = PatchCoreInferEngine(cfg_pt, checkpoint=args.checkpoint, memory=memory)
    engine_trt = PatchCoreInferEngine(cfg_trt, checkpoint=args.checkpoint, memory=memory)

    map_records = []
    proposal_records = []
    total_ref = 0
    total_candidate = 0
    for image_path in image_paths:
        gray = load_gray(image_path)
        amap_ref, roi_ref = engine_pt.infer_image_array(gray)
        amap_trt, roi_trt = engine_trt.infer_image_array(gray)
        diff = np.abs(amap_ref.astype(np.float32) - amap_trt.astype(np.float32))
        q = float(cfg_pt.postprocess["threshold"]["global_quantile"])
        ref_thr = _quantile_np(amap_ref[roi_ref[1] : roi_ref[3], roi_ref[0] : roi_ref[2]].reshape(-1), q)
        trt_thr = _quantile_np(amap_trt[roi_trt[1] : roi_trt[3], roi_trt[0] : roi_trt[2]].reshape(-1), q)
        ref_mask = amap_ref >= ref_thr
        trt_mask = amap_trt >= trt_thr
        inter = int(np.logical_and(ref_mask, trt_mask).sum())
        union = int(np.logical_or(ref_mask, trt_mask).sum())
        high_iou = inter / union if union else 1.0
        map_records.append(
            {
                "image_id": image_path.stem,
                "roi_match": roi_ref == roi_trt,
                "reference_roi_xyxy": roi_ref,
                "candidate_roi_xyxy": roi_trt,
                "fused_map_mean_abs_delta": float(diff.mean()),
                "fused_map_p99_abs_delta": _quantile_np(diff.reshape(-1), 0.99),
                "fused_map_max_abs_delta": float(diff.max()) if diff.size else 0.0,
                "global_quantile_threshold_reference": ref_thr,
                "global_quantile_threshold_candidate": trt_thr,
                "global_quantile_threshold_relative_delta": abs(ref_thr - trt_thr) / max(abs(ref_thr), 1e-6),
                "high_response_region_iou": float(high_iou),
            }
        )

        ref_props = _proposal_postprocess(cfg_pt, gray, amap_ref, roi_ref)
        trt_props = _proposal_postprocess(cfg_trt, gray, amap_trt, roi_trt)
        total_ref += len(ref_props)
        total_candidate += len(trt_props)
        proposal_records.append(
            {
                "image_id": image_path.stem,
                "proposal_count_reference": len(ref_props),
                "proposal_count_candidate": len(trt_props),
                "proposal_count_delta": len(trt_props) - len(ref_props),
                "reference": _proposal_summary(ref_props),
                "candidate": _proposal_summary(trt_props),
                "matching": _match_proposals(ref_props, trt_props),
            }
        )

    map_mean = {
        "fused_map_mean_abs_delta": float(np.mean([r["fused_map_mean_abs_delta"] for r in map_records]))
        if map_records
        else 0.0,
        "fused_map_p99_abs_delta": max([r["fused_map_p99_abs_delta"] for r in map_records], default=0.0),
        "max_threshold_relative_delta": max(
            [r["global_quantile_threshold_relative_delta"] for r in map_records],
            default=0.0,
        ),
        "min_high_response_region_iou": min([r["high_response_region_iou"] for r in map_records], default=1.0),
    }
    proposal_summary = {
        "fixed_image_count": len(image_paths),
        "proposal_count_reference": total_ref,
        "proposal_count_candidate": total_candidate,
        "proposal_count_delta": total_candidate - total_ref,
        "max_abs_per_image_count_delta": max(
            [abs(r["proposal_count_delta"]) for r in proposal_records],
            default=0,
        ),
        "min_matched_bbox_iou": min(
            [r["matching"]["min_matched_iou"] for r in proposal_records if r["matching"]["matched_count"] > 0],
            default=1.0,
        ),
        "max_top_score_relative_error": max(
            [
                r["matching"]["max_score_relative_error"]
                for r in proposal_records
                if r["matching"]["matched_count"] > 0
            ],
            default=0.0,
        ),
        "max_center_distance_px": max(
            [
                r["matching"]["max_center_distance_px"]
                for r in proposal_records
                if r["matching"]["matched_count"] > 0
            ],
            default=0.0,
        ),
        "per_image": proposal_records,
    }
    return {"summary": map_mean, "per_image": map_records}, proposal_summary


def _threshold_status(report: dict[str, Any]) -> dict[str, Any]:
    embedding = report["embedding_compare"]["summary"]["embedding"]
    patch = report["embedding_compare"]["summary"]["patch_score"]
    maps = report["map_compare"]["summary"]
    proposals = report["proposal_diff_vs_baseline"]
    required_checks = {
        "embedding_mean_abs_error": embedding["mean_abs_error"] <= 2e-3,
        "embedding_p99_abs_error": embedding["p99_abs_error"] <= 1e-2,
        "embedding_max_abs_error": embedding["max_abs_error"] <= 5e-2,
        "embedding_mean_cosine_similarity": embedding["mean_cosine_similarity"] >= 0.999,
        "embedding_p1_cosine_similarity": embedding["p1_cosine_similarity"] >= 0.995,
        "patch_distance_mean_abs_delta": patch["patch_distance_mean_abs_delta"] <= 1e-2,
        "patch_distance_p99_abs_delta": patch["patch_distance_p99_abs_delta"] <= 3e-2,
        "patch_spearman_rank_correlation": patch["spearman_rank_correlation"] >= 0.995,
        "map_mean_abs_delta": maps["fused_map_mean_abs_delta"] <= 0.01,
        "map_p99_abs_delta": maps["fused_map_p99_abs_delta"] <= 0.03,
        "map_threshold_delta": maps["max_threshold_relative_delta"] <= 0.01,
        "proposal_count_delta": abs(proposals["proposal_count_delta"]) <= 1,
    }
    diagnostic_checks = {
        "map_high_response_iou": maps["min_high_response_region_iou"] >= 0.98,
        "proposal_bbox_iou": proposals["min_matched_bbox_iou"] >= 0.95
        or proposals.get("max_center_distance_px", 0.0) <= 1.5,
        "proposal_score_error": proposals["max_top_score_relative_error"] <= 0.02,
    }
    return {
        "ok": all(required_checks.values()),
        "required_checks": required_checks,
        "diagnostic_checks": diagnostic_checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PyTorch and TensorRT P3 embedding backends.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--input-dir", default="data/raw_unlabeled")
    parser.add_argument(
        "--image-ids",
        default="1016,1040,1042,1090,1139,1188,1209",
        help="Comma-separated fixed validation image ids.",
    )
    parser.add_argument("--trt-512-engine", default="artifacts/trt/steelad_embed_512_fp16.engine")
    parser.add_argument("--trt-768-engine", default="artifacts/trt/steelad_embed_768_fp16.engine")
    parser.add_argument("--allow-trt-fallback", action="store_true")
    parser.add_argument("--out-dir", default="runs/p3b_trt_backbone_fp16")
    args = parser.parse_args()

    image_ids = [part.strip() for part in args.image_ids.split(",") if part.strip()]
    image_paths = _resolve_images(Path(args.input_dir).resolve(), image_ids)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    embedding_summary, fallback_test = _compare_embeddings(args, image_paths)
    map_compare, proposal_diff = _compare_maps_and_proposals(args, image_paths)
    report = {
        "stage": "p3b_trt_backbone_fp16",
        "image_ids": image_ids,
        "embedding_compare": {"summary": embedding_summary},
        "map_compare": map_compare,
        "proposal_diff_vs_baseline": proposal_diff,
        "fallback_test": fallback_test,
    }
    report["threshold_status"] = _threshold_status(report)

    (out_dir / "embedding_compare.json").write_text(
        json.dumps(report["embedding_compare"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "map_compare.json").write_text(
        json.dumps(report["map_compare"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "proposal_diff_vs_baseline.json").write_text(
        json.dumps(report["proposal_diff_vs_baseline"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "fallback_test.json").write_text(
        json.dumps(report["fallback_test"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "classifier_diff_vs_baseline.json").write_text(
        json.dumps(
            {
                "skipped": True,
                "reason": "P3-B compare validates candidate embedding/map/proposal; classifier consistency is covered by the fixed 7 image demo.",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "p3b_compare_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["threshold_status"], ensure_ascii=False, indent=2))
    print(f"P3-B compare output: {out_dir}")
    if not report["threshold_status"]["ok"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
