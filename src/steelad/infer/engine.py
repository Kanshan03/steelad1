from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from steelad.config import Config
from steelad.data.image_io import gray_to_rgb, load_gray, save_gray, save_rgb
from steelad.data.roi import ValidROI, detect_valid_roi
from steelad.data.tiling import extract_tile, generate_horizontal_tiles, merge_anomaly_tiles
from steelad.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from steelad.models.backbone import build_backbone_from_config, load_backbone_checkpoint
from steelad.models.embedding_backend import (
    CompareEmbeddingBackend,
    PyTorchEmbeddingBackend,
    TensorRTEmbeddingBackend,
)
from steelad.models.feature_pool import patch_grid_shape_from_image_hw
from steelad.patchcore.anomaly_map import (
    patch_scores_to_anomaly_maps,
    photometric_anomaly_crop,
    robust_normalize_map,
    small_contrast_anomaly_crop,
)
from steelad.patchcore.knn import knn_l2_scores
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.crops import adaptive_padding_for_bbox, crop_rgb, expand_bbox
from steelad.postprocess.proposals import (
    Proposal,
    combine_with_supplement_proposals,
    dark_blob_supplement_proposals,
    proposals_from_anomaly_map,
)
from steelad.utils.jsonl import write_jsonl
from steelad.utils.metadata import file_sha256, write_run_metadata
from steelad.utils.profiling import StageProfiler, merge_stage_timings_ms, normalize_stage_timing_ms


def _manifest_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.resolve())


def _memory_meta_for_json(meta: dict) -> dict:
    return {key: value for key, value in meta.items() if key != "memory"}


def _runtime_mode(cfg: Config) -> str:
    return str(cfg.runtime.get("mode", "review")).lower()


def _postprocess_output_flags(cfg: Config) -> dict[str, bool]:
    mode = _runtime_mode(cfg)
    if mode == "online":
        outputs = cfg.runtime.get("outputs", {})
        return {
            "save_crops": bool(outputs.get("save_crops", False)),
            "save_masks": bool(outputs.get("save_masks", False)),
            "save_heatmaps": bool(outputs.get("save_heatmaps", False)),
            "save_overlay": bool(outputs.get("save_overlay", False)),
        }
    outputs = cfg.postprocess.get("outputs", {})
    return {
        "save_crops": bool(outputs.get("save_crops", True)),
        "save_masks": bool(outputs.get("save_masks", True)),
        "save_heatmaps": bool(outputs.get("save_heatmaps", True)),
        "save_overlay": bool(outputs.get("save_overlay", True)),
    }


def _config_profile_enabled(cfg: Config, profile_timing: bool | None) -> bool:
    if profile_timing is not None:
        return bool(profile_timing)
    return bool(cfg.runtime.get("profile_timing", False))


def _fuse_auxiliary_map(fused: np.ndarray, auxiliary: np.ndarray, cfg: dict, label: str) -> np.ndarray:
    auxiliary = auxiliary * float(cfg.get("fuse_weight", 1.0))
    fuse_mode = cfg.get("fuse", "max")
    if fuse_mode == "max":
        return np.maximum(fused, auxiliary)
    if fuse_mode == "add":
        return fused + auxiliary
    raise ValueError(f"Unsupported {label} anomaly fuse mode: {fuse_mode}")


def _fuse_auxiliary_crop(
    fused: np.ndarray,
    auxiliary_crop: np.ndarray,
    roi: ValidROI,
    cfg: dict,
    label: str,
) -> np.ndarray:
    if auxiliary_crop.size == 0:
        return fused
    auxiliary_crop = auxiliary_crop * float(cfg.get("fuse_weight", 1.0))
    target = fused[roi.y1 : roi.y2, roi.x1 : roi.x2]
    fuse_mode = cfg.get("fuse", "max")
    if fuse_mode == "max":
        np.maximum(target, auxiliary_crop, out=target)
        return fused
    if fuse_mode == "add":
        target += auxiliary_crop
        return fused
    raise ValueError(f"Unsupported {label} anomaly fuse mode: {fuse_mode}")


class _TileTensorBatchBuffers:
    def __init__(self, device: torch.device, pin_memory: bool):
        self.device = device
        self.pin_memory = bool(pin_memory and device.type == "cuda")
        self._records: dict[tuple[str, int, int], dict[str, object]] = {}

    def _record(
        self,
        scale_name: str,
        tile_wh: tuple[int, int],
        max_batch: int,
    ) -> dict[str, object]:
        tile_w, tile_h = int(tile_wh[0]), int(tile_wh[1])
        max_batch = max(1, int(max_batch))
        key = (str(scale_name), tile_w, tile_h)
        record = self._records.get(key)
        if record is not None and int(record["max_batch"]) >= max_batch:
            return record

        shape = (max_batch, 3, tile_h, tile_w)
        cpu = torch.empty(shape, dtype=torch.float32, pin_memory=self.pin_memory)
        device = torch.empty(shape, dtype=torch.float32, device=self.device)
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        record = {
            "max_batch": max_batch,
            "tile_hw": (tile_h, tile_w),
            "cpu": cpu,
            "device": device,
            "mean": mean,
            "std": std,
        }
        self._records[key] = record
        return record

    def prepare_cpu(
        self,
        grays: list[np.ndarray],
        scale_name: str,
        tile_wh: tuple[int, int],
        max_batch: int,
    ) -> tuple[dict[str, object], torch.Tensor]:
        if not grays:
            raise ValueError("grays must not be empty")
        record = self._record(scale_name, tile_wh, max(max_batch, len(grays)))
        tile_h, tile_w = record["tile_hw"]
        cpu = record["cpu"]
        if not isinstance(cpu, torch.Tensor):
            raise TypeError("Invalid CPU tile tensor buffer")
        cpu_view = cpu[: len(grays)]
        np_view = cpu_view.numpy()
        for index, gray in enumerate(grays):
            arr = np.ascontiguousarray(gray)
            if arr.shape != (tile_h, tile_w):
                raise ValueError(f"Unexpected tile shape: got={arr.shape}, expected={(tile_h, tile_w)}")
            np_view[index, 0] = arr
            np_view[index, 1] = arr
            np_view[index, 2] = arr
        mean = record["mean"]
        std = record["std"]
        if not isinstance(mean, torch.Tensor) or not isinstance(std, torch.Tensor):
            raise TypeError("Invalid normalization tensor buffer")
        cpu_view.div_(255.0)
        cpu_view.sub_(mean).div_(std)
        return record, cpu_view

    def to_device(self, record: dict[str, object], cpu_view: torch.Tensor) -> torch.Tensor:
        device = record["device"]
        if not isinstance(device, torch.Tensor):
            raise TypeError("Invalid device tile tensor buffer")
        device_view = device[: cpu_view.shape[0]]
        device_view.copy_(cpu_view, non_blocking=self.pin_memory)
        return device_view


class PatchCoreInferEngine:
    def __init__(self, cfg: Config, checkpoint: str | Path | None, memory: torch.Tensor):
        self.cfg = cfg
        self.device = torch.device(cfg.hardware.device if torch.cuda.is_available() else "cpu")
        self.backbone = build_backbone_from_config(cfg)
        load_backbone_checkpoint(self.backbone, checkpoint, device="cpu")
        self.backbone.to(self.device).eval()
        self.feature_backend = self._build_feature_backend()
        self.knn_cfg = dict(cfg.patchcore.get("knn", {}))
        self.knn_backend = str(self.knn_cfg.get("backend", "cdist")).lower()
        self.memory = self._prepare_memory(memory)
        self.memory_t = self.memory.t().contiguous() if self.knn_backend == "normalized_gemm" else None
        self._tile_tensor_buffers = _TileTensorBatchBuffers(
            self.device,
            pin_memory=bool(cfg.hardware.pin_memory),
        )
        self.last_stage_timing_ms = normalize_stage_timing_ms(None)

    def _build_feature_backend(self):
        pytorch_backend = PyTorchEmbeddingBackend(
            self.backbone,
            normalize=self.cfg.model.get("normalize_embedding", True),
        )
        runtime_cfg = dict(self.cfg.runtime)
        backend_name = str(runtime_cfg.get("feature_backend", "pytorch")).lower()
        if bool(runtime_cfg.get("compare_trt_pytorch", False)):
            backend_name = "compare"
        if backend_name == "pytorch":
            return pytorch_backend
        engine_paths = {
            "512x512": runtime_cfg.get("trt_512_engine", "artifacts/trt/steelad_embed_512_fp16.engine"),
            "768x512": runtime_cfg.get("trt_768_engine", "artifacts/trt/steelad_embed_768_fp16.engine"),
        }
        trt_backend = TensorRTEmbeddingBackend(
            engine_paths=engine_paths,
            device=self.device,
            fallback_backend=pytorch_backend,
            fallback_on_error=bool(runtime_cfg.get("trt_fallback_on_error", True)),
        )
        if backend_name == "tensorrt":
            return trt_backend
        if backend_name == "compare":
            return CompareEmbeddingBackend(
                reference_backend=pytorch_backend,
                candidate_backend=trt_backend,
                return_candidate=True,
            )
        raise ValueError(f"Unsupported runtime.feature_backend: {backend_name}")

    def _prepare_memory(self, memory: torch.Tensor) -> torch.Tensor:
        dtype_name = str(self.knn_cfg.get("memory_dtype", "fp32")).lower()
        if self.knn_backend == "normalized_gemm" and dtype_name in {"fp16", "float16", "half"} and self.device.type == "cuda":
            return memory.to(self.device, dtype=torch.float16)
        return memory.to(self.device, dtype=torch.float32)

    def _profile_enabled(self, profile_timing: bool | None) -> bool:
        if profile_timing is not None:
            return bool(profile_timing)
        return bool(self.cfg.runtime.get("profile_timing", False))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def infer_image_array(
        self,
        gray: np.ndarray,
        profile_timing: bool | None = None,
        profile_sync: bool = False,
        return_timing: bool = False,
    ) -> tuple[np.ndarray, list[int]] | tuple[np.ndarray, list[int], dict[str, float]]:
        profile_enabled = self._profile_enabled(profile_timing)
        profiler = StageProfiler(profile_enabled, sync=self._sync if profile_sync else None)
        h, w = gray.shape
        with profiler.measure("roi"):
            roi = detect_valid_roi(gray, **self.cfg.roi)

        scale_maps: list[np.ndarray] = []
        for scale in self.cfg.tiling["scales"]:
            tile_wh = tuple(scale["tile_wh"])
            with profiler.measure("tile_extract"):
                tiles = generate_horizontal_tiles(
                    image_wh=(w, h),
                    roi=roi,
                    tile_wh=tile_wh,
                    stride_xy=tuple(scale["stride_xy"]),
                    scale_name=scale["name"],
                )
                tile_grays = [
                    extract_tile(gray, tile, tile_wh, self.cfg.tiling.get("pad_mode", "reflect")) for tile in tiles
                ]
            if not tiles:
                continue

            tile_maps: list[np.ndarray] = []
            max_batch_tiles = int(self.cfg.tiling.get("max_batch_tiles_per_scale") or len(tiles))
            max_batch_tiles = max(1, max_batch_tiles)
            for start in range(0, len(tiles), max_batch_tiles):
                batch_grays = tile_grays[start : start + max_batch_tiles]
                with profiler.measure("tensor_preprocess"):
                    buffer_record, cpu_x = self._tile_tensor_buffers.prepare_cpu(
                        batch_grays,
                        scale_name=str(scale["name"]),
                        tile_wh=tile_wh,
                        max_batch=max_batch_tiles,
                    )
                with profiler.measure("h2d"):
                    x = self._tile_tensor_buffers.to_device(buffer_record, cpu_x)
                embeddings = self.feature_backend.infer_embeddings(
                    x,
                    scale_name=str(scale["name"]),
                    profiler=profiler,
                )
                batch_size, patch_count, embedding_dim = embeddings.shape
                grid_hw = patch_grid_shape_from_image_hw((tile_wh[1], tile_wh[0]))
                if grid_hw[0] * grid_hw[1] != patch_count:
                    raise ValueError(
                        f"Embedding patch count mismatch for scale={scale['name']}: "
                        f"patch_count={patch_count}, grid_hw={grid_hw}"
                    )
                with profiler.measure("knn"):
                    dist, _idx = knn_l2_scores(
                        embeddings.reshape(batch_size * patch_count, embedding_dim),
                        self.memory,
                        memory_t=self.memory_t,
                        **self.knn_cfg,
                    )
                    patch_scores = dist[:, 0].reshape(batch_size, patch_count)
                with profiler.measure("map_interpolate"):
                    tile_maps.extend(
                        patch_scores_to_anomaly_maps(
                            patch_scores,
                            grid_hw=grid_hw,
                            out_hw=(tile_wh[1], tile_wh[0]),
                            gaussian_sigma=self.cfg.patchcore["anomaly_map"].get("gaussian_sigma", 4.0),
                        )
                    )
            with profiler.measure("map_merge"):
                scale_maps.append(
                    merge_anomaly_tiles(tile_maps, tiles, (h, w), fuse=self.cfg.tiling.get("fuse", "max"))
                )

        with profiler.measure("map_merge"):
            if not scale_maps:
                fused = np.zeros((h, w), dtype=np.float32)
            else:
                fused = np.maximum.reduce(scale_maps)
                fused = robust_normalize_map(fused)
        amap_cfg = self.cfg.patchcore.get("anomaly_map", {})
        photometric_cfg = amap_cfg.get("photometric", {})
        if photometric_cfg.get("enabled", False):
            with profiler.measure("aux_photometric"):
                photo = photometric_anomaly_crop(
                    gray,
                    roi,
                    gaussian_sigma=float(photometric_cfg.get("gaussian_sigma", 31.0)),
                    dark_weight=float(photometric_cfg.get("dark_weight", 1.0)),
                    bright_weight=float(photometric_cfg.get("bright_weight", 0.6)),
                    low_quantile=float(photometric_cfg.get("low_quantile", 0.5)),
                    high_quantile=float(photometric_cfg.get("high_quantile", 0.995)),
                )
                fused = _fuse_auxiliary_crop(fused, photo, roi, photometric_cfg, "photometric")
        small_cfg = amap_cfg.get("small_contrast", {})
        if small_cfg.get("enabled", False):
            with profiler.measure("aux_small_contrast"):
                small = small_contrast_anomaly_crop(
                    gray,
                    roi,
                    kernel_px=int(small_cfg.get("kernel_px", 17)),
                    dark_weight=float(small_cfg.get("dark_weight", 0.8)),
                    bright_weight=float(small_cfg.get("bright_weight", 1.0)),
                    low_quantile=float(small_cfg.get("low_quantile", 0.5)),
                    high_quantile=float(small_cfg.get("high_quantile", 0.995)),
                )
                fused = _fuse_auxiliary_crop(fused, small, roi, small_cfg, "small_contrast")
        fused[:, : roi.x1] = 0.0
        fused[:, roi.x2 :] = 0.0
        timing = profiler.snapshot_ms()
        self.last_stage_timing_ms = timing
        if return_timing:
            return fused, roi.as_xyxy(), timing
        return fused, roi.as_xyxy()

    @torch.inference_mode()
    def infer_image_map(
        self,
        image_path: str | Path,
        profile_timing: bool | None = None,
        profile_sync: bool = False,
        return_timing: bool = False,
    ) -> tuple[np.ndarray, list[int]] | tuple[np.ndarray, list[int], dict[str, float]]:
        profile_enabled = self._profile_enabled(profile_timing)
        profiler = StageProfiler(profile_enabled)
        with profiler.measure("read_gray"):
            gray = load_gray(image_path)
        result = self.infer_image_array(
            gray,
            profile_timing=profile_enabled,
            profile_sync=profile_sync,
            return_timing=True,
        )
        amap, roi_xyxy, array_timing = result
        timing = merge_stage_timings_ms(profiler.snapshot_ms(), array_timing)
        self.last_stage_timing_ms = timing
        if return_timing:
            return amap, roi_xyxy, timing
        return amap, roi_xyxy


def _save_heatmap(path: Path, amap: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.clip(amap * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(arr, cv2.COLORMAP_JET)
    cv2.imwrite(str(path), color)


def _save_overlay(path: Path, gray: np.ndarray, amap: np.ndarray, proposals: list[Proposal]) -> None:
    rgb = gray_to_rgb(gray)
    heat = cv2.applyColorMap(np.clip(amap * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
    overlay = np.clip(0.65 * rgb + 0.35 * heat, 0, 255).astype(np.uint8)
    img = Image.fromarray(overlay, mode="RGB")
    draw = ImageDraw.Draw(img)
    for proposal in proposals:
        draw.rectangle(proposal.bbox_xyxy, outline=(255, 255, 0), width=3)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _save_proposal_mask(
    path: Path,
    amap: np.ndarray,
    bbox: list[int],
    padding: int,
    min_score: float,
    clip_xyxy: list[int] | None = None,
) -> None:
    h, w = amap.shape
    expanded = expand_bbox(bbox, padding, (w, h), clip_xyxy=clip_xyxy)
    x1, y1, x2, y2 = expanded
    mask = (amap[y1:y2, x1:x2] >= min_score).astype(np.uint8) * 255
    save_gray(path, mask)


def _proposal_row(
    image_path: Path,
    image_id: str,
    roi_xyxy: list[int],
    proposal: Proposal | None,
    proposal_index: int,
    crop_path: Path | None,
    mask_path: Path | None,
    heatmap_path: Path | None,
    padding: int,
    crop_bbox_xyxy: list[int] | None = None,
) -> dict:
    if proposal is None:
        return {
            "image_path": _manifest_path(image_path),
            "image_id": image_id,
            "valid_roi_xyxy": roi_xyxy,
            "proposal_id": None,
            "bbox_xyxy": None,
            "score": 0.0,
            "score_peak": 0.0,
            "score_mean": 0.0,
            "crop_path": None,
            "crop_bbox_xyxy": None,
            "mask_path": None,
            "heatmap_path": _manifest_path(heatmap_path),
            "tile_scale": "fused",
            "tile_origin_xy": None,
            "padding": padding,
            "empty": True,
        }
    return {
        "image_path": _manifest_path(image_path),
        "image_id": image_id,
        "valid_roi_xyxy": roi_xyxy,
        "proposal_id": f"{image_id}_p{proposal_index:02d}",
        "bbox_xyxy": proposal.bbox_xyxy,
        "score": float(proposal.score),
        "score_peak": float(proposal.score_peak),
        "score_mean": float(proposal.score_mean),
        "crop_path": _manifest_path(crop_path),
        "crop_bbox_xyxy": crop_bbox_xyxy,
        "mask_path": _manifest_path(mask_path),
        "heatmap_path": _manifest_path(heatmap_path),
        "tile_scale": "fused",
        "tile_origin_xy": None,
        "padding": padding,
        "empty": False,
    }


def infer_one_image(
    cfg: Config,
    engine: PatchCoreInferEngine,
    image_path: str | Path,
    out_dir: str | Path,
    profile_timing: bool | None = None,
    profile_sync: bool = False,
    return_timing: bool = False,
    crop_images: dict[str, np.ndarray] | None = None,
) -> list[dict] | tuple[list[dict], dict[str, float]]:
    image_path = Path(image_path).resolve()
    out_dir = Path(out_dir).resolve()
    profile_enabled = _config_profile_enabled(cfg, profile_timing)
    profiler = StageProfiler(profile_enabled)
    with profiler.measure("read_gray"):
        gray = load_gray(image_path)
    amap, roi_xyxy, map_timing = engine.infer_image_array(
        gray,
        profile_timing=profile_enabled,
        profile_sync=profile_sync,
        return_timing=True,
    )
    timing = merge_stage_timings_ms(profiler.snapshot_ms(), map_timing)
    roi = ValidROI(*roi_xyxy)
    post_profiler = StageProfiler(profile_enabled)
    proposals = proposals_from_anomaly_map(amap, roi, cfg.postprocess, profiler=post_profiler)
    with post_profiler.measure("dark_blob"):
        dark_blob_proposals = dark_blob_supplement_proposals(gray, roi, cfg.postprocess)
    if dark_blob_proposals:
        proposals = combine_with_supplement_proposals(
            proposals,
            dark_blob_proposals,
            cfg.postprocess,
            profiler=post_profiler,
        )
    timing = merge_stage_timings_ms(timing, post_profiler.snapshot_ms())

    image_id = image_path.stem
    proposal_cfg = cfg.postprocess["proposal"]
    default_padding = int(proposal_cfg.get("padding_px", 24))
    outputs = _postprocess_output_flags(cfg)
    heatmap_path = out_dir / "heatmaps" / f"{image_id}.png" if outputs["save_heatmaps"] else None
    overlay_path = out_dir / "overlays" / f"{image_id}.png" if outputs["save_overlay"] else None
    draw_profiler = StageProfiler(profile_enabled)
    if heatmap_path is not None or overlay_path is not None:
        with draw_profiler.measure("draw"):
            if heatmap_path is not None:
                _save_heatmap(heatmap_path, amap)
            if overlay_path is not None:
                _save_overlay(overlay_path, gray, amap, proposals)
    timing = merge_stage_timings_ms(timing, draw_profiler.snapshot_ms())

    rows: list[dict] = []
    if not proposals:
        rows.append(_proposal_row(image_path, image_id, roi_xyxy, None, 0, None, None, heatmap_path, default_padding))
        if return_timing:
            return rows, timing
        return rows

    rgb: np.ndarray | None = None
    crop_profiler = StageProfiler(profile_enabled)
    for i, proposal in enumerate(proposals):
        padding = adaptive_padding_for_bbox(proposal.bbox_xyxy, proposal_cfg)
        proposal_id = f"{image_id}_p{i:02d}"
        crop_path = out_dir / "crops" / f"{image_id}_p{i:02d}.jpg" if outputs["save_crops"] else None
        mask_path = out_dir / "masks" / f"{image_id}_p{i:02d}.png" if outputs["save_masks"] else None
        with crop_profiler.measure("crop"):
            if crop_path is not None or crop_images is not None:
                if rgb is None:
                    rgb = gray_to_rgb(gray)
                crop_bbox_xyxy = expand_bbox(proposal.bbox_xyxy, padding, (gray.shape[1], gray.shape[0]), clip_xyxy=roi_xyxy)
                crop_arr = crop_rgb(rgb, crop_bbox_xyxy)
                if crop_arr.size == 0:
                    raise ValueError(f"Empty crop for proposal_id={proposal_id}, bbox={proposal.bbox_xyxy}")
                if crop_path is not None:
                    save_rgb(crop_path, crop_arr)
                if crop_images is not None:
                    crop_images[proposal_id] = crop_arr
            else:
                crop_bbox_xyxy = expand_bbox(proposal.bbox_xyxy, padding, (gray.shape[1], gray.shape[0]), clip_xyxy=roi_xyxy)
            if mask_path is not None:
                _save_proposal_mask(
                    mask_path,
                    amap,
                    proposal.bbox_xyxy,
                    padding,
                    cfg.postprocess["threshold"].get("min_score", 0.4),
                    clip_xyxy=roi_xyxy,
                )
        rows.append(
            _proposal_row(
                image_path,
                image_id,
                roi_xyxy,
                proposal,
                i,
                crop_path,
                mask_path,
                heatmap_path,
                padding,
                crop_bbox_xyxy,
            )
        )
    timing = merge_stage_timings_ms(timing, crop_profiler.snapshot_ms())
    if return_timing:
        return rows, timing
    return rows


def run_infer_folder(
    cfg: Config,
    checkpoint: str | Path | None,
    memory_bank: str | Path | None,
    input_dir: str | Path,
    out_dir: str | Path,
) -> Path:
    if memory_bank is None:
        raise ValueError("--memory-bank is required")
    memory, meta = load_memory_bank(memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    input_dir = Path(input_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(input_dir.glob(cfg.data.image_glob))
    rows: list[dict] = []
    for path in paths:
        rows.extend(infer_one_image(cfg, engine, path, out_dir))
    manifest_path = out_dir / "proposals.jsonl"
    write_jsonl(manifest_path, rows)
    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "infer_folder",
            "input_dir": str(input_dir),
            "out_dir": str(out_dir),
            "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
            "checkpoint_hash": file_sha256(checkpoint) if checkpoint else None,
            "memory_bank": str(Path(memory_bank).resolve()) if memory_bank else None,
            "memory_bank_hash": file_sha256(memory_bank) if memory_bank else None,
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata": _memory_meta_for_json(meta),
            "image_count": len(paths),
            "proposal_rows": len(rows),
        },
    )
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / "infer.log").write_text(
        f"images={len(paths)}\nproposal_rows={len(rows)}\nmanifest={manifest_path.resolve()}\n",
        encoding="utf-8",
    )
    return manifest_path


def run_infer_image(
    cfg: Config,
    checkpoint: str | Path | None,
    memory_bank: str | Path | None,
    image: str | Path,
    out_dir: str | Path,
) -> Path:
    if memory_bank is None:
        raise ValueError("--memory-bank is required")
    memory, meta = load_memory_bank(memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    out_dir = Path(out_dir).resolve()
    rows = infer_one_image(cfg, engine, image, out_dir)
    manifest_path = out_dir / "proposals.jsonl"
    write_jsonl(manifest_path, rows)
    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "infer_image",
            "image": str(Path(image).resolve()),
            "out_dir": str(out_dir),
            "checkpoint": str(Path(checkpoint).resolve()) if checkpoint else None,
            "checkpoint_hash": file_sha256(checkpoint) if checkpoint else None,
            "memory_bank": str(Path(memory_bank).resolve()) if memory_bank else None,
            "memory_bank_hash": file_sha256(memory_bank) if memory_bank else None,
            "memory_vectors": int(memory.shape[0]),
            "memory_embedding_dim": int(memory.shape[1]),
            "memory_metadata": _memory_meta_for_json(meta),
            "proposal_rows": len(rows),
        },
    )
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / "infer.log").write_text(
        f"image={Path(image).resolve()}\nproposal_rows={len(rows)}\nmanifest={manifest_path.resolve()}\n",
        encoding="utf-8",
    )
    return manifest_path
