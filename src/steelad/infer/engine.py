from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from steelad.config import Config
from steelad.data.image_io import gray_to_rgb, load_gray, save_gray, save_rgb
from steelad.data.roi import ValidROI, detect_valid_roi
from steelad.data.tiling import (
    extract_tile,
    filter_tiles_by_x_intervals,
    generate_horizontal_tiles,
    merge_anomaly_tile_tensors,
    merge_anomaly_tiles,
    merge_x_intervals,
)
from steelad.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from steelad.models.backbone import build_backbone_from_config, load_backbone_checkpoint
from steelad.models.embedding_backend import (
    CompareEmbeddingBackend,
    PyTorchEmbeddingBackend,
    TensorRTEmbeddingBackend,
)
from steelad.models.feature_pool import patch_grid_shape_from_image_hw
from steelad.patchcore.anomaly_map import (
    AuxiliaryGpuWorkspace,
    gray_roi_tensor,
    map_rebuild_backend_for_device,
    patch_scores_to_anomaly_map_tensors,
    patch_scores_to_anomaly_maps,
    photometric_anomaly_crop,
    photometric_anomaly_crop_tensor,
    photometric_anomaly_crop_torch,
    robust_normalize_map,
    robust_normalize_map_torch,
    small_contrast_anomaly_crop,
    small_contrast_anomaly_crop_tensor,
    small_contrast_anomaly_crop_torch,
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
from steelad.utils.array_stats import linear_quantile
from steelad.utils.jsonl import serialize_jsonl, write_jsonl
from steelad.utils.metadata import file_sha256, write_run_metadata
from steelad.utils.profiling import StageProfiler, merge_stage_timings_ms


def _manifest_path(path: Path | None) -> str | None:
    if path is None:
        return None
    return str(path.resolve())


def _memory_meta_for_json(meta: dict) -> dict:
    return {key: value for key, value in meta.items() if key != "memory"}


def _format_actual_backend(backends: set[str], default: str) -> str:
    if not backends:
        return default
    if len(backends) == 1:
        return next(iter(backends))
    return "mixed:" + ",".join(sorted(backends))


def _fallback_reason_text(event: dict[str, object]) -> str:
    backend = event.get("backend", "backend")
    requested = event.get("requested", "unknown")
    actual = event.get("actual", "unknown")
    reason = event.get("reason", "")
    return f"{backend}: {requested} -> {actual}: {reason}"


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


def _fuse_auxiliary_crop_tensor(
    fused: torch.Tensor,
    auxiliary_crop: torch.Tensor,
    roi: ValidROI,
    cfg: dict,
    label: str,
) -> torch.Tensor:
    if auxiliary_crop.numel() == 0:
        return fused
    target = fused[roi.y1 : roi.y2, roi.x1 : roi.x2]
    weighted = auxiliary_crop * float(cfg.get("fuse_weight", 1.0))
    fuse_mode = cfg.get("fuse", "max")
    if fuse_mode == "max":
        torch.maximum(target, weighted, out=target)
        return fused
    if fuse_mode == "add":
        target.add_(weighted)
        return fused
    raise ValueError(f"Unsupported {label} anomaly fuse mode: {fuse_mode}")


def _scale_key(scale: dict) -> str:
    name = str(scale.get("name", "")).strip().lower().replace("_", "x")
    if name in {"512", "512x512"}:
        return "512x512"
    if name in {"768", "768x512", "512x768"}:
        return "768x512"
    tile_wh = scale.get("tile_wh")
    if isinstance(tile_wh, (list, tuple)) and tile_wh:
        tile_w = int(tile_wh[0])
        if tile_w == 512:
            return "512x512"
        if tile_w == 768:
            return "768x512"
    return name


def _canonical_tile_strategy(strategy: str | None) -> str:
    text = str(strategy or "full_dual_scale").strip().lower().replace("-", "_")
    aliases = {
        "baseline": "full_dual_scale",
        "dual": "full_dual_scale",
        "dual_full": "full_dual_scale",
        "full": "full_dual_scale",
        "full_dual": "full_dual_scale",
        "a0": "full_dual_scale",
        "512": "only_512",
        "512_only": "only_512",
        "a1": "only_512",
        "768": "only_768",
        "768_only": "only_768",
        "a2": "only_768",
        "a3": "refine_512_768",
        "512_full_768_refine": "refine_512_768",
        "refine": "refine_512_768",
        "a4": "gray_prefilter_dual",
        "gray_prefilter": "gray_prefilter_dual",
    }
    return aliases.get(text, text)


def _risk_crop_to_intervals(
    risk_crop: np.ndarray,
    roi: ValidROI,
    image_width: int,
    cfg: dict,
) -> list[tuple[int, int]]:
    if risk_crop.size == 0:
        return []

    column_scores = np.asarray(risk_crop, dtype=np.float32).max(axis=0)
    if column_scores.size == 0:
        return []
    quantile = float(cfg.get("risk_column_quantile", cfg.get("column_quantile", 0.90)))
    min_score = float(cfg.get("risk_min_score", cfg.get("min_score", 0.10)))
    threshold = max(min_score, linear_quantile(column_scores, quantile))
    mask = column_scores >= threshold

    min_width = max(1, int(cfg.get("min_interval_width_px", 4)))
    expand = max(0, int(cfg.get("expand_px", 384)))
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for offset, selected in enumerate(mask.tolist()):
        if selected and start is None:
            start = offset
        elif not selected and start is not None:
            if offset - start >= min_width:
                intervals.append((roi.x1 + start - expand, roi.x1 + offset + expand))
            start = None
    if start is not None and len(mask) - start >= min_width:
        intervals.append((roi.x1 + start - expand, roi.x1 + len(mask) + expand))
    return merge_x_intervals(intervals, roi.x1, min(roi.x2, image_width))


def _full_map_from_roi_crop(shape_hw: tuple[int, int], roi: ValidROI, crop: np.ndarray) -> np.ndarray:
    out = np.zeros(shape_hw, dtype=np.float32)
    if crop.size:
        out[roi.y1 : roi.y2, roi.x1 : roi.x2] = crop
    return out


def _tensor_map_to_numpy(amap: torch.Tensor) -> np.ndarray:
    return amap.detach().cpu().numpy().astype(np.float32, copy=False)


def _map_to_numpy(amap: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(amap, torch.Tensor):
        return _tensor_map_to_numpy(amap)
    return amap


def _maps_are_tensors(maps: list[np.ndarray | torch.Tensor]) -> bool:
    return bool(maps) and all(isinstance(amap, torch.Tensor) for amap in maps)


def _gray_risk_crop(gray: np.ndarray, roi: ValidROI, cfg: dict) -> np.ndarray:
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    if crop.size == 0:
        return crop

    sigma = float(cfg.get("background_sigma", 31.0))
    if sigma > 0:
        background = cv2.GaussianBlur(
            crop,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT101,
        )
    else:
        background = crop
    residual = np.abs(crop - background).astype(np.float32)

    kernel_px = max(3, int(cfg.get("small_kernel_px", 17)))
    kernel_px += 1 - kernel_px % 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    bright = cv2.morphologyEx(crop, cv2.MORPH_TOPHAT, kernel)
    dark = cv2.morphologyEx(crop, cv2.MORPH_BLACKHAT, kernel)
    residual = np.maximum(residual, np.maximum(bright, dark)).astype(np.float32)

    if residual.size == 0:
        return residual
    lo = linear_quantile(residual, float(cfg.get("low_quantile", 0.50)))
    hi = linear_quantile(residual, float(cfg.get("high_quantile", 0.995)))
    return np.maximum((residual - lo) / max(hi - lo, 1e-6), 0.0).astype(np.float32)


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
        runtime_cfg = dict(cfg.runtime)
        self.feature_backend_requested = str(runtime_cfg.get("feature_backend", "pytorch")).lower()
        if bool(runtime_cfg.get("compare_trt_pytorch", False)):
            self.feature_backend_requested = "compare"
        self.feature_backend = self._build_feature_backend()
        self.knn_cfg = dict(cfg.patchcore.get("knn", {}))
        self.knn_backend = str(self.knn_cfg.get("backend", "cdist")).lower()
        self.knn_fallback_backend = str(self.knn_cfg.get("fallback_backend", "normalized_gemm")).lower()
        self.knn_fallback_on_error = bool(self.knn_cfg.get("fallback_on_error", True))
        self.knn_cfg.setdefault("backend", self.knn_backend)
        self.knn_cfg.setdefault("fallback_backend", self.knn_fallback_backend)
        self.knn_cfg.setdefault("fallback_on_error", self.knn_fallback_on_error)
        self.knn_fallback_count = 0
        self._backend_actual: dict[str, set[str]] = {
            "knn": set(),
            "map_rebuild": set(),
            "aux_map": set(),
            "dark_blob": set(),
        }
        self._fallback_events: list[dict[str, object]] = []
        self.memory = self._prepare_memory(memory)
        self.memory_t = (
            self.memory.t().contiguous()
            if self._knn_backend_uses_memory_t(self.knn_backend)
            or self._knn_backend_uses_memory_t(self.knn_fallback_backend)
            else None
        )
        self.map_rebuild_backend = str(
            cfg.patchcore.get("anomaly_map", {}).get("rebuild_backend", "cpu_scipy")
        ).lower()
        self.map_rebuild_fallback_on_error = bool(
            cfg.patchcore.get("anomaly_map", {}).get("fallback_on_error", True)
        )
        self.map_rebuild_fallback_count = 0
        self.aux_map_backend = str(cfg.runtime.get("aux_map_backend", "cv2")).lower()
        self.aux_map_fallback_on_error = bool(cfg.runtime.get("aux_map_fallback_on_error", True))
        self.aux_map_fallback_count = 0
        self.shared_gray_roi_tensor = bool(cfg.runtime.get("shared_gray_roi_tensor", False))
        self.aux_keep_on_gpu = bool(cfg.runtime.get("aux_keep_on_gpu", False))
        self.aux_workspace_reuse = bool(cfg.runtime.get("aux_workspace_reuse", False))
        self.morph_backend = str(cfg.runtime.get("morph_backend", "torch_reference")).lower()
        if self.morph_backend != "torch_reference":
            raise ValueError(f"Unsupported exact morphology backend: {self.morph_backend}")
        self._aux_gpu_workspace = AuxiliaryGpuWorkspace() if self.aux_workspace_reuse else None
        self._current_gray_roi_gpu: torch.Tensor | None = None
        self.dark_blob_backend = str(cfg.postprocess.get("dark_blob", {}).get("backend", "cv2")).lower()
        self.dark_blob_fallback_count = 0
        self._tile_tensor_buffers = _TileTensorBatchBuffers(
            self.device,
            pin_memory=bool(cfg.hardware.pin_memory),
        )
        self.last_stage_timing_ms: dict[str, float] | None = None
        self.last_tile_stats: dict[str, object] = {}

    @staticmethod
    def _knn_backend_uses_memory_t(backend: str) -> bool:
        return str(backend).lower() in {"normalized_gemm", "fp16_gemm_stream_top1"}

    def _record_backend_actual(self, backend_key: str, backend_name: str) -> None:
        self._backend_actual.setdefault(backend_key, set()).add(str(backend_name).lower())

    def _record_fallback(self, backend_key: str, requested: str, actual: str, reason: str) -> None:
        event = {
            "backend": backend_key,
            "requested": str(requested).lower(),
            "actual": str(actual).lower(),
            "reason": reason,
        }
        self._fallback_events.append(event)
        self._record_backend_actual(backend_key, str(actual).lower())

    def _actual_backend(self, backend_key: str, requested: str) -> str:
        return _format_actual_backend(self._backend_actual.get(backend_key, set()), str(requested).lower())

    def _feature_backend_actual(self) -> str:
        actual_backend = getattr(self.feature_backend, "actual_backend", None)
        if callable(actual_backend):
            return str(actual_backend())
        return self.feature_backend_requested

    def _all_fallback_events(self) -> list[dict[str, object]]:
        events = list(getattr(self.feature_backend, "fallback_events", []))
        events.extend(self._fallback_events)
        return events

    def backend_observability(self, *, speed_sensitive: bool = False) -> dict[str, object]:
        events = self._all_fallback_events()
        fallback_reasons: list[str] = []
        seen: set[str] = set()
        for event in events:
            reason = _fallback_reason_text(event)
            if reason not in seen:
                fallback_reasons.append(reason)
                seen.add(reason)
        fallback_count = len(events)
        return {
            "feature_backend_requested": self.feature_backend_requested,
            "feature_backend_actual": self._feature_backend_actual(),
            "knn_backend_requested": self.knn_backend,
            "knn_backend_actual": self._actual_backend("knn", self.knn_backend),
            "map_rebuild_backend_requested": self.map_rebuild_backend,
            "map_rebuild_backend_actual": self._actual_backend("map_rebuild", self.map_rebuild_backend),
            "aux_map_backend_requested": self.aux_map_backend,
            "aux_map_backend_actual": self._actual_backend("aux_map", self.aux_map_backend),
            "dark_blob_backend_requested": self.dark_blob_backend,
            "dark_blob_backend_actual": self._actual_backend("dark_blob", self.dark_blob_backend),
            "shared_gray_roi_tensor": bool(getattr(self, "shared_gray_roi_tensor", False)),
            "aux_keep_on_gpu": bool(getattr(self, "aux_keep_on_gpu", False)),
            "aux_workspace_reuse": bool(getattr(self, "aux_workspace_reuse", False)),
            "morph_backend_requested": str(getattr(self, "morph_backend", "torch_reference")),
            "morph_backend_actual": "torch_reference",
            "fallback_count": fallback_count,
            "fallback_reasons": fallback_reasons,
            "fallback_events": events,
            "degraded_fast_path": fallback_count > 0,
            "profile_invalid_for_speed": bool(speed_sensitive and fallback_count > 0),
        }

    def _build_feature_backend(self):
        pytorch_backend = PyTorchEmbeddingBackend(
            self.backbone,
            normalize=self.cfg.model.get("normalize_embedding", True),
        )
        runtime_cfg = dict(self.cfg.runtime)
        backend_name = self.feature_backend_requested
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
        if (
            self._knn_backend_uses_memory_t(self.knn_backend)
            and dtype_name in {"fp16", "float16", "half"}
            and self.device.type == "cuda"
        ):
            return memory.to(self.device, dtype=torch.float16)
        return memory.to(self.device, dtype=torch.float32)

    def _profile_enabled(self, profile_timing: bool | None) -> bool:
        if profile_timing is not None:
            return bool(profile_timing)
        return bool(self.cfg.runtime.get("profile_timing", False))

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _tile_strategy(self) -> str:
        return _canonical_tile_strategy(self.cfg.tiling.get("strategy", "full_dual_scale"))

    def _scale_by_key(self) -> dict[str, dict]:
        return {_scale_key(scale): scale for scale in self.cfg.tiling["scales"]}

    def _use_gpu_map_rebuild(self) -> bool:
        actual, reason = map_rebuild_backend_for_device(self.map_rebuild_backend, self.device.type)
        if reason is not None:
            if not self.map_rebuild_fallback_on_error:
                raise RuntimeError(reason)
            self.map_rebuild_fallback_count += 1
            self._record_fallback("map_rebuild", self.map_rebuild_backend, actual, reason)
            return False
        if actual in {"gpu_fused", "torch_gpu"}:
            return True
        self._record_backend_actual("map_rebuild", actual)
        return False

    def _use_torch_aux_maps(self) -> bool:
        if self.aux_map_backend not in {"torch", "torch_gpu", "gpu"}:
            self._record_backend_actual("aux_map", self.aux_map_backend)
            return False
        if self.device.type == "cuda":
            return True
        reason = f"{self.aux_map_backend} requires CUDA device; using cv2"
        if not self.aux_map_fallback_on_error:
            raise RuntimeError(reason)
        self.aux_map_fallback_count += 1
        self._record_fallback("aux_map", self.aux_map_backend, "cv2", reason)
        return False

    def _knn_scores(self, embeddings: torch.Tensor, batch_size: int, patch_count: int, embedding_dim: int) -> torch.Tensor:
        query = embeddings.reshape(batch_size * patch_count, embedding_dim)
        backend_status: dict[str, object] = {}
        dist, _idx = knn_l2_scores(query, self.memory, memory_t=self.memory_t, backend_status=backend_status, **self.knn_cfg)
        actual = str(backend_status.get("actual", self.knn_backend))
        fallback_count = int(backend_status.get("fallback_count", 0))
        if fallback_count:
            self.knn_fallback_count += fallback_count
            for reason in backend_status.get("fallback_reasons", []):
                self._record_fallback("knn", self.knn_backend, actual, str(reason))
        else:
            self._record_backend_actual("knn", actual)
        return dist[:, 0].reshape(batch_size, patch_count)

    def _patch_scores_to_tile_maps(
        self,
        patch_scores: torch.Tensor,
        grid_hw: tuple[int, int],
        out_hw: tuple[int, int],
        gaussian_sigma: float,
        use_gpu_rebuild: bool,
    ) -> list[np.ndarray | torch.Tensor]:
        if use_gpu_rebuild:
            try:
                maps = patch_scores_to_anomaly_map_tensors(
                    patch_scores,
                    grid_hw=grid_hw,
                    out_hw=out_hw,
                    gaussian_sigma=gaussian_sigma,
                    cache_workspace=self.aux_workspace_reuse,
                )
                self._record_backend_actual("map_rebuild", self.map_rebuild_backend)
                return [maps[index] for index in range(maps.shape[0])]
            except Exception as exc:
                if not self.map_rebuild_fallback_on_error:
                    raise
                self.map_rebuild_fallback_count += 1
                self._record_fallback(
                    "map_rebuild",
                    self.map_rebuild_backend,
                    "cpu_scipy",
                    f"{type(exc).__name__}: {exc}",
                )
        self._record_backend_actual("map_rebuild", "cpu_scipy")
        return patch_scores_to_anomaly_maps(
            patch_scores,
            grid_hw=grid_hw,
            out_hw=out_hw,
            gaussian_sigma=gaussian_sigma,
        )

    def _merge_tile_maps(
        self,
        tile_maps: list[np.ndarray | torch.Tensor],
        tiles: list,
        out_hw: tuple[int, int],
        fuse: str,
    ) -> np.ndarray | torch.Tensor:
        if _maps_are_tensors(tile_maps):
            tensor_maps = [amap for amap in tile_maps if isinstance(amap, torch.Tensor)]
            return merge_anomaly_tile_tensors(tensor_maps, tiles, out_hw, fuse=fuse)
        numpy_maps = [_map_to_numpy(amap) for amap in tile_maps]
        return merge_anomaly_tiles(numpy_maps, tiles, out_hw, fuse=fuse)

    def _infer_scale_map(
        self,
        gray: np.ndarray,
        image_hw: tuple[int, int],
        roi: ValidROI,
        scale: dict,
        profiler: StageProfiler,
        intervals: list[tuple[int, int]] | None = None,
        interval_filter_cfg: dict | None = None,
    ) -> tuple[np.ndarray | torch.Tensor | None, dict[str, object]]:
        h, w = image_hw
        tile_wh = tuple(scale["tile_wh"])
        interval_filter_cfg = interval_filter_cfg or {}
        with profiler.measure("tile_extract"):
            all_tiles = generate_horizontal_tiles(
                image_wh=(w, h),
                roi=roi,
                tile_wh=tile_wh,
                stride_xy=tuple(scale["stride_xy"]),
                scale_name=scale["name"],
            )
            tiles = (
                filter_tiles_by_x_intervals(
                    all_tiles,
                    intervals,
                    min_overlap_px=int(
                        interval_filter_cfg.get(
                            "interval_min_overlap_px",
                            self.cfg.tiling.get("interval_min_overlap_px", 1),
                        )
                    ),
                    mode=str(
                        interval_filter_cfg.get(
                            "interval_match",
                            self.cfg.tiling.get("interval_match", "overlap"),
                        )
                    ),
                )
                if intervals is not None
                else all_tiles
            )
            tile_grays = [
                extract_tile(gray, tile, tile_wh, self.cfg.tiling.get("pad_mode", "reflect")) for tile in tiles
            ]

        scale_stats: dict[str, object] = {
            "scale": str(scale["name"]),
            "tile_wh": [int(tile_wh[0]), int(tile_wh[1])],
            "stride_xy": [int(scale["stride_xy"][0]), int(scale["stride_xy"][1])],
            "available_tiles": len(all_tiles),
            "selected_tiles": len(tiles),
            "skipped_tiles": max(0, len(all_tiles) - len(tiles)),
            "intervals": [list(item) for item in intervals] if intervals is not None else None,
            "tile_x1": [int(tile.x1) for tile in tiles],
        }
        if not tiles:
            return None, scale_stats

        tile_maps: list[np.ndarray | torch.Tensor] = []
        use_gpu_rebuild = self._use_gpu_map_rebuild()
        max_batch_tiles = int(self.cfg.tiling.get("max_batch_tiles_per_scale") or len(tiles))
        max_batch_tiles = max(1, max_batch_tiles)
        anomaly_cfg = self.cfg.patchcore["anomaly_map"]
        gaussian_sigma = float(anomaly_cfg.get("gaussian_sigma", 4.0))
        for start in range(0, len(tiles), max_batch_tiles):
            batch_grays = tile_grays[start : start + max_batch_tiles]
            with profiler.measure("tensor_preprocess"):
                buffer_record, cpu_x = self._tile_tensor_buffers.prepare_cpu(
                    batch_grays,
                    scale_name=str(scale["name"]),
                    tile_wh=tile_wh,
                    max_batch=max_batch_tiles,
                )
            with profiler.measure_gpu("h2d"):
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
            with profiler.measure_gpu("knn"):
                patch_scores = self._knn_scores(embeddings, batch_size, patch_count, embedding_dim)
            with profiler.measure_gpu("map_interpolate"):
                tile_maps.extend(
                    self._patch_scores_to_tile_maps(
                        patch_scores,
                        grid_hw=grid_hw,
                        out_hw=(tile_wh[1], tile_wh[0]),
                        gaussian_sigma=gaussian_sigma,
                        use_gpu_rebuild=use_gpu_rebuild,
                    )
                )
        with profiler.measure_gpu("map_merge"):
            scale_map = self._merge_tile_maps(
                tile_maps,
                tiles,
                (h, w),
                fuse=self.cfg.tiling.get("fuse", "max"),
            )
        return scale_map, scale_stats

    def _auxiliary_crops(
        self,
        gray: np.ndarray,
        roi: ValidROI,
        profiler: StageProfiler,
    ) -> dict[str, tuple[np.ndarray | torch.Tensor, dict]]:
        crops: dict[str, tuple[np.ndarray | torch.Tensor, dict]] = {}
        amap_cfg = self.cfg.patchcore.get("anomaly_map", {})
        photometric_cfg = amap_cfg.get("photometric", {})
        small_cfg = amap_cfg.get("small_contrast", {})
        aux_enabled = bool(photometric_cfg.get("enabled", False) or small_cfg.get("enabled", False))
        use_torch_aux = self._use_torch_aux_maps() if aux_enabled else False
        if photometric_cfg.get("enabled", False):
            with profiler.measure_gpu("aux_photometric"):
                if use_torch_aux:
                    try:
                        if self.aux_keep_on_gpu:
                            if self._current_gray_roi_gpu is None:
                                raise RuntimeError("shared gray ROI tensor was not prepared")
                            photometric_crop = photometric_anomaly_crop_tensor(
                                self._current_gray_roi_gpu,
                                gaussian_sigma=float(photometric_cfg.get("gaussian_sigma", 31.0)),
                                dark_weight=float(photometric_cfg.get("dark_weight", 1.0)),
                                bright_weight=float(photometric_cfg.get("bright_weight", 0.6)),
                                low_quantile=float(photometric_cfg.get("low_quantile", 0.5)),
                                high_quantile=float(photometric_cfg.get("high_quantile", 0.995)),
                                cache_workspace=self.aux_workspace_reuse,
                            )
                        else:
                            photometric_crop = photometric_anomaly_crop_torch(
                                gray,
                                roi,
                                gaussian_sigma=float(photometric_cfg.get("gaussian_sigma", 31.0)),
                                dark_weight=float(photometric_cfg.get("dark_weight", 1.0)),
                                bright_weight=float(photometric_cfg.get("bright_weight", 0.6)),
                                low_quantile=float(photometric_cfg.get("low_quantile", 0.5)),
                                high_quantile=float(photometric_cfg.get("high_quantile", 0.995)),
                                device=self.device,
                                gray_roi_gpu=self._current_gray_roi_gpu,
                                cache_workspace=self.aux_workspace_reuse,
                            )
                        crops["photometric"] = (photometric_crop, photometric_cfg)
                        self._record_backend_actual("aux_map", self.aux_map_backend)
                    except Exception as exc:
                        if not self.aux_map_fallback_on_error:
                            raise
                        self.aux_map_fallback_count += 1
                        self._record_fallback(
                            "aux_map",
                            self.aux_map_backend,
                            "cv2",
                            f"{type(exc).__name__}: {exc}",
                        )
                if "photometric" not in crops:
                    crops["photometric"] = (
                        photometric_anomaly_crop(
                            gray,
                            roi,
                            gaussian_sigma=float(photometric_cfg.get("gaussian_sigma", 31.0)),
                            dark_weight=float(photometric_cfg.get("dark_weight", 1.0)),
                            bright_weight=float(photometric_cfg.get("bright_weight", 0.6)),
                            low_quantile=float(photometric_cfg.get("low_quantile", 0.5)),
                            high_quantile=float(photometric_cfg.get("high_quantile", 0.995)),
                        ),
                        photometric_cfg,
                    )
        if small_cfg.get("enabled", False):
            with profiler.measure_gpu("aux_small_contrast"):
                if use_torch_aux:
                    try:
                        if self.aux_keep_on_gpu:
                            if self._current_gray_roi_gpu is None:
                                raise RuntimeError("shared gray ROI tensor was not prepared")
                            small_crop = small_contrast_anomaly_crop_tensor(
                                self._current_gray_roi_gpu,
                                kernel_px=int(small_cfg.get("kernel_px", 17)),
                                dark_weight=float(small_cfg.get("dark_weight", 0.8)),
                                bright_weight=float(small_cfg.get("bright_weight", 1.0)),
                                low_quantile=float(small_cfg.get("low_quantile", 0.5)),
                                high_quantile=float(small_cfg.get("high_quantile", 0.995)),
                                workspace=self._aux_gpu_workspace,
                            )
                        else:
                            small_crop = small_contrast_anomaly_crop_torch(
                                gray,
                                roi,
                                kernel_px=int(small_cfg.get("kernel_px", 17)),
                                dark_weight=float(small_cfg.get("dark_weight", 0.8)),
                                bright_weight=float(small_cfg.get("bright_weight", 1.0)),
                                low_quantile=float(small_cfg.get("low_quantile", 0.5)),
                                high_quantile=float(small_cfg.get("high_quantile", 0.995)),
                                device=self.device,
                                gray_roi_gpu=self._current_gray_roi_gpu,
                                workspace=self._aux_gpu_workspace,
                            )
                        crops["small_contrast"] = (small_crop, small_cfg)
                        self._record_backend_actual("aux_map", self.aux_map_backend)
                    except Exception as exc:
                        if not self.aux_map_fallback_on_error:
                            raise
                        self.aux_map_fallback_count += 1
                        self._record_fallback(
                            "aux_map",
                            self.aux_map_backend,
                            "cv2",
                            f"{type(exc).__name__}: {exc}",
                        )
                if "small_contrast" not in crops:
                    crops["small_contrast"] = (
                        small_contrast_anomaly_crop(
                            gray,
                            roi,
                            kernel_px=int(small_cfg.get("kernel_px", 17)),
                            dark_weight=float(small_cfg.get("dark_weight", 0.8)),
                            bright_weight=float(small_cfg.get("bright_weight", 1.0)),
                            low_quantile=float(small_cfg.get("low_quantile", 0.5)),
                            high_quantile=float(small_cfg.get("high_quantile", 0.995)),
                        ),
                        small_cfg,
                    )
        return crops

    def _apply_auxiliary_crops(
        self,
        fused: np.ndarray | torch.Tensor,
        roi: ValidROI,
        crops: dict[str, tuple[np.ndarray | torch.Tensor, dict]],
    ) -> np.ndarray | torch.Tensor:
        if "photometric" in crops:
            crop, cfg = crops["photometric"]
            if isinstance(fused, torch.Tensor) and isinstance(crop, torch.Tensor):
                fused = _fuse_auxiliary_crop_tensor(fused, crop, roi, cfg, "photometric")
            else:
                fused = _fuse_auxiliary_crop(
                    _map_to_numpy(fused),
                    _map_to_numpy(crop),
                    roi,
                    cfg,
                    "photometric",
                )
        if "small_contrast" in crops:
            crop, cfg = crops["small_contrast"]
            if isinstance(fused, torch.Tensor) and isinstance(crop, torch.Tensor):
                fused = _fuse_auxiliary_crop_tensor(fused, crop, roi, cfg, "small_contrast")
            else:
                fused = _fuse_auxiliary_crop(
                    _map_to_numpy(fused),
                    _map_to_numpy(crop),
                    roi,
                    cfg,
                    "small_contrast",
                )
        return fused

    def dark_blob_supplement_proposals(
        self,
        gray: np.ndarray,
        roi: ValidROI,
        postprocess_cfg: dict,
    ) -> list[Proposal]:
        fallback_events: list[dict[str, object]] = []
        proposals = dark_blob_supplement_proposals(
            gray,
            roi,
            postprocess_cfg,
            fallback_events=fallback_events,
            gray_roi_gpu=self._current_gray_roi_gpu if self.shared_gray_roi_tensor else None,
            cache_workspace=self.aux_workspace_reuse,
        )
        if fallback_events:
            self.dark_blob_fallback_count += len(fallback_events)
            for event in fallback_events:
                self._record_fallback(
                    "dark_blob",
                    str(event.get("requested", self.dark_blob_backend)),
                    str(event.get("actual", "cv2")),
                    str(event.get("reason", "")),
                )
        else:
            self._record_backend_actual("dark_blob", self.dark_blob_backend)
        return proposals

    def _risk_intervals_from_maps(
        self,
        maps: list[np.ndarray],
        roi: ValidROI,
        image_width: int,
        cfg: dict,
    ) -> list[tuple[int, int]]:
        if not maps:
            return []
        risk = np.maximum.reduce(maps)
        crop = risk[roi.y1 : roi.y2, roi.x1 : roi.x2]
        intervals = _risk_crop_to_intervals(crop, roi, image_width, cfg)
        if not intervals and bool(cfg.get("fallback_full_on_empty", True)):
            return [(roi.x1, roi.x2)]
        return intervals

    @torch.inference_mode()
    def infer_image_array(
        self,
        gray: np.ndarray,
        profile_timing: bool | None = None,
        profile_sync: bool = False,
        return_timing: bool = False,
        *,
        prepared_roi: ValidROI | None = None,
    ) -> tuple[np.ndarray, list[int]] | tuple[np.ndarray, list[int], dict[str, float]]:
        profile_enabled = self._profile_enabled(profile_timing)
        profiler = StageProfiler(
            profile_enabled,
            sync=self._sync if profile_sync else None,
            cuda_device=self.device,
            nvtx=profile_enabled,
        )
        h, w = gray.shape
        with profiler.measure("roi"):
            roi = prepared_roi or detect_valid_roi(gray, **self.cfg.roi)

        strategy = self._tile_strategy()
        scales_by_key = self._scale_by_key()
        scale_maps: list[np.ndarray | torch.Tensor] = []
        scale_stats: list[dict[str, object]] = []
        aux_crops: dict[str, tuple[np.ndarray | torch.Tensor, dict]] | None = None
        risk_intervals: list[tuple[int, int]] = []
        self._current_gray_roi_gpu = None
        torch_aux_requested = self.aux_map_backend in {"torch", "torch_gpu", "gpu"}
        torch_dark_requested = self.dark_blob_backend in {"torch", "torch_gpu", "gpu"}
        if self.shared_gray_roi_tensor and self.device.type == "cuda" and (
            torch_aux_requested or torch_dark_requested
        ):
            with profiler.measure_gpu("aux_gray_h2d"):
                self._current_gray_roi_gpu = gray_roi_tensor(gray, roi, self.device)

        if strategy in {"full_dual_scale", "only_512", "only_768", "gray_prefilter_dual"}:
            if strategy == "only_512":
                selected_keys = ["512x512"]
            elif strategy == "only_768":
                selected_keys = ["768x512"]
            else:
                selected_keys = [_scale_key(scale) for scale in self.cfg.tiling["scales"]]

            intervals = None
            prefilter_cfg: dict[str, object] = {}
            if strategy == "gray_prefilter_dual":
                prefilter_cfg = dict(self.cfg.tiling.get("prefilter", {}))
                gray_risk = _gray_risk_crop(gray, roi, prefilter_cfg)
                risk_intervals = _risk_crop_to_intervals(gray_risk, roi, w, prefilter_cfg)
                if not risk_intervals and bool(prefilter_cfg.get("fallback_full_on_empty", True)):
                    risk_intervals = [(roi.x1, roi.x2)]
                intervals = risk_intervals

            for key in selected_keys:
                scale = scales_by_key.get(key)
                if scale is None:
                    continue
                scale_map, stats = self._infer_scale_map(
                    gray,
                    (h, w),
                    roi,
                    scale,
                    profiler,
                    intervals=intervals,
                    interval_filter_cfg=prefilter_cfg,
                )
                scale_stats.append(stats)
                if scale_map is not None:
                    scale_maps.append(scale_map)
        elif strategy == "refine_512_768":
            scale_512 = scales_by_key.get("512x512")
            scale_768 = scales_by_key.get("768x512")
            if scale_512 is None or scale_768 is None:
                raise ValueError("refine_512_768 requires both 512x512 and 768x512 tiling scales")

            scale_map_512, stats_512 = self._infer_scale_map(gray, (h, w), roi, scale_512, profiler)
            scale_stats.append(stats_512)
            if scale_map_512 is not None:
                scale_maps.append(scale_map_512)

            refine_cfg = dict(self.cfg.tiling.get("refine", {}))
            risk_maps: list[np.ndarray] = []
            if scale_map_512 is not None:
                risk_maps.append(robust_normalize_map(_map_to_numpy(scale_map_512)))
            if bool(refine_cfg.get("use_auxiliary", True)):
                aux_crops = self._auxiliary_crops(gray, roi, profiler)
                if "photometric" in aux_crops:
                    risk_maps.append(
                        _full_map_from_roi_crop(
                            (h, w),
                            roi,
                            _map_to_numpy(aux_crops["photometric"][0]),
                        )
                    )
                if "small_contrast" in aux_crops:
                    risk_maps.append(
                        _full_map_from_roi_crop(
                            (h, w),
                            roi,
                            _map_to_numpy(aux_crops["small_contrast"][0]),
                        )
                    )
            risk_intervals = self._risk_intervals_from_maps(risk_maps, roi, w, refine_cfg)
            scale_map_768, stats_768 = self._infer_scale_map(
                gray,
                (h, w),
                roi,
                scale_768,
                profiler,
                intervals=risk_intervals,
                interval_filter_cfg=refine_cfg,
            )
            scale_stats.append(stats_768)
            if scale_map_768 is not None:
                scale_maps.append(scale_map_768)
        else:
            raise ValueError(f"Unsupported tiling.strategy: {strategy}")

        with profiler.measure_gpu("map_merge"):
            if not scale_maps:
                fused = np.zeros((h, w), dtype=np.float32)
            elif _maps_are_tensors(scale_maps):
                tensor_maps = [amap.float() for amap in scale_maps if isinstance(amap, torch.Tensor)]
                fused_tensor = torch.stack(tensor_maps, dim=0).amax(dim=0)
                normalized_tensor = robust_normalize_map_torch(fused_tensor)
                fused = normalized_tensor if self.aux_keep_on_gpu else _tensor_map_to_numpy(normalized_tensor)
            else:
                fused = np.maximum.reduce([_map_to_numpy(amap) for amap in scale_maps])
                fused = robust_normalize_map(fused)
        if aux_crops is None:
            aux_crops = self._auxiliary_crops(gray, roi, profiler)
        with profiler.measure_gpu("aux_fusion"):
            fused = self._apply_auxiliary_crops(fused, roi, aux_crops)
        self.last_tile_stats = {
            "image_shape_hw": [int(h), int(w)],
            "strategy": strategy,
            "knn_backend": self.knn_backend,
            "knn_backend_actual": self._actual_backend("knn", self.knn_backend),
            "knn_fallback_backend": self.knn_fallback_backend,
            "knn_fallback_count": int(self.knn_fallback_count),
            "map_rebuild_backend": self.map_rebuild_backend,
            "map_rebuild_backend_actual": self._actual_backend("map_rebuild", self.map_rebuild_backend),
            "map_rebuild_fallback_count": int(self.map_rebuild_fallback_count),
            "aux_map_backend": self.aux_map_backend,
            "aux_map_backend_actual": self._actual_backend("aux_map", self.aux_map_backend),
            "aux_map_fallback_count": int(self.aux_map_fallback_count),
            "fallback_count": int(self.backend_observability()["fallback_count"]),
            "fallback_reasons": self.backend_observability()["fallback_reasons"],
            "roi_xyxy": roi.as_xyxy(),
            "risk_intervals": [list(item) for item in risk_intervals],
            "scales": scale_stats,
            "total_available_tiles": int(sum(int(item["available_tiles"]) for item in scale_stats)),
            "total_selected_tiles": int(sum(int(item["selected_tiles"]) for item in scale_stats)),
            "total_skipped_tiles": int(sum(int(item["skipped_tiles"]) for item in scale_stats)),
        }
        fused[:, : roi.x1] = 0.0
        fused[:, roi.x2 :] = 0.0
        if isinstance(fused, torch.Tensor):
            with profiler.measure_gpu("aux_d2h"):
                fused = _tensor_map_to_numpy(fused)
        timing = profiler.snapshot_ms() if profile_enabled else None
        self.last_stage_timing_ms = timing
        if return_timing:
            return fused, roi.as_xyxy(), timing or {}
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
            return_timing=profile_enabled,
        )
        if profile_enabled:
            amap, roi_xyxy, array_timing = result
            timing = merge_stage_timings_ms(profiler.snapshot_ms(), array_timing)
        else:
            amap, roi_xyxy = result
            timing = None
        self.last_stage_timing_ms = timing
        if return_timing:
            return amap, roi_xyxy, timing or {}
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


def materialize_crop_images(
    gray: np.ndarray,
    rows: list[dict],
    crop_images: dict[str, np.ndarray] | None = None,
) -> int:
    rgb: np.ndarray | None = None
    materialized = 0
    for row in rows:
        if row.get("empty"):
            continue
        crop_path_value = row.get("crop_path")
        if crop_path_value is None and crop_images is None:
            continue
        crop_bbox = row.get("crop_bbox_xyxy")
        if crop_bbox is None:
            raise ValueError(f"Missing crop bbox for proposal_id={row.get('proposal_id')}")
        if rgb is None:
            rgb = gray_to_rgb(gray)
        crop_arr = crop_rgb(rgb, [int(value) for value in crop_bbox])
        if crop_arr.size == 0:
            raise ValueError(f"Empty crop for proposal_id={row.get('proposal_id')}, bbox={row.get('bbox_xyxy')}")
        if crop_path_value is not None:
            save_rgb(Path(str(crop_path_value)), crop_arr)
        if crop_images is not None:
            crop_images[str(row["proposal_id"])] = crop_arr
        materialized += 1
    return materialized


def infer_one_image(
    cfg: Config,
    engine: PatchCoreInferEngine,
    image_path: str | Path,
    out_dir: str | Path,
    profile_timing: bool | None = None,
    profile_sync: bool = False,
    return_timing: bool = False,
    crop_images: dict[str, np.ndarray] | None = None,
    serialized_jsonl_out: list[str] | None = None,
) -> list[dict] | tuple[list[dict], dict[str, float]]:
    image_path = Path(image_path).resolve()
    out_dir = Path(out_dir).resolve()
    profile_enabled = _config_profile_enabled(cfg, profile_timing)
    boundary_profiler = StageProfiler(profile_enabled)
    read_profiler = StageProfiler(profile_enabled)
    map_timing: dict[str, float] | None = None
    post_timing: dict[str, float] | None = None
    serialized_buffer: str | None = None

    with boundary_profiler.measure("candidate_online"):
        with read_profiler.measure("read_decode"):
            gray = load_gray(image_path)
        if profile_enabled:
            read_profiler.add_ms("read_gray", read_profiler.snapshot_ms()["read_decode_ms"])

        with boundary_profiler.measure("candidate_kernel"):
            map_result = engine.infer_image_array(
                gray,
                profile_timing=profile_enabled,
                profile_sync=profile_sync,
                return_timing=profile_enabled,
            )
            if profile_enabled:
                amap, roi_xyxy, map_timing = map_result
            else:
                amap, roi_xyxy = map_result
            roi = ValidROI(*roi_xyxy)
            post_profiler = StageProfiler(profile_enabled)
            with post_profiler.measure("proposal_finalize"):
                proposals = proposals_from_anomaly_map(amap, roi, cfg.postprocess, profiler=post_profiler)
                with post_profiler.measure("dark_blob"):
                    dark_blob_proposals = engine.dark_blob_supplement_proposals(gray, roi, cfg.postprocess)
                if dark_blob_proposals:
                    proposals = combine_with_supplement_proposals(
                        proposals,
                        dark_blob_proposals,
                        cfg.postprocess,
                        profiler=post_profiler,
                    )

                engine.last_tile_stats.update(engine.backend_observability())
                image_id = image_path.stem
                proposal_cfg = cfg.postprocess["proposal"]
                default_padding = int(proposal_cfg.get("padding_px", 24))
                outputs = _postprocess_output_flags(cfg)
                heatmap_path = out_dir / "heatmaps" / f"{image_id}.png" if outputs["save_heatmaps"] else None
                overlay_path = out_dir / "overlays" / f"{image_id}.png" if outputs["save_overlay"] else None

                rows: list[dict] = []
                if not proposals:
                    rows.append(
                        _proposal_row(
                            image_path,
                            image_id,
                            roi_xyxy,
                            None,
                            0,
                            None,
                            None,
                            heatmap_path,
                            default_padding,
                        )
                    )
                else:
                    for i, proposal in enumerate(proposals):
                        padding = adaptive_padding_for_bbox(proposal.bbox_xyxy, proposal_cfg)
                        crop_path = out_dir / "crops" / f"{image_id}_p{i:02d}.jpg" if outputs["save_crops"] else None
                        mask_path = out_dir / "masks" / f"{image_id}_p{i:02d}.png" if outputs["save_masks"] else None
                        crop_bbox_xyxy = expand_bbox(
                            proposal.bbox_xyxy,
                            padding,
                            (gray.shape[1], gray.shape[0]),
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
            if profile_enabled:
                post_timing = post_profiler.snapshot_ms()

        if profile_enabled or serialized_jsonl_out is not None:
            with boundary_profiler.measure("serialize_json"):
                serialized_buffer = serialize_jsonl(rows)

    timing: dict[str, float] | None
    if profile_enabled:
        timing = merge_stage_timings_ms(
            read_profiler.snapshot_ms(),
            map_timing,
            post_timing,
            boundary_profiler.snapshot_ms(),
        )
        timing["roi_tiling_ms"] = timing["roi_ms"] + timing["tile_extract_ms"]
        timing["candidate_gpu_core_ms"] = sum(
            timing[key]
            for key in (
                "h2d_ms",
                "backbone_ms",
                "embedding_ms",
                "knn_ms",
                "map_interpolate_ms",
                "map_merge_ms",
                "aux_gray_h2d_ms",
                "aux_photometric_ms",
                "aux_small_contrast_ms",
                "aux_fusion_ms",
                "aux_d2h_ms",
            )
        )
        timing["candidate_commit_ms"] = timing["candidate_online_ms"]
    else:
        timing = None

    if serialized_jsonl_out is not None:
        if serialized_buffer is None:
            serialized_buffer = serialize_jsonl(rows)
        serialized_jsonl_out.append(serialized_buffer)

    output_profiler = StageProfiler(profile_enabled)
    with output_profiler.measure("materialize_crop_images"):
        materialize_crop_images(gray, rows, crop_images=crop_images)
    if profile_enabled:
        output_profiler.add_ms(
            "crop",
            output_profiler.snapshot_ms()["materialize_crop_images_ms"],
        )
    with output_profiler.measure("draw"):
        if heatmap_path is not None:
            _save_heatmap(heatmap_path, amap)
        if overlay_path is not None:
            _save_overlay(overlay_path, gray, amap, proposals)
        for row, proposal in zip((row for row in rows if not row.get("empty")), proposals, strict=True):
            mask_path_value = row.get("mask_path")
            if mask_path_value is not None:
                _save_proposal_mask(
                    Path(str(mask_path_value)),
                    amap,
                    proposal.bbox_xyxy,
                    int(row["padding"]),
                    cfg.postprocess["threshold"].get("min_score", 0.4),
                    clip_xyxy=roi_xyxy,
                )
    if profile_enabled:
        assert timing is not None
        timing = merge_stage_timings_ms(timing, output_profiler.snapshot_ms())
    if return_timing:
        return rows, timing or {}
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
            **engine.backend_observability(speed_sensitive=False),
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
            **engine.backend_observability(speed_sensitive=False),
        },
    )
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs" / "infer.log").write_text(
        f"image={Path(image).resolve()}\nproposal_rows={len(rows)}\nmanifest={manifest_path.resolve()}\n",
        encoding="utf-8",
    )
    return manifest_path
