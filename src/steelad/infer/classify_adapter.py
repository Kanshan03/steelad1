from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from steelad.utils.jsonl import read_jsonl, write_jsonl
from steelad.utils.metadata import write_run_metadata
from steelad.utils.profiling import StageProfiler, normalize_stage_timing_ms

ImageInput = str | Path | Image.Image | np.ndarray


@dataclass
class _ClassificationResult:
    class_id: int
    class_name: str
    confidence: float
    top_k_results: list[dict[str, Any]]
    inference_time_ms: float


@dataclass
class _BatchClassificationResult:
    results: list[_ClassificationResult]
    total_images: int
    failed_images: list[str]
    total_time_ms: float
    stage_timing_ms: dict[str, float] | None = None


def _normalize_class_names_path(path: str | Path | None, output_path: str | Path) -> str | None:
    if path is None:
        return None
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return str(path)
    if isinstance(data, dict):
        if "class_names" in data and isinstance(data["class_names"], list):
            normalized = Path(output_path).parent / "_classifier_class_names.normalized.json"
            normalized.parent.mkdir(parents=True, exist_ok=True)
            normalized.write_text(json.dumps(data["class_names"], ensure_ascii=False, indent=2), encoding="utf-8")
            return str(normalized)
        if all(str(key).isdigit() for key in data):
            return str(path)
    return str(path)


def _load_class_names(path: str | Path | None, checkpoint_payload: dict[str, Any] | None = None) -> list[str]:
    if path is not None:
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [str(item) for item in data]
        if isinstance(data, dict):
            if isinstance(data.get("class_names"), list):
                return [str(item) for item in data["class_names"]]
            if all(str(key).isdigit() for key in data):
                return [str(data[key]) for key in sorted(data, key=lambda value: int(str(value)))]
    if checkpoint_payload and isinstance(checkpoint_payload.get("class_names"), list):
        return [str(item) for item in checkpoint_payload["class_names"]]
    raise ValueError("Unable to load class names for classifier fallback")


def _checkpoint_state_dict(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        if "state_dict" in payload:
            state = payload["state_dict"]
        elif "model_state_dict" in payload:
            state = payload["model_state_dict"]
        else:
            state = payload
    else:
        raise ValueError("Timm fallback expects a checkpoint dictionary")
    out = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        out[key] = value
    return out


def _image_label(image: ImageInput) -> str:
    if isinstance(image, (str, Path)):
        return str(image)
    return f"in_memory:{id(image)}"


def _to_pil_rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        arr = np.asarray(image)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB crop array, got {arr.shape}")
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")
    return Image.open(image).convert("RGB")


def _jpeg_roundtrip_pil(image: Image.Image, quality: int = 95) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB").copy()


class _TimmCheckpointClassifier:
    def __init__(self, classifier_cfg: dict[str, Any], class_names_path: str | None):
        import timm

        self.model_path = Path(classifier_cfg["model_path"])
        payload = torch.load(self.model_path, map_location="cpu", weights_only=False)
        architecture = classifier_cfg.get("model_architecture") or payload.get("model_name")
        if not architecture:
            raise ValueError("Timm fallback requires model_architecture or checkpoint model_name")
        self.class_names = _load_class_names(class_names_path, payload)
        self.device = torch.device(
            classifier_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu"
        )
        input_size = classifier_cfg.get("input_size") or payload.get("input_size") or [224, 224]
        if isinstance(input_size, int):
            input_size = [input_size, input_size]
        self.input_hw = (int(input_size[0]), int(input_size[1]))
        self.mean = torch.tensor(payload.get("mean") or [0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(payload.get("std") or [0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        self.top_k = int(classifier_cfg.get("top_k", 5))
        self.half_precision = bool(classifier_cfg.get("half_precision", False)) and self.device.type == "cuda"

        self.model = timm.create_model(architecture, pretrained=False, num_classes=len(self.class_names))
        self.model.load_state_dict(_checkpoint_state_dict(payload), strict=True)
        self.model.to(self.device).eval()
        if self.half_precision:
            self.model.half()

    def _load_tensor(self, image: ImageInput) -> torch.Tensor:
        h, w = self.input_hw
        img = _to_pil_rgb(image).resize((w, h), Image.Resampling.BILINEAR)
        arr_np = np.asarray(img, dtype=np.uint8)
        arr = torch.from_numpy(arr_np.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
        x = (arr - self.mean) / self.std
        if self.half_precision:
            x = x.half()
        return x

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def predict_batch(
        self,
        images: list[ImageInput],
        batch_size: int = 32,
        return_top_k: int | None = None,
    ) -> _BatchClassificationResult:
        top_k = min(int(return_top_k or self.top_k), len(self.class_names))
        started = time.perf_counter()
        results: list[_ClassificationResult] = []
        failed_images: list[str] = []
        pending: list[tuple[str, torch.Tensor]] = []
        profiler = StageProfiler(True)

        def flush() -> None:
            if not pending:
                return
            batch_paths = [item[0] for item in pending]
            with profiler.measure("classifier_preprocess"):
                batch = torch.cat([item[1] for item in pending], dim=0).to(self.device, non_blocking=True)
            self._sync()
            batch_started = time.perf_counter()
            logits = self.model(batch)
            self._sync()
            model_elapsed_ms = (time.perf_counter() - batch_started) * 1000.0
            profiler.add_ms("classifier_model", model_elapsed_ms)
            elapsed_ms = model_elapsed_ms / max(len(batch_paths), 1)
            with profiler.measure("classifier_post"):
                probs = torch.softmax(logits.float(), dim=1)
                values, indices = torch.topk(probs, k=top_k, dim=1)
                values_cpu = values.cpu()
                indices_cpu = indices.cpu()
                for row_values, row_indices in zip(values_cpu, indices_cpu, strict=True):
                    top_rows = [
                        {
                            "class_id": int(idx),
                            "class_name": self.class_names[int(idx)],
                            "confidence": float(conf),
                        }
                        for conf, idx in zip(row_values.tolist(), row_indices.tolist(), strict=True)
                    ]
                    best = top_rows[0]
                    results.append(
                        _ClassificationResult(
                            class_id=best["class_id"],
                            class_name=best["class_name"],
                            confidence=best["confidence"],
                            top_k_results=top_rows,
                            inference_time_ms=elapsed_ms,
                        )
                    )
            pending.clear()

        for image in images:
            try:
                with profiler.measure("classifier_preprocess"):
                    tensor = self._load_tensor(image)
                pending.append((_image_label(image), tensor))
                if len(pending) >= batch_size:
                    flush()
            except Exception:
                failed_images.append(_image_label(image))
        flush()
        return _BatchClassificationResult(
            results=results,
            total_images=len(images),
            failed_images=failed_images,
            total_time_ms=(time.perf_counter() - started) * 1000.0,
            stage_timing_ms=profiler.snapshot_ms(),
        )


def _create_classifier(module, classifier_cls, classifier_cfg: dict[str, Any], init_kwargs: dict[str, Any], class_names_path: str | None):
    factory = classifier_cfg.get("factory")
    try:
        if factory:
            factory_fn = getattr(module, factory)
            factory_kwargs = dict(init_kwargs)
            model_path = factory_kwargs.pop("model_path")
            return factory_fn(model_path, **factory_kwargs)
        return classifier_cls(**init_kwargs)
    except Exception:
        if not classifier_cfg.get("allow_timm_fallback", False):
            raise
        return _TimmCheckpointClassifier(classifier_cfg, class_names_path)


def classify_proposals_with_external_classifier(
    manifest_path: str | Path,
    output_path: str | Path,
    classifier_cfg: dict[str, Any],
    crop_images: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    total_started = time.perf_counter()
    module_search_path = classifier_cfg.get("module_search_path")
    if module_search_path:
        sys.path.insert(0, str(module_search_path))

    module_name = classifier_cfg.get("module_name", "image_classifier")
    class_name = classifier_cfg.get("class_name", "ImageClassifier")
    module = __import__(module_name, fromlist=[class_name])
    classifier_cls = getattr(module, class_name)

    rows = list(read_jsonl(manifest_path))
    crop_images = crop_images or {}
    requested_input_mode = str(classifier_cfg.get("input_mode", "file")).lower()
    use_in_memory = requested_input_mode in {"in_memory", "memory", "auto"} and bool(crop_images)
    crop_rows: list[dict[str, Any]] = []
    crop_inputs: list[ImageInput] = []
    crop_input_keys: list[str] = []
    in_memory_crop_rows = 0
    jpeg_compat = bool(classifier_cfg.get("in_memory_jpeg_compat", True))
    jpeg_quality = int(classifier_cfg.get("in_memory_jpeg_quality", 95))
    for row in rows:
        if row.get("empty"):
            continue
        proposal_id = row.get("proposal_id")
        if use_in_memory and proposal_id in crop_images:
            crop_image = Image.fromarray(crop_images[str(proposal_id)], mode="RGB")
            if jpeg_compat:
                crop_image = _jpeg_roundtrip_pil(crop_image, quality=jpeg_quality)
            crop_rows.append(row)
            crop_inputs.append(crop_image)
            crop_input_keys.append(str(proposal_id))
            in_memory_crop_rows += 1
            continue
        crop_path = row.get("crop_path")
        if crop_path:
            crop_rows.append(row)
            crop_inputs.append(crop_path)
            crop_input_keys.append(str(crop_path))
    crop_paths = [row["crop_path"] for row in crop_rows if row.get("crop_path")]

    class_names_path = _normalize_class_names_path(classifier_cfg.get("class_names_path"), output_path)
    init_kwargs = {
        "model_path": classifier_cfg["model_path"],
        "class_names_path": class_names_path,
        "model_architecture": classifier_cfg.get("model_architecture", "resnet50"),
        "num_classes": classifier_cfg.get("num_classes"),
        "device": classifier_cfg.get("device", "cuda"),
        "input_size": tuple(classifier_cfg.get("input_size", [224, 224])),
        "top_k": classifier_cfg.get("top_k", 5),
    }
    for key in (
        "use_custom_model",
        "model_class",
        "use_full_model",
        "half_precision",
        "use_inference_mode",
        "enable_cudnn_benchmark",
        "compile_model",
        "compile_options",
        "enable_cuda_graphs",
        "inference_engine",
        "engine_options",
    ):
        if key in classifier_cfg:
            init_kwargs[key] = classifier_cfg[key]

    failed: set[str] = set()
    failed_row_keys: set[str] = set()
    result_by_row_key: dict[str, Any] = {}
    stage_timing_ms = normalize_stage_timing_ms(None)
    classifier_load_ms = 0.0
    predict_total_ms = 0.0
    used_input_mode = "in_memory" if in_memory_crop_rows else "file"
    fell_back_to_file = False
    if crop_inputs:
        load_started = time.perf_counter()
        classifier = _create_classifier(module, classifier_cls, classifier_cfg, init_kwargs, class_names_path)
        classifier_load_ms = (time.perf_counter() - load_started) * 1000.0
        predict_started = time.perf_counter()
        try:
            results = classifier.predict_batch(
                images=crop_inputs,
                batch_size=classifier_cfg.get("batch_size", 32),
                return_top_k=classifier_cfg.get("top_k", 5),
            )
        except Exception:
            if not in_memory_crop_rows or len(crop_paths) != len(crop_rows):
                raise
            crop_inputs = [row["crop_path"] for row in crop_rows]
            crop_input_keys = [str(row["crop_path"]) for row in crop_rows]
            used_input_mode = "file"
            fell_back_to_file = True
            results = classifier.predict_batch(
                images=crop_inputs,
                batch_size=classifier_cfg.get("batch_size", 32),
                return_top_k=classifier_cfg.get("top_k", 5),
            )
        predict_total_ms = (time.perf_counter() - predict_started) * 1000.0
        failed = {str(item) for item in (getattr(results, "failed_images", []) or [])}
        result_iter = iter(getattr(results, "results", []) or [])
        for row, input_key in zip(crop_rows, crop_input_keys, strict=True):
            row_key = str(row.get("proposal_id") or row.get("crop_path"))
            if input_key in failed or str(row.get("crop_path")) in failed:
                failed_row_keys.add(row_key)
                continue
            try:
                result_by_row_key[row_key] = next(result_iter)
            except StopIteration:
                break
        result_stage_timing = getattr(results, "stage_timing_ms", None)
        if result_stage_timing:
            stage_timing_ms = normalize_stage_timing_ms(result_stage_timing)
        else:
            stage_timing_ms["classifier_model_ms"] = predict_total_ms
        stage_timing_ms["classifier_ms"] = predict_total_ms

    out: list[dict] = []
    for row in rows:
        row_key = str(row.get("proposal_id") or row.get("crop_path"))
        if row.get("empty") or row_key not in result_by_row_key and row_key not in failed_row_keys:
            row.update(
                {
                    "classifier_class_id": None,
                    "classifier_class_name": None,
                    "classifier_confidence": None,
                    "classifier_top_k": [],
                    "classifier_error": None,
                }
            )
            out.append(row)
            continue
        if row_key in failed_row_keys:
            row.update(
                {
                    "classifier_class_id": None,
                    "classifier_class_name": None,
                    "classifier_confidence": None,
                    "classifier_top_k": [],
                    "classifier_error": "failed_by_image_classifier",
                }
            )
            out.append(row)
            continue
        result = result_by_row_key.get(row_key)
        if result is None:
            row.update({"classifier_error": "missing_classifier_result"})
            out.append(row)
            continue
        row.update(
            {
                "classifier_class_id": result.class_id,
                "classifier_class_name": result.class_name,
                "classifier_confidence": result.confidence,
                "classifier_top_k": result.top_k_results,
                "classifier_inference_time_ms": result.inference_time_ms,
                "classifier_error": None,
            }
        )
        out.append(row)

    output_path = Path(output_path).resolve()
    write_jsonl(output_path, out)
    write_run_metadata(
        output_path.parent / "classifier_run_metadata.json",
        classifier_cfg,
        extra={
            "stage": "classify_proposals",
            "manifest_path": str(Path(manifest_path).resolve()),
            "output_path": str(output_path),
            "input_rows": len(rows),
            "crop_rows": len(crop_rows),
            "in_memory_crop_rows": in_memory_crop_rows,
            "failed_images": sorted(failed),
            "classifier_model_path": classifier_cfg.get("model_path"),
            "classifier_model_architecture": classifier_cfg.get("model_architecture"),
            "classifier_factory": classifier_cfg.get("factory"),
            "allow_timm_fallback": classifier_cfg.get("allow_timm_fallback", False),
            "batch_size": int(classifier_cfg.get("batch_size", 32)),
            "input_mode_requested": requested_input_mode,
            "input_mode_used": used_input_mode,
            "fell_back_to_file": fell_back_to_file,
            "in_memory_jpeg_compat": jpeg_compat,
            "in_memory_jpeg_quality": jpeg_quality,
            "classifier_load_ms": classifier_load_ms,
            "classifier_predict_ms": predict_total_ms,
            "stage_timing_ms": stage_timing_ms,
        },
    )
    return {
        "input_rows": len(rows),
        "crop_rows": len(crop_rows),
        "in_memory_crop_rows": in_memory_crop_rows,
        "failed_images": sorted(failed),
        "batch_size": int(classifier_cfg.get("batch_size", 32)),
        "input_mode_requested": requested_input_mode,
        "input_mode_used": used_input_mode,
        "fell_back_to_file": fell_back_to_file,
        "in_memory_jpeg_compat": jpeg_compat,
        "in_memory_jpeg_quality": jpeg_quality,
        "classifier_load_ms": classifier_load_ms,
        "classifier_predict_ms": predict_total_ms,
        "total_ms": (time.perf_counter() - total_started) * 1000.0,
        "stage_timing_ms": stage_timing_ms,
    }
