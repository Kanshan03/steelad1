from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import torch
import torch.nn.functional as F

from steelad.models.feature_pool import make_patch_embeddings


def _format_actual_backend(backends: set[str], default: str) -> str:
    if not backends:
        return default
    if len(backends) == 1:
        return next(iter(backends))
    return "mixed:" + ",".join(sorted(backends))


class FeatureExtractorBackend(Protocol):
    def infer_embeddings(
        self,
        x: torch.Tensor,
        scale_name: str,
        profiler: object | None = None,
    ) -> torch.Tensor:
        ...


class PyTorchEmbeddingBackend:
    def __init__(self, backbone: torch.nn.Module, normalize: bool = True):
        self.backbone = backbone
        self.normalize = bool(normalize)
        self.backend_name = "pytorch"
        self.fallback_events: list[dict[str, object]] = []

    def infer_embeddings(
        self,
        x: torch.Tensor,
        scale_name: str,
        profiler: object | None = None,
    ) -> torch.Tensor:
        del scale_name
        if profiler is None:
            features = self.backbone(x)
            return make_patch_embeddings(features, normalize=self.normalize)

        measure_gpu = getattr(profiler, "measure_gpu", profiler.measure)
        with measure_gpu("backbone"):
            features = self.backbone(x)
        with measure_gpu("embedding"):
            return make_patch_embeddings(features, normalize=self.normalize)

    def actual_backend(self) -> str:
        return self.backend_name


@dataclass
class _TensorRTSession:
    engine_path: Path
    engine: object
    context: object
    input_name: str
    output_name: str
    input_dtype: torch.dtype
    output_dtype: torch.dtype
    output_buffers: dict[tuple[int, ...], torch.Tensor] = field(default_factory=dict)
    current_input_shape: tuple[int, ...] | None = None
    current_output_shape: tuple[int, ...] | None = None
    bound_input_ptr: int | None = None
    bound_output_ptr: int | None = None
    set_shape_count: int = 0
    get_shape_count: int = 0
    input_binding_count: int = 0
    output_binding_count: int = 0
    output_allocation_count: int = 0
    inference_count: int = 0


class TensorRTEmbeddingBackend:
    def __init__(
        self,
        engine_paths: dict[str, str | Path | None],
        device: torch.device,
        fallback_backend: FeatureExtractorBackend | None = None,
        fallback_on_error: bool = True,
        reuse_io_buffers: bool = False,
        skip_shape_if_unchanged: bool = False,
        bind_addresses_once: bool = False,
        avoid_redundant_input_ops: bool = False,
    ):
        self.engine_paths = {
            self._normalize_scale_key(key): Path(value)
            for key, value in engine_paths.items()
            if value is not None and str(value).strip()
        }
        self.device = device
        self.fallback_backend = fallback_backend
        self.fallback_on_error = bool(fallback_on_error)
        self.reuse_io_buffers = bool(reuse_io_buffers)
        self.skip_shape_if_unchanged = bool(skip_shape_if_unchanged)
        self.bind_addresses_once = bool(bind_addresses_once)
        self.avoid_redundant_input_ops = bool(avoid_redundant_input_ops)
        self._sessions: dict[str, _TensorRTSession] = {}
        self._shared_output_storage: dict[torch.dtype, torch.Tensor] = {}
        self._keepalive: tuple[torch.Tensor, torch.Tensor] | None = None
        self.last_error: str | None = None
        self.backend_name = "tensorrt"
        self._actual_backends: set[str] = set()
        self.fallback_events: list[dict[str, object]] = []

    @staticmethod
    def _normalize_scale_key(scale_name: str) -> str:
        text = str(scale_name).strip().lower().replace("_", "x")
        if text in {"512", "512x512"}:
            return "512x512"
        if text in {"768", "768x512", "512x768"}:
            return "768x512"
        return text

    def _fallback(
        self,
        x: torch.Tensor,
        scale_name: str,
        profiler: object | None,
        exc: Exception,
    ) -> torch.Tensor:
        self.last_error = f"{type(exc).__name__}: {exc}"
        if self.fallback_on_error and self.fallback_backend is not None:
            actual = str(getattr(self.fallback_backend, "backend_name", "fallback"))
            self._actual_backends.add(actual)
            self.fallback_events.append(
                {
                    "backend": "feature",
                    "scale": self._normalize_scale_key(scale_name),
                    "requested": self.backend_name,
                    "actual": actual,
                    "reason": self.last_error,
                }
            )
            return self.fallback_backend.infer_embeddings(x, scale_name, profiler=profiler)
        raise exc

    def _load_session(self, scale_name: str) -> _TensorRTSession:
        key = self._normalize_scale_key(scale_name)
        session = self._sessions.get(key)
        if session is not None:
            return session
        engine_path = self.engine_paths.get(key)
        if engine_path is None:
            raise FileNotFoundError(f"No TensorRT engine configured for scale={scale_name}")
        if not engine_path.exists():
            raise FileNotFoundError(engine_path)
        if self.device.type != "cuda":
            raise RuntimeError("TensorRTEmbeddingBackend requires a CUDA device")

        import tensorrt as trt

        logger = trt.Logger(trt.Logger.ERROR)
        runtime = trt.Runtime(logger)
        engine_bytes = engine_path.read_bytes()
        engine = runtime.deserialize_cuda_engine(engine_bytes)
        if engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        context = engine.create_execution_context()

        input_name: str | None = None
        output_name: str | None = None
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            mode = engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                input_name = name
            elif mode == trt.TensorIOMode.OUTPUT:
                output_name = name
        if input_name is None or output_name is None:
            raise RuntimeError(f"Expected one TensorRT input and output in {engine_path}")

        session = _TensorRTSession(
            engine_path=engine_path,
            engine=engine,
            context=context,
            input_name=input_name,
            output_name=output_name,
            input_dtype=self._trt_dtype_to_torch(engine.get_tensor_dtype(input_name), trt),
            output_dtype=self._trt_dtype_to_torch(engine.get_tensor_dtype(output_name), trt),
        )
        self._sessions[key] = session
        return session

    @staticmethod
    def _trt_dtype_to_torch(dtype: object, trt: object) -> torch.dtype:
        if dtype == trt.DataType.HALF:
            return torch.float16
        if dtype == trt.DataType.FLOAT:
            return torch.float32
        if dtype == trt.DataType.BF16:
            return torch.bfloat16
        if dtype == trt.DataType.INT32:
            return torch.int32
        if dtype == trt.DataType.INT64:
            return torch.int64
        if dtype == trt.DataType.BOOL:
            return torch.bool
        raise TypeError(f"Unsupported TensorRT dtype: {dtype}")

    def _infer_trt(self, x: torch.Tensor, scale_name: str) -> torch.Tensor:
        session = self._load_session(scale_name)
        if (
            self.avoid_redundant_input_ops
            and x.device == self.device
            and x.dtype == session.input_dtype
            and x.is_contiguous()
        ):
            x_trt = x
        else:
            x_trt = x.to(device=self.device, dtype=session.input_dtype).contiguous()
        shape = tuple(int(v) for v in x_trt.shape)
        shape_unchanged = self.skip_shape_if_unchanged and session.current_input_shape == shape
        if not shape_unchanged:
            if not session.context.set_input_shape(session.input_name, shape):
                raise RuntimeError(f"TensorRT rejected input shape for {scale_name}: {shape}")
            session.set_shape_count += 1
            output_shape = tuple(int(v) for v in session.context.get_tensor_shape(session.output_name))
            session.get_shape_count += 1
            if not output_shape or any(dim < 0 for dim in output_shape):
                raise RuntimeError(f"TensorRT unresolved output shape for {scale_name}: {output_shape}")
            session.current_input_shape = shape
            session.current_output_shape = output_shape
        else:
            output_shape = session.current_output_shape
            if output_shape is None:
                raise RuntimeError(f"TensorRT output shape cache missing for {scale_name}: {shape}")

        output = session.output_buffers.get(output_shape) if self.reuse_io_buffers else None
        if output is None:
            if self.reuse_io_buffers:
                required_elements = 1
                for dimension in output_shape:
                    required_elements *= dimension
                storage = self._shared_output_storage.get(session.output_dtype)
                if storage is None or storage.numel() < required_elements:
                    storage = torch.empty(required_elements, device=self.device, dtype=session.output_dtype)
                    self._shared_output_storage[session.output_dtype] = storage
                    for loaded_session in self._sessions.values():
                        loaded_session.output_buffers.clear()
                output = storage[:required_elements].view(output_shape)
            else:
                output = torch.empty(output_shape, device=self.device, dtype=session.output_dtype)
            session.output_allocation_count += 1
            if self.reuse_io_buffers:
                session.output_buffers[output_shape] = output

        input_ptr = int(x_trt.data_ptr())
        output_ptr = int(output.data_ptr())
        if not self.bind_addresses_once or session.bound_input_ptr != input_ptr:
            if session.context.set_tensor_address(session.input_name, input_ptr) is False:
                raise RuntimeError(f"TensorRT rejected input address for {scale_name}")
            session.bound_input_ptr = input_ptr
            session.input_binding_count += 1
        if not self.bind_addresses_once or session.bound_output_ptr != output_ptr:
            if session.context.set_tensor_address(session.output_name, output_ptr) is False:
                raise RuntimeError(f"TensorRT rejected output address for {scale_name}")
            session.bound_output_ptr = output_ptr
            session.output_binding_count += 1
        stream = torch.cuda.current_stream(self.device).cuda_stream
        ok = session.context.execute_async_v3(stream_handle=stream)
        if not ok:
            raise RuntimeError(f"TensorRT execute_async_v3 failed for {scale_name}")
        self._keepalive = (x_trt, output)
        session.inference_count += 1
        self._actual_backends.add(self.backend_name)
        return output

    def runtime_stats(self) -> dict[str, object]:
        sessions: dict[str, object] = {}
        for scale_name, session in self._sessions.items():
            sessions[scale_name] = {
                "inference_count": session.inference_count,
                "set_shape_count": session.set_shape_count,
                "get_shape_count": session.get_shape_count,
                "input_binding_count": session.input_binding_count,
                "output_binding_count": session.output_binding_count,
                "output_allocation_count": session.output_allocation_count,
                "output_buffer_count": len(session.output_buffers),
                "current_input_shape": list(session.current_input_shape) if session.current_input_shape else None,
                "current_output_shape": list(session.current_output_shape) if session.current_output_shape else None,
                "bound_input_ptr": session.bound_input_ptr,
                "bound_output_ptr": session.bound_output_ptr,
            }
        return {
            "reuse_io_buffers": self.reuse_io_buffers,
            "skip_shape_if_unchanged": self.skip_shape_if_unchanged,
            "bind_addresses_once": self.bind_addresses_once,
            "avoid_redundant_input_ops": self.avoid_redundant_input_ops,
            "shared_output_storage_elements": {
                str(dtype): storage.numel() for dtype, storage in self._shared_output_storage.items()
            },
            "sessions": sessions,
        }

    def infer_embeddings(
        self,
        x: torch.Tensor,
        scale_name: str,
        profiler: object | None = None,
    ) -> torch.Tensor:
        try:
            if profiler is None:
                return self._infer_trt(x, scale_name)
            measure_gpu = getattr(profiler, "measure_gpu", profiler.measure)
            with measure_gpu("backbone"):
                return self._infer_trt(x, scale_name)
        except Exception as exc:
            return self._fallback(x, scale_name, profiler, exc)

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_events)

    def actual_backend(self) -> str:
        return _format_actual_backend(self._actual_backends, self.backend_name)


class CompareEmbeddingBackend:
    def __init__(
        self,
        reference_backend: FeatureExtractorBackend,
        candidate_backend: FeatureExtractorBackend,
        return_candidate: bool = True,
    ):
        self.reference_backend = reference_backend
        self.candidate_backend = candidate_backend
        self.return_candidate = bool(return_candidate)
        self.records: list[dict[str, object]] = []
        self.backend_name = "compare"

    @staticmethod
    def _quantile_1d(values: torch.Tensor, q: float) -> float:
        if values.numel() == 0:
            return 0.0
        k = max(1, min(values.numel(), int(values.numel() * float(q) + 0.5)))
        return float(values.reshape(-1).kthvalue(k).values.item())

    @staticmethod
    def _compare_tensors(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, object]:
        if reference.shape != candidate.shape:
            return {
                "shape_match": False,
                "reference_shape": list(reference.shape),
                "candidate_shape": list(candidate.shape),
            }
        ref = reference.detach().float()
        cand = candidate.detach().float()
        diff = (ref - cand).abs()
        flat_diff = diff.reshape(-1)
        ref_flat = ref.reshape(-1, ref.shape[-1])
        cand_flat = cand.reshape(-1, cand.shape[-1])
        cosine = F.cosine_similarity(ref_flat, cand_flat, dim=1)
        return {
            "shape_match": True,
            "shape": list(reference.shape),
            "mean_abs_error": float(flat_diff.mean().item()) if flat_diff.numel() else 0.0,
            "p99_abs_error": CompareEmbeddingBackend._quantile_1d(flat_diff, 0.99),
            "max_abs_error": float(flat_diff.max().item()) if flat_diff.numel() else 0.0,
            "mean_cosine_similarity": float(cosine.mean().item()) if cosine.numel() else 1.0,
            "p1_cosine_similarity": CompareEmbeddingBackend._quantile_1d(cosine, 0.01) if cosine.numel() else 1.0,
        }

    def infer_embeddings(
        self,
        x: torch.Tensor,
        scale_name: str,
        profiler: object | None = None,
    ) -> torch.Tensor:
        reference = self.reference_backend.infer_embeddings(x, scale_name, profiler=None)
        try:
            candidate = self.candidate_backend.infer_embeddings(x, scale_name, profiler=profiler)
            record = {
                "scale": scale_name,
                "ok": True,
                **self._compare_tensors(reference, candidate),
            }
            self.records.append(record)
            return candidate if self.return_candidate else reference
        except Exception as exc:
            record = {
                "scale": scale_name,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
            self.records.append(record)
            return reference

    @property
    def fallback_events(self) -> list[dict[str, object]]:
        return list(getattr(self.candidate_backend, "fallback_events", []))

    @property
    def fallback_count(self) -> int:
        return len(self.fallback_events)

    def actual_backend(self) -> str:
        actual_fn = getattr(self.candidate_backend, "actual_backend", None)
        if callable(actual_fn):
            return f"compare:{actual_fn()}"
        return self.backend_name
