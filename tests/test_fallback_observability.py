from __future__ import annotations

import torch

from steelad.data.roi import ValidROI
from steelad.infer.engine import PatchCoreInferEngine
from steelad.models.embedding_backend import TensorRTEmbeddingBackend
from steelad.patchcore.knn import knn_l2_scores
from steelad.postprocess import proposals as proposals_module


class _FallbackEmbeddingBackend:
    backend_name = "pytorch"

    def infer_embeddings(self, x: torch.Tensor, scale_name: str, profiler: object | None = None) -> torch.Tensor:
        del scale_name, profiler
        return torch.zeros((x.shape[0], 4, 3), dtype=torch.float32)


def test_tensorrt_missing_engine_fallback_is_observable(tmp_path):
    backend = TensorRTEmbeddingBackend(
        engine_paths={"512x512": tmp_path / "missing.engine"},
        device=torch.device("cpu"),
        fallback_backend=_FallbackEmbeddingBackend(),
        fallback_on_error=True,
    )

    out = backend.infer_embeddings(torch.zeros((2, 3, 8, 8)), "512x512")

    assert out.shape == (2, 4, 3)
    assert backend.actual_backend() == "pytorch"
    assert backend.fallback_count == 1
    assert backend.fallback_events[0]["requested"] == "tensorrt"
    assert backend.fallback_events[0]["actual"] == "pytorch"
    assert "FileNotFoundError" in str(backend.fallback_events[0]["reason"])


def test_knn_backend_status_records_fallback():
    query = torch.randn((5, 3))
    memory = torch.randn((7, 3))
    status: dict[str, object] = {}

    dist, idx = knn_l2_scores(
        query,
        memory,
        k=1,
        backend="invalid_backend",
        fallback_backend="normalized_gemm",
        fallback_on_error=True,
        backend_status=status,
    )

    assert dist.shape == (5, 1)
    assert idx.shape == (5, 1)
    assert status["requested"] == "invalid_backend"
    assert status["actual"] == "normalized_gemm"
    assert status["fallback_count"] == 1
    assert status["fallback_reasons"]


def test_dark_blob_backend_fallback_event_is_observable(monkeypatch):
    def fail_torch_backend(crop, sigma, device_name="cuda"):
        del crop, sigma, device_name
        raise RuntimeError("forced dark backend failure")

    monkeypatch.setattr(proposals_module, "_dark_residual_crop_torch", fail_torch_backend)
    gray = torch.full((96, 160), 128, dtype=torch.uint8).numpy()
    gray[30:62, 112:140] = 82
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "backend": "torch",
            "backend_fallback_on_error": True,
            "background_sigma": 9.0,
            "contrast_quantile": 0.95,
            "min_contrast": 12.0,
            "min_area_px": 24,
            "min_width_px": 4,
            "min_height_px": 4,
            "max_area_ratio": 0.2,
            "max_aspect_ratio": 10.0,
            "min_fill_ratio": 0.2,
            "min_mean_contrast": 12.0,
            "min_peak_contrast": 12.0,
            "morph_close_px": 5,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    fallback_events: list[dict[str, object]] = []

    proposals = proposals_module.dark_blob_supplement_proposals(
        gray,
        ValidROI(0, 0, 160, 96),
        cfg,
        fallback_events=fallback_events,
    )

    assert len(proposals) == 1
    assert fallback_events == [
        {
            "backend": "dark_blob",
            "requested": "torch",
            "actual": "cv2",
            "reason": "RuntimeError: forced dark backend failure",
        }
    ]


def test_backend_observability_marks_benchmark_invalid_only_for_speed():
    engine = object.__new__(PatchCoreInferEngine)
    engine.feature_backend_requested = "tensorrt"
    engine.feature_backend = _FallbackEmbeddingBackend()
    engine.knn_backend = "fp16_gemm_stream_top1"
    engine.map_rebuild_backend = "gpu_fused"
    engine.aux_map_backend = "torch"
    engine.dark_blob_backend = "torch"
    engine._backend_actual = {
        "knn": {"normalized_gemm"},
        "map_rebuild": {"gpu_fused"},
        "aux_map": {"torch"},
        "dark_blob": {"torch"},
    }
    engine._fallback_events = [
        {
            "backend": "knn",
            "requested": "fp16_gemm_stream_top1",
            "actual": "normalized_gemm",
            "reason": "forced fallback",
        }
    ]

    benchmark = engine.backend_observability(speed_sensitive=True)
    demo = engine.backend_observability(speed_sensitive=False)

    assert benchmark["fallback_count"] == 1
    assert benchmark["degraded_fast_path"] is True
    assert benchmark["profile_invalid_for_speed"] is True
    assert demo["degraded_fast_path"] is True
    assert demo["profile_invalid_for_speed"] is False


def test_map_and_aux_device_fallbacks_are_observable():
    engine = object.__new__(PatchCoreInferEngine)
    engine.device = torch.device("cpu")
    engine.map_rebuild_backend = "gpu_fused"
    engine.map_rebuild_fallback_on_error = True
    engine.map_rebuild_fallback_count = 0
    engine.aux_map_backend = "torch"
    engine.aux_map_fallback_on_error = True
    engine.aux_map_fallback_count = 0
    engine._backend_actual = {"map_rebuild": set(), "aux_map": set()}
    engine._fallback_events = []

    assert engine._use_gpu_map_rebuild() is False
    assert engine._use_torch_aux_maps() is False

    assert engine.map_rebuild_fallback_count == 1
    assert engine.aux_map_fallback_count == 1
    assert engine._actual_backend("map_rebuild", "gpu_fused") == "cpu_scipy"
    assert engine._actual_backend("aux_map", "torch") == "cv2"
    assert [event["backend"] for event in engine._fallback_events] == ["map_rebuild", "aux_map"]
