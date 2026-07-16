from pathlib import Path

import torch

from steelad.models.embedding_backend import (
    CompareEmbeddingBackend,
    PyTorchEmbeddingBackend,
    TensorRTEmbeddingBackend,
    _TensorRTSession,
)
from steelad.models.feature_pool import patch_grid_shape_from_image_hw


class DummyBackbone(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        b = x.shape[0]
        layer2 = torch.ones((b, 2, 4, 4), dtype=x.dtype, device=x.device)
        layer3 = torch.zeros((b, 3, 2, 2), dtype=x.dtype, device=x.device)
        return {"layer2": layer2, "layer3": layer3}


class ConstantBackend:
    def __init__(self, value: torch.Tensor):
        self.value = value

    def infer_embeddings(self, x: torch.Tensor, scale_name: str, profiler=None) -> torch.Tensor:
        del x, scale_name, profiler
        return self.value


def test_pytorch_embedding_backend_returns_patch_embeddings():
    backend = PyTorchEmbeddingBackend(DummyBackbone(), normalize=True)
    out = backend.infer_embeddings(torch.zeros((2, 3, 32, 32)), "512x512")
    assert out.shape == (2, 16, 5)
    norms = torch.linalg.vector_norm(out, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms))


def test_compare_embedding_backend_records_metrics():
    value = torch.ones((1, 4, 3))
    backend = CompareEmbeddingBackend(ConstantBackend(value), ConstantBackend(value.clone()))
    out = backend.infer_embeddings(torch.zeros((1, 3, 8, 8)), "512x512")
    assert torch.equal(out, value)
    assert backend.records[0]["ok"] is True
    assert backend.records[0]["mean_abs_error"] == 0.0


def test_patch_grid_shape_from_image_hw():
    assert patch_grid_shape_from_image_hw((512, 768)) == (64, 96)


class _FakeTensorRTContext:
    def __init__(self):
        self.input_shape = None
        self.set_shape_calls = 0
        self.get_shape_calls = 0
        self.address_calls: list[tuple[str, int]] = []
        self.execute_calls = 0

    def set_input_shape(self, name: str, shape: tuple[int, ...]) -> bool:
        assert name == "input"
        self.input_shape = shape
        self.set_shape_calls += 1
        return True

    def get_tensor_shape(self, name: str) -> tuple[int, ...]:
        assert name == "output"
        assert self.input_shape is not None
        self.get_shape_calls += 1
        return (self.input_shape[0], 4, 3)

    def set_tensor_address(self, name: str, ptr: int) -> bool:
        self.address_calls.append((name, ptr))
        return True

    def execute_async_v3(self, stream_handle: int) -> bool:
        assert stream_handle == 7
        self.execute_calls += 1
        return True


def _fake_trt_backend(monkeypatch, **kwargs):
    context = _FakeTensorRTContext()
    session = _TensorRTSession(
        engine_path=Path("fake.engine"),
        engine=object(),
        context=context,
        input_name="input",
        output_name="output",
        input_dtype=torch.float32,
        output_dtype=torch.float32,
    )
    backend = TensorRTEmbeddingBackend({}, torch.device("cpu"), fallback_on_error=False, **kwargs)
    monkeypatch.setattr(backend, "_load_session", lambda scale_name: session)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: type("S", (), {"cuda_stream": 7})())
    return backend, session, context


def test_tensorrt_session_reuses_output_shape_and_bindings(monkeypatch):
    backend, session, context = _fake_trt_backend(
        monkeypatch,
        reuse_io_buffers=True,
        skip_shape_if_unchanged=True,
        bind_addresses_once=True,
        avoid_redundant_input_ops=True,
    )
    x = torch.zeros((2, 3, 8, 8))

    first = backend._infer_trt(x, "512x512")
    second = backend._infer_trt(x, "512x512")

    assert first.data_ptr() == second.data_ptr()
    assert context.set_shape_calls == 1
    assert context.get_shape_calls == 1
    assert context.execute_calls == 2
    assert [name for name, _ in context.address_calls] == ["input", "output"]
    assert session.output_allocation_count == 1
    assert session.inference_count == 2


def test_tensorrt_default_path_repeats_shape_allocation_and_bindings(monkeypatch):
    backend, session, context = _fake_trt_backend(monkeypatch)
    x = torch.zeros((2, 3, 8, 8))

    backend._infer_trt(x, "512x512")
    backend._infer_trt(x, "512x512")

    assert context.set_shape_calls == 2
    assert context.get_shape_calls == 2
    assert len(context.address_calls) == 4
    assert session.output_allocation_count == 2
