import torch

from steelad.models.embedding_backend import CompareEmbeddingBackend, PyTorchEmbeddingBackend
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
