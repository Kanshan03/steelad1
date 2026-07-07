from pathlib import Path

import torch

from scripts.p2_common import counts_by_image, quantile, score_summary
from scripts.p2_memory_bank_sweep import _compress_memory


def test_p2_score_summary_and_counts():
    rows = [
        {"image_id": "a", "score": 0.1, "empty": False},
        {"image_id": "a", "score": 0.3, "empty": False},
        {"image_id": "b", "score": 0.5, "empty": False},
        {"image_id": "b", "empty": True},
    ]
    assert quantile([1.0, 3.0], 0.5) == 2.0
    assert counts_by_image(rows) == {"a": 2, "b": 1}
    summary = score_summary(rows)
    assert summary["count"] == 3.0
    assert summary["p50"] == 0.3
    assert summary["max"] == 0.5


def test_compress_memory_seeded_random(tmp_path: Path):
    source = tmp_path / "memory.pt"
    memory = torch.arange(20, dtype=torch.float32).reshape(10, 2)
    torch.save({"memory": memory, "embedding_dim": 2}, source)
    result = _compress_memory(source, 4, tmp_path / "out", "seeded_random", seed=7)
    payload = torch.load(result["path"], map_location="cpu", weights_only=False)
    assert payload["memory"].shape == (4, 2)
    assert payload["source_vectors"] == 10
    assert payload["target_vectors"] == 4
    assert payload["compression_method"] == "seeded_random"
