from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from steelad.config import load_config
from steelad.infer.pipeline import CandidatePipeline, CandidatePipelineError, PipelineConfig


class _FakeEngine:
    def __init__(self, fail_value: int | None = None) -> None:
        self.device = torch.device("cpu")
        self.fail_value = fail_value
        self.owner_threads: list[int] = []
        self.last_tile_stats: dict[str, object] = {}

    def infer_image_array(self, gray, **_kwargs):
        self.owner_threads.append(threading.get_ident())
        value = int(gray[0, 0])
        if self.fail_value == value:
            raise RuntimeError(f"synthetic GPU failure: {value}")
        self.last_tile_stats = {"value": value}
        return np.zeros_like(gray, dtype=np.float32), [0, 0, gray.shape[1], gray.shape[0]]

    def dark_blob_supplement_proposals(self, *_args, **_kwargs):
        return []


def _write_images(root: Path, values: list[int]) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, value in enumerate(values):
        path = root / f"{index:03d}.png"
        Image.fromarray(np.full((32, 64), value, dtype=np.uint8), mode="L").save(path)
        paths.append(path)
    return paths


def _config():
    cfg = load_config("configs/default.yaml", "configs/profiles/p6d_5070_candidate_stream.yaml")
    cfg.hardware.pin_memory = False
    cfg.roi["min_valid_width"] = 1
    cfg.roi["force_height"] = None
    return cfg


@pytest.mark.parametrize("queue_depth", [1, 2, 4])
@pytest.mark.parametrize("reader_workers", [1, 2, 4])
def test_pipeline_is_bounded_ordered_and_gpu_owned_by_main_thread(
    tmp_path: Path, queue_depth: int, reader_workers: int
) -> None:
    paths = _write_images(tmp_path / "images", [9, 30, 12, 80, 15, 60])
    engine = _FakeEngine()
    owner = threading.get_ident()
    pipeline = CandidatePipeline(
        _config(),
        engine,
        tmp_path / "out",
        PipelineConfig(
            queue_depth=queue_depth,
            reader_workers=reader_workers,
            cpu_finalize_workers=1,
        ),
    )

    result = pipeline.run(paths)

    assert result.completed == len(paths)
    assert result.output_order_exact is True
    assert result.missing_indices == []
    assert result.duplicate_indices == []
    assert result.thread_names_after_join == []
    assert set(engine.owner_threads) == {owner}
    assert all(size <= queue_depth for name, size in result.max_queue_sizes.items() if name != "free_slots")
    assert result.max_queue_sizes.get("free_slots", 0) <= 2
    rows = [json.loads(line) for line in result.manifest_path.read_text().splitlines()]
    assert [row["image_id"] for row in rows] == [path.stem for path in paths]


def test_pipeline_propagates_stage_failure_and_joins_threads(tmp_path: Path) -> None:
    paths = _write_images(tmp_path / "images", [10, 20, 30])
    pipeline = CandidatePipeline(
        _config(),
        _FakeEngine(fail_value=20),
        tmp_path / "out",
        PipelineConfig(queue_depth=1, reader_workers=2, cpu_finalize_workers=1),
    )

    with pytest.raises((CandidatePipelineError, RuntimeError), match="synthetic GPU failure"):
        pipeline.run(paths)

    assert not [
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("candidate-")
    ]


def test_pipeline_config_rejects_unbounded_or_non_double_buffered_settings() -> None:
    with pytest.raises(ValueError, match="queue_depth"):
        PipelineConfig(queue_depth=0).validated()
    with pytest.raises(ValueError, match="exactly two"):
        PipelineConfig(pinned_buffer_count=3).validated()
    with pytest.raises(ValueError, match="writer_thread"):
        PipelineConfig(writer_thread=False).validated()


def test_multiple_readers_cannot_exhaust_slots_ahead_of_expected_image(tmp_path: Path) -> None:
    paths = _write_images(tmp_path / "images", [10 + index % 200 for index in range(200)])
    result = CandidatePipeline(
        _config(),
        _FakeEngine(),
        tmp_path / "out",
        PipelineConfig(queue_depth=1, reader_workers=4, cpu_finalize_workers=1),
    ).run(paths)

    assert result.completed == 200
    assert result.output_order_exact is True
    assert result.thread_names_after_join == []
