from __future__ import annotations

import time

import numpy as np

from steelad.infer.engine import materialize_crop_images
from steelad.utils.jsonl import serialize_jsonl
from steelad.utils.profiling import StageProfiler


def test_disabled_profiler_is_lazy() -> None:
    profiler = StageProfiler(False)

    with profiler.measure("candidate_online"):
        pass
    with profiler.measure_gpu("candidate_gpu_core"):
        pass

    assert profiler.snapshot_ms() == {}
    assert profiler._timing is None
    assert profiler._cuda_records is None


def test_cpu_profiler_uses_named_boundary() -> None:
    profiler = StageProfiler(True)

    with profiler.measure("serialize_json"):
        time.sleep(0.001)

    assert profiler.snapshot_ms()["serialize_json_ms"] >= 0.5


def test_materialize_crop_images_is_explicit() -> None:
    gray = np.arange(64, dtype=np.uint8).reshape(8, 8)
    rows = [
        {
            "proposal_id": "sample_p00",
            "bbox_xyxy": [2, 2, 4, 4],
            "crop_bbox_xyxy": [1, 1, 5, 6],
            "crop_path": None,
            "empty": False,
        }
    ]
    crops: dict[str, np.ndarray] = {}

    assert materialize_crop_images(gray, rows, crop_images=None) == 0
    assert materialize_crop_images(gray, rows, crop_images=crops) == 1
    assert crops["sample_p00"].shape == (5, 4, 3)


def test_serialize_jsonl_builds_memory_buffer() -> None:
    payload = serialize_jsonl([{"image_id": "示例", "score": 0.5}])

    assert payload == '{"image_id": "示例", "score": 0.5}\n'
