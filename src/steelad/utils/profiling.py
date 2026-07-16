from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

STAGE_NAMES = [
    "read_gray",
    "roi",
    "tile_extract",
    "tensor_preprocess",
    "h2d",
    "backbone",
    "embedding",
    "knn",
    "map_interpolate",
    "map_merge",
    "tile_to_map",
    "merge",
    "aux_gray_h2d",
    "aux_photometric",
    "aux_small_contrast",
    "aux_fusion",
    "aux_d2h",
    "threshold",
    "cc",
    "nms",
    "proposal_cc",
    "dark_blob",
    "crop",
    "crop_make_or_save",
    "classifier",
    "classifier_preprocess",
    "classifier_model",
    "classifier_post",
    "draw",
    "draw_outputs",
    "read_decode",
    "roi_tiling",
    "candidate_gpu_core",
    "proposal_finalize",
    "materialize_crop_images",
    "serialize_json",
    "commit_json",
    "candidate_kernel",
    "candidate_online",
    "candidate_commit",
]

STAGE_TIMING_KEYS = [f"{stage}_ms" for stage in STAGE_NAMES]


def empty_stage_timing_ms() -> dict[str, float]:
    return dict.fromkeys(STAGE_TIMING_KEYS, 0.0)


def normalize_stage_timing_ms(timing: dict[str, float] | None) -> dict[str, float]:
    out = empty_stage_timing_ms()
    if not timing:
        return out
    for key, value in timing.items():
        if key in out:
            out[key] = float(value)
    return out


def merge_stage_timings_ms(*timings: dict[str, float] | None) -> dict[str, float]:
    out = empty_stage_timing_ms()
    for timing in timings:
        if not timing:
            continue
        for key, value in timing.items():
            if key in out:
                out[key] += float(value)
    return out


def divide_stage_timing_ms(timing: dict[str, float], denominator: int) -> dict[str, float]:
    if denominator <= 0:
        return empty_stage_timing_ms()
    normalized = normalize_stage_timing_ms(timing)
    return {key: value / denominator for key, value in normalized.items()}


class StageProfiler:
    def __init__(
        self,
        enabled: bool,
        sync: Callable[[], None] | None = None,
        cuda_device: Any | None = None,
        nvtx: bool = False,
    ):
        self.enabled = bool(enabled)
        self._sync = sync
        self._timing = empty_stage_timing_ms() if self.enabled else None
        self._torch: Any | None = None
        self._cuda_device = None
        self._cuda_records: list[tuple[str, Any, Any]] | None = None
        self._nvtx = False
        if self.enabled and cuda_device is not None:
            import torch

            device = torch.device(cuda_device)
            if device.type == "cuda" and torch.cuda.is_available():
                self._torch = torch
                self._cuda_device = device
                self._cuda_records = []
                self._nvtx = bool(nvtx)

    def _key(self, stage: str) -> str:
        key = f"{stage}_ms"
        if key not in STAGE_TIMING_KEYS:
            raise KeyError(f"Unknown profiling stage: {stage}")
        return key

    def add_ms(self, stage: str, elapsed_ms: float) -> None:
        if not self.enabled:
            return
        key = self._key(stage)
        assert self._timing is not None
        self._timing[key] += float(elapsed_ms)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        key = self._key(stage)
        if self._sync is not None:
            self._sync()
        started_ns = time.perf_counter_ns()
        try:
            yield
        finally:
            if self._sync is not None:
                self._sync()
            assert self._timing is not None
            self._timing[key] += (time.perf_counter_ns() - started_ns) / 1_000_000.0

    @contextmanager
    def measure_gpu(self, stage: str) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        key = self._key(stage)
        if self._torch is None or self._cuda_records is None:
            with self.measure(stage):
                yield
            return

        start = self._torch.cuda.Event(enable_timing=True)
        end = self._torch.cuda.Event(enable_timing=True)
        if self._nvtx:
            self._torch.cuda.nvtx.range_push(f"steelad::{stage}")
        start.record(self._torch.cuda.current_stream(self._cuda_device))
        try:
            yield
        finally:
            end.record(self._torch.cuda.current_stream(self._cuda_device))
            if self._nvtx:
                self._torch.cuda.nvtx.range_pop()
            self._cuda_records.append((key, start, end))

    def _resolve_cuda_events(self) -> None:
        if self._torch is None or not self._cuda_records:
            return
        self._torch.cuda.synchronize(self._cuda_device)
        assert self._timing is not None
        for key, start, end in self._cuda_records:
            self._timing[key] += float(start.elapsed_time(end))
        self._cuda_records.clear()

    def snapshot_ms(self) -> dict[str, float]:
        if not self.enabled:
            return {}
        self._resolve_cuda_events()
        assert self._timing is not None
        return dict(self._timing)
