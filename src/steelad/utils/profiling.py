from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager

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
    "aux_photometric",
    "aux_small_contrast",
    "risk_interval",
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
    def __init__(self, enabled: bool, sync: Callable[[], None] | None = None):
        self.enabled = bool(enabled)
        self._sync = sync
        self._timing = empty_stage_timing_ms()

    def add_ms(self, stage: str, elapsed_ms: float) -> None:
        key = f"{stage}_ms"
        if key not in self._timing:
            raise KeyError(f"Unknown profiling stage: {stage}")
        if self.enabled:
            self._timing[key] += float(elapsed_ms)

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        key = f"{stage}_ms"
        if key not in self._timing:
            raise KeyError(f"Unknown profiling stage: {stage}")
        if not self.enabled:
            yield
            return
        if self._sync is not None:
            self._sync()
        started = time.perf_counter()
        try:
            yield
        finally:
            if self._sync is not None:
                self._sync()
            self._timing[key] += (time.perf_counter() - started) * 1000.0

    def snapshot_ms(self) -> dict[str, float]:
        return dict(self._timing)
