from __future__ import annotations

import contextlib
import copy
import queue
import threading
import time
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
import torch

from steelad.config import Config
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI, detect_valid_roi
from steelad.infer.engine import PatchCoreInferEngine, _proposal_row
from steelad.postprocess.crops import adaptive_padding_for_bbox, expand_bbox
from steelad.postprocess.proposals import (
    Proposal,
    combine_with_supplement_proposals,
    proposals_from_anomaly_map,
)
from steelad.utils.jsonl import serialize_jsonl
from steelad.utils.profiling import StageProfiler

_STOP = object()


def _now_ns() -> int:
    return time.perf_counter_ns()


def _elapsed_ms(start_ns: int, end_ns: int | None = None) -> float:
    return ((end_ns or _now_ns()) - start_ns) / 1_000_000.0


@dataclass
class PinnedImageSlot:
    index: int
    shape_hw: tuple[int, int]
    pin_memory: bool
    tensor: torch.Tensor = field(init=False)
    completion_event: torch.cuda.Event | None = None
    event_pending: bool = False

    def __post_init__(self) -> None:
        self.tensor = self._allocate(self.shape_hw)

    def _allocate(self, shape_hw: tuple[int, int]) -> torch.Tensor:
        self.shape_hw = tuple(int(value) for value in shape_hw)
        return torch.empty(self.shape_hw, dtype=torch.uint8, pin_memory=self.pin_memory)

    def copy_from(self, gray: np.ndarray) -> np.ndarray:
        shape = tuple(int(value) for value in gray.shape)
        if shape != self.shape_hw:
            self.tensor = self._allocate(shape)
        view = self.tensor.numpy()
        np.copyto(view, gray, casting="no")
        return view

    def wait_until_reusable(self) -> None:
        event = self.completion_event
        if event is not None and self.event_pending:
            event.synchronize()
            self.event_pending = False


@dataclass(frozen=True)
class PipelineConfig:
    queue_depth: int = 2
    reader_workers: int = 2
    cpu_finalize_workers: int = 1
    writer_thread: bool = True
    microbatch_images: int = 1
    pinned_buffer_count: int = 2

    @classmethod
    def from_config(cls, cfg: Config) -> PipelineConfig:
        raw = dict(getattr(cfg, "runtime", {}).get("pipeline", {}))
        return cls(
            queue_depth=int(raw.get("queue_depth", 2)),
            reader_workers=int(raw.get("reader_workers", 2)),
            cpu_finalize_workers=int(raw.get("cpu_finalize_workers", 1)),
            writer_thread=bool(raw.get("writer_thread", True)),
            microbatch_images=int(raw.get("microbatch_images", 1)),
            pinned_buffer_count=int(raw.get("pinned_buffer_count", 2)),
        ).validated()

    def validated(self) -> PipelineConfig:
        if self.queue_depth not in {1, 2, 4}:
            raise ValueError("pipeline.queue_depth must be one of 1, 2, or 4")
        if self.reader_workers not in {1, 2, 4}:
            raise ValueError("pipeline.reader_workers must be one of 1, 2, or 4")
        if self.cpu_finalize_workers < 1:
            raise ValueError("pipeline.cpu_finalize_workers must be >= 1")
        if not self.writer_thread:
            raise ValueError("P6-D requires pipeline.writer_thread=true")
        if self.microbatch_images not in {1, 2}:
            raise ValueError("pipeline.microbatch_images must be 1 or 2")
        if self.pinned_buffer_count != 2:
            raise ValueError("P6-D requires exactly two pinned image buffers")
        return self


@dataclass
class _Task:
    index: int
    image_path: Path
    enqueued_ns: int


@dataclass
class _Prepared:
    task: _Task
    slot: PinnedImageSlot
    gray: np.ndarray
    roi: ValidROI
    reader_dequeue_ns: int
    reader_start_ns: int
    reader_end_ns: int
    ready_put_ns: int


@dataclass
class _GpuOutput:
    prepared: _Prepared
    anomaly_map: np.ndarray
    roi_xyxy: list[int]
    dark_blob_proposals: list[Proposal]
    gpu_start_ns: int
    gpu_end_ns: int
    gpu_timing_ms: dict[str, float]
    tile_stats: dict[str, Any]


@dataclass
class PipelineImageResult:
    index: int
    image_path: Path
    rows: list[dict[str, Any]]
    proposal_count: int
    timing: dict[str, float]
    tile_stats: dict[str, Any]


@dataclass
class PipelineRunResult:
    manifest_path: Path
    per_image: list[PipelineImageResult]
    started_ns: int
    finished_ns: int
    completed: int
    failed: int
    duplicate_indices: list[int]
    missing_indices: list[int]
    output_order_exact: bool
    max_queue_sizes: dict[str, int]
    thread_names_after_join: list[str]

    @property
    def elapsed_seconds(self) -> float:
        return (self.finished_ns - self.started_ns) / 1_000_000_000.0


class CandidatePipelineError(RuntimeError):
    pass


class CandidatePipeline:
    """Bounded P6-D candidate stream with a single GPU/TensorRT owner thread."""

    def __init__(
        self,
        cfg: Config,
        engine: PatchCoreInferEngine,
        out_dir: str | Path,
        pipeline_config: PipelineConfig | None = None,
        *,
        profile_timing: bool = False,
    ) -> None:
        self.cfg = cfg
        self.engine = engine
        self.out_dir = Path(out_dir).resolve()
        self.options = (pipeline_config or PipelineConfig.from_config(cfg)).validated()
        self.profile_timing = bool(profile_timing)
        self._owner_thread = threading.get_ident()
        self._stop = threading.Event()
        self._errors: queue.Queue[BaseException] = queue.Queue(maxsize=1)
        self._max_queue_sizes: Counter[str] = Counter()
        self._slot_order = threading.Condition()
        self._next_slot_task_index = 0

        width, height = (int(value) for value in cfg.data.image_size_wh)
        pin_memory = bool(cfg.hardware.pin_memory and torch.cuda.is_available())
        self._slots: queue.Queue[PinnedImageSlot] = queue.Queue(maxsize=2)
        for index in range(2):
            self._slots.put(PinnedImageSlot(index, (height, width), pin_memory))

    def _record_queue_size(self, name: str, value: queue.Queue[Any]) -> None:
        self._max_queue_sizes[name] = max(self._max_queue_sizes[name], value.qsize())

    def _put_bounded(self, name: str, target: queue.Queue[Any], item: Any) -> bool:
        while not self._stop.is_set():
            try:
                target.put(item, timeout=0.05)
                self._record_queue_size(name, target)
                return True
            except queue.Full:
                continue
        return False

    def _get_bounded(self, name: str, source: queue.Queue[Any]) -> Any:
        while not self._stop.is_set():
            try:
                item = source.get(timeout=0.05)
                self._record_queue_size(name, source)
                return item
            except queue.Empty:
                self._raise_if_failed()
        self._raise_if_failed()
        raise CandidatePipelineError("pipeline stopped")

    def _fail(self, exc: BaseException) -> None:
        with contextlib.suppress(queue.Full):
            self._errors.put_nowait(exc)
        self._stop.set()
        with self._slot_order:
            self._slot_order.notify_all()

    def _raise_if_failed(self) -> None:
        try:
            exc = self._errors.get_nowait()
        except queue.Empty:
            return
        raise CandidatePipelineError(f"candidate pipeline stage failed: {type(exc).__name__}: {exc}") from exc

    def _producer(self, paths: list[Path], task_queue: queue.Queue[Any]) -> None:
        try:
            for index, image_path in enumerate(paths):
                if not self._put_bounded(
                    "reader_input", task_queue, _Task(index, image_path, _now_ns())
                ):
                    return
            for _ in range(self.options.reader_workers):
                if not self._put_bounded("reader_input", task_queue, _STOP):
                    return
        except BaseException as exc:
            self._fail(exc)

    def _reader(self, task_queue: queue.Queue[Any], ready_queue: queue.Queue[Any]) -> None:
        try:
            while not self._stop.is_set():
                task = self._get_bounded("reader_input", task_queue)
                if task is _STOP:
                    self._put_bounded("gpu_input", ready_queue, _STOP)
                    return
                if not isinstance(task, _Task):
                    raise TypeError(f"invalid reader task: {type(task).__name__}")
                reader_dequeue = _now_ns()
                # Acquire the two pinned slots in input order. Decode may still overlap,
                # but later images can never occupy both slots while the expected image
                # is waiting, which would deadlock ordered GPU consumption.
                with self._slot_order:
                    while (
                        task.index != self._next_slot_task_index and not self._stop.is_set()
                    ):
                        self._slot_order.wait(timeout=0.05)
                    if self._stop.is_set():
                        return
                    slot = self._get_bounded("free_slots", self._slots)
                    self._next_slot_task_index += 1
                    self._slot_order.notify_all()
                if not isinstance(slot, PinnedImageSlot):
                    raise TypeError("invalid pinned slot")
                slot.wait_until_reusable()
                reader_start = _now_ns()
                decoded = load_gray(task.image_path)
                gray = slot.copy_from(decoded)
                del decoded
                roi = detect_valid_roi(gray, **self.cfg.roi)
                reader_end = _now_ns()
                prepared = _Prepared(
                    task=task,
                    slot=slot,
                    gray=gray,
                    roi=roi,
                    reader_dequeue_ns=reader_dequeue,
                    reader_start_ns=reader_start,
                    reader_end_ns=reader_end,
                    ready_put_ns=_now_ns(),
                )
                if not self._put_bounded("gpu_input", ready_queue, prepared):
                    self._slots.put(slot)
                    return
        except BaseException as exc:
            self._fail(exc)

    def _gpu_stage(self, prepared: _Prepared) -> _GpuOutput:
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("TensorRT engine/context may only be called by the GPU owner thread")
        gpu_start = _now_ns()
        result = self.engine.infer_image_array(
            prepared.gray,
            profile_timing=self.profile_timing,
            profile_sync=False,
            return_timing=self.profile_timing,
            prepared_roi=prepared.roi,
        )
        if self.profile_timing:
            anomaly_map, roi_xyxy, gpu_timing = result
        else:
            anomaly_map, roi_xyxy = result
            gpu_timing = {}
        # The exact P6-C dark-blob backend consumes the shared GPU ROI tensor. Keep it on
        # the sole GPU owner thread; its CPU CC result is combined by the finalize worker.
        dark_blob_proposals = self.engine.dark_blob_supplement_proposals(
            prepared.gray, prepared.roi, self.cfg.postprocess
        )
        if torch.cuda.is_available() and self.engine.device.type == "cuda":
            event = prepared.slot.completion_event
            if event is None:
                event = torch.cuda.Event(blocking=False)
                prepared.slot.completion_event = event
            event.record(torch.cuda.current_stream(self.engine.device))
            prepared.slot.event_pending = True
        gpu_end = _now_ns()
        return _GpuOutput(
            prepared=prepared,
            anomaly_map=anomaly_map,
            roi_xyxy=roi_xyxy,
            dark_blob_proposals=dark_blob_proposals,
            gpu_start_ns=gpu_start,
            gpu_end_ns=gpu_end,
            gpu_timing_ms=gpu_timing,
            tile_stats=copy.deepcopy(self.engine.last_tile_stats),
        )

    def _finalize(self, output: _GpuOutput) -> PipelineImageResult:
        finalize_start = _now_ns()
        slot = output.prepared.slot
        try:
            slot.wait_until_reusable()
            profiler = StageProfiler(self.profile_timing)
            roi = ValidROI(*output.roi_xyxy)
            with profiler.measure("proposal_finalize"):
                proposals = proposals_from_anomaly_map(
                    output.anomaly_map, roi, self.cfg.postprocess, profiler=profiler
                )
                if output.dark_blob_proposals:
                    proposals = combine_with_supplement_proposals(
                        proposals,
                        output.dark_blob_proposals,
                        self.cfg.postprocess,
                        profiler=profiler,
                    )
                rows = self._rows_for_proposals(
                    output.prepared.task.image_path,
                    output.prepared.gray,
                    output.roi_xyxy,
                    proposals,
                )
            finalize_end = _now_ns()
            stage_timing = profiler.snapshot_ms()
            timing = {
                "reader_ms": _elapsed_ms(
                    output.prepared.reader_start_ns, output.prepared.reader_end_ns
                ),
                "reader_input_wait_ms": _elapsed_ms(
                    output.prepared.task.enqueued_ns, output.prepared.reader_dequeue_ns
                ),
                "pinned_slot_wait_ms": _elapsed_ms(
                    output.prepared.reader_dequeue_ns, output.prepared.reader_start_ns
                ),
                "gpu_input_wait_ms": _elapsed_ms(output.prepared.ready_put_ns, output.gpu_start_ns),
                "gpu_stage_ms": _elapsed_ms(output.gpu_start_ns, output.gpu_end_ns),
                "cpu_finalize_ms": _elapsed_ms(finalize_start, finalize_end),
                "candidate_gpu_core_ms": float(
                    output.gpu_timing_ms.get(
                        "candidate_gpu_core_ms", _elapsed_ms(output.gpu_start_ns, output.gpu_end_ns)
                    )
                ),
                **{key: float(value) for key, value in output.gpu_timing_ms.items()},
                **{key: float(value) for key, value in stage_timing.items()},
                "pipeline_start_ns": float(output.prepared.reader_start_ns),
                "finalize_end_ns": float(finalize_end),
            }
            return PipelineImageResult(
                index=output.prepared.task.index,
                image_path=output.prepared.task.image_path,
                rows=rows,
                proposal_count=sum(not row.get("empty") for row in rows),
                timing=timing,
                tile_stats=output.tile_stats,
            )
        finally:
            self._put_bounded("free_slots", self._slots, slot)

    def _rows_for_proposals(
        self,
        image_path: Path,
        gray: np.ndarray,
        roi_xyxy: list[int],
        proposals: list[Proposal],
    ) -> list[dict[str, Any]]:
        image_id = image_path.stem
        proposal_cfg = self.cfg.postprocess["proposal"]
        default_padding = int(proposal_cfg.get("padding_px", 24))
        rows: list[dict[str, Any]] = []
        if not proposals:
            return [
                _proposal_row(
                    image_path, image_id, roi_xyxy, None, 0, None, None, None, default_padding
                )
            ]
        for index, proposal in enumerate(proposals):
            padding = adaptive_padding_for_bbox(proposal.bbox_xyxy, proposal_cfg)
            crop_bbox = expand_bbox(
                proposal.bbox_xyxy,
                padding,
                (gray.shape[1], gray.shape[0]),
                clip_xyxy=roi_xyxy,
            )
            rows.append(
                _proposal_row(
                    image_path,
                    image_id,
                    roi_xyxy,
                    proposal,
                    index,
                    None,
                    None,
                    None,
                    padding,
                    crop_bbox,
                )
            )
        return rows

    def _writer(
        self,
        result_queue: queue.Queue[Any],
        manifest: TextIO,
        image_count: int,
        written: list[PipelineImageResult],
    ) -> None:
        pending: dict[int, PipelineImageResult] = {}
        next_index = 0
        try:
            while next_index < image_count and not self._stop.is_set():
                result = self._get_bounded("writer_input", result_queue)
                if not isinstance(result, PipelineImageResult):
                    raise TypeError(f"invalid writer result: {type(result).__name__}")
                if result.index in pending or result.index < next_index:
                    raise RuntimeError(f"duplicate pipeline image index: {result.index}")
                pending[result.index] = result
                while next_index in pending:
                    item = pending.pop(next_index)
                    writer_start = _now_ns()
                    payload = serialize_jsonl(item.rows)
                    serialize_end = _now_ns()
                    manifest.write(payload)
                    writer_end = _now_ns()
                    item.timing.update(
                        {
                            "writer_queue_wait_ms": _elapsed_ms(
                                int(item.timing["finalize_end_ns"]), writer_start
                            ),
                            "serialize_json_ms": _elapsed_ms(writer_start, serialize_end),
                            "writer_ms": _elapsed_ms(writer_start, writer_end),
                            "pipeline_latency_ms": _elapsed_ms(
                                int(item.timing["pipeline_start_ns"]), writer_end
                            ),
                        }
                    )
                    # The manifest owns serialized proposal rows after commit. Retaining
                    # every dict here would make proposal memory grow with stream length.
                    item.rows.clear()
                    written.append(item)
                    next_index += 1
            manifest.flush()
        except BaseException as exc:
            self._fail(exc)

    def run(self, image_paths: Iterable[str | Path], manifest_path: str | Path | None = None) -> PipelineRunResult:
        paths = [Path(path).resolve() for path in image_paths]
        if not paths:
            raise ValueError("candidate pipeline requires at least one image")
        if threading.get_ident() != self._owner_thread:
            raise RuntimeError("CandidatePipeline.run must execute on its construction thread")
        if self.options.microbatch_images != 1:
            raise NotImplementedError("microbatch_images=2 is an isolated experiment, not the formal path")

        self.out_dir.mkdir(parents=True, exist_ok=True)
        output_path = Path(manifest_path).resolve() if manifest_path else self.out_dir / "proposals.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        depth = self.options.queue_depth
        task_queue: queue.Queue[Any] = queue.Queue(maxsize=depth)
        ready_queue: queue.Queue[Any] = queue.Queue(maxsize=depth)
        result_queue: queue.Queue[Any] = queue.Queue(maxsize=depth)
        producer = threading.Thread(
            target=self._producer, args=(paths, task_queue), name="candidate-producer", daemon=False
        )
        readers = [
            threading.Thread(
                target=self._reader,
                args=(task_queue, ready_queue),
                name=f"candidate-reader-{index}",
                daemon=False,
            )
            for index in range(self.options.reader_workers)
        ]
        written: list[PipelineImageResult] = []
        started_ns = _now_ns()
        futures: set[Future[PipelineImageResult]] = set()
        alive_thread_names: list[str] = []
        with output_path.open("w", encoding="utf-8", buffering=1024 * 1024) as manifest:
            writer = threading.Thread(
                target=self._writer,
                args=(result_queue, manifest, len(paths), written),
                name="candidate-writer",
                daemon=False,
            )
            producer.start()
            for reader in readers:
                reader.start()
            writer.start()
            stopped_readers = 0
            pending_ready: dict[int, _Prepared] = {}
            next_index = 0
            try:
                with ThreadPoolExecutor(
                    max_workers=self.options.cpu_finalize_workers,
                    thread_name_prefix="candidate-finalize",
                ) as finalize_pool:
                    while next_index < len(paths):
                        self._raise_if_failed()
                        prepared = pending_ready.pop(next_index, None)
                        while prepared is None:
                            item = self._get_bounded("gpu_input", ready_queue)
                            if item is _STOP:
                                stopped_readers += 1
                                if stopped_readers == self.options.reader_workers and not pending_ready:
                                    raise RuntimeError("readers stopped before all images were prepared")
                                continue
                            if not isinstance(item, _Prepared):
                                raise TypeError(f"invalid GPU input: {type(item).__name__}")
                            if item.task.index in pending_ready or item.task.index < next_index:
                                raise RuntimeError(f"duplicate prepared image index: {item.task.index}")
                            if item.task.index == next_index:
                                prepared = item
                            else:
                                pending_ready[item.task.index] = item
                        gpu_output = self._gpu_stage(prepared)
                        future = finalize_pool.submit(self._finalize, gpu_output)
                        future.add_done_callback(
                            lambda done: self._finish_finalize(done, result_queue)
                        )
                        futures.add(future)
                        completed_futures = [item for item in futures if item.done()]
                        for completed_future in completed_futures:
                            completed_future.result()
                            futures.remove(completed_future)
                        next_index += 1
                    for future in list(futures):
                        future.result()
                    futures.clear()
                writer.join()
                self._raise_if_failed()
            except BaseException as exc:
                self._fail(exc)
                raise
            finally:
                self._stop.set()
                producer.join(timeout=10.0)
                for reader in readers:
                    reader.join(timeout=10.0)
                writer.join(timeout=10.0)
                all_threads = [producer, *readers, writer]
                alive_thread_names = [thread.name for thread in all_threads if thread.is_alive()]

        finished_ns = _now_ns()
        indices = [item.index for item in written]
        counts = Counter(indices)
        duplicates = sorted(index for index, count in counts.items() if count > 1)
        missing = sorted(set(range(len(paths))) - set(indices))
        return PipelineRunResult(
            manifest_path=output_path,
            per_image=written,
            started_ns=started_ns,
            finished_ns=finished_ns,
            completed=len(written),
            failed=0,
            duplicate_indices=duplicates,
            missing_indices=missing,
            output_order_exact=indices == list(range(len(paths))),
            max_queue_sizes=dict(self._max_queue_sizes),
            thread_names_after_join=alive_thread_names,
        )

    def _finish_finalize(
        self, future: Future[PipelineImageResult], result_queue: queue.Queue[Any]
    ) -> None:
        try:
            result = future.result()
            self._put_bounded("writer_input", result_queue, result)
        except BaseException as exc:
            self._fail(exc)
