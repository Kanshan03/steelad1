from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from steelad.config import load_config
from steelad.infer.engine import PatchCoreInferEngine, infer_one_image
from steelad.infer.pipeline import CandidatePipeline, PipelineConfig
from steelad.patchcore.memory_bank import load_memory_bank


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=np.float64), fraction))


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "p50_ms": _percentile(values, 0.50),
        "p90_ms": _percentile(values, 0.90),
        "p99_ms": _percentile(values, 0.99),
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
    }


def _resolve_images(path: Path, limit: int, repeat_cycles: int) -> list[Path]:
    images: list[Path] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        image = Path(line).resolve()
        if not image.exists():
            raise FileNotFoundError(image)
        images.append(image)
        if limit > 0 and len(images) >= limit:
            break
    if not images:
        raise ValueError(f"No images found in {path}")
    return images * max(1, repeat_cycles)


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "pid": os.getpid(),
    }


class _ResourceSampler:
    def __init__(self, interval_seconds: float = 0.25) -> None:
        self.interval_seconds = interval_seconds
        self.stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self.thread = threading.Thread(target=self._run, name="p6d-resource-sampler")
        self._previous_process_time = time.process_time()
        self._previous_wall_time = time.perf_counter()
        self._previous_system_times: tuple[int, int, int] | None = None

    def start(self) -> None:
        self.thread.start()

    def close(self) -> list[dict[str, Any]]:
        self.stop.set()
        self.thread.join(timeout=10.0)
        return self.samples

    def _run(self) -> None:
        while not self.stop.wait(self.interval_seconds):
            sample: dict[str, Any] = {"timestamp": time.time()}
            try:
                sample.update(self._process_sample())
            except BaseException as exc:
                sample["process_probe_error"] = f"{type(exc).__name__}: {exc}"
            try:
                query = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=2.0,
                )
                if query.returncode == 0 and query.stdout.strip():
                    gpu_util, memory_used = query.stdout.splitlines()[0].split(",")[:2]
                    sample["gpu_util_percent"] = float(gpu_util.strip())
                    sample["gpu_memory_used_mb"] = float(memory_used.strip())
            except BaseException as exc:
                sample["gpu_probe_error"] = f"{type(exc).__name__}: {exc}"
            self.samples.append(sample)

    def _process_sample(self) -> dict[str, Any]:
        now_process = time.process_time()
        now_wall = time.perf_counter()
        wall_delta = max(now_wall - self._previous_wall_time, 1e-9)
        process_cpu = 100.0 * (now_process - self._previous_process_time) / wall_delta
        self._previous_process_time = now_process
        self._previous_wall_time = now_wall
        if os.name != "nt":
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            return {
                "process_cpu_percent": process_cpu,
                "system_cpu_percent": None,
                "rss_mb": float(usage.ru_maxrss) / 1024.0,
                "threads": threading.active_count(),
                "handles": None,
            }
        return {"process_cpu_percent": process_cpu, **self._windows_process_sample()}

    def _windows_process_sample(self) -> dict[str, Any]:
        from ctypes import wintypes

        size_t = ctypes.c_size_t

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", size_t),
                ("WorkingSetSize", size_t),
                ("QuotaPeakPagedPoolUsage", size_t),
                ("QuotaPagedPoolUsage", size_t),
                ("QuotaPeakNonPagedPoolUsage", size_t),
                ("QuotaNonPagedPoolUsage", size_t),
                ("PagefileUsage", size_t),
                ("PeakPagefileUsage", size_t),
                ("PrivateUsage", size_t),
            ]

        class FileTime(ctypes.Structure):
            _fields_ = [("low", wintypes.DWORD), ("high", wintypes.DWORD)]

        class ThreadEntry32(ctypes.Structure):
            _fields_ = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ThreadID", wintypes.DWORD),
                ("th32OwnerProcessID", wintypes.DWORD),
                ("tpBasePri", wintypes.LONG),
                ("tpDeltaPri", wintypes.LONG),
                ("dwFlags", wintypes.DWORD),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetProcessHandleCount.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(wintypes.DWORD),
        ]
        kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
        kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
        kernel32.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry32)]
        kernel32.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(ThreadEntry32)]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCountersEx),
            wintypes.DWORD,
        ]
        process = kernel32.GetCurrentProcess()
        counters = ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        if not psapi.GetProcessMemoryInfo(process, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError()
        handle_count = wintypes.DWORD()
        if not kernel32.GetProcessHandleCount(process, ctypes.byref(handle_count)):
            raise ctypes.WinError()

        snapshot = kernel32.CreateToolhelp32Snapshot(0x00000004, 0)
        thread_count = 0
        invalid_handle = ctypes.c_void_p(-1).value
        if snapshot != invalid_handle:
            entry = ThreadEntry32()
            entry.dwSize = ctypes.sizeof(entry)
            ok = kernel32.Thread32First(snapshot, ctypes.byref(entry))
            while ok:
                if int(entry.th32OwnerProcessID) == os.getpid():
                    thread_count += 1
                ok = kernel32.Thread32Next(snapshot, ctypes.byref(entry))
            kernel32.CloseHandle(snapshot)

        idle, kernel, user = FileTime(), FileTime(), FileTime()
        system_cpu: float | None = None
        if kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            current = tuple((item.high << 32) | item.low for item in (idle, kernel, user))
            previous = self._previous_system_times
            if previous is not None:
                idle_delta = current[0] - previous[0]
                total_delta = current[1] - previous[1] + current[2] - previous[2]
                if total_delta > 0:
                    system_cpu = 100.0 * (total_delta - idle_delta) / total_delta
            self._previous_system_times = current
        return {
            "system_cpu_percent": system_cpu,
            "rss_mb": counters.WorkingSetSize / (1024.0 * 1024.0),
            "vms_mb": counters.PrivateUsage / (1024.0 * 1024.0),
            "threads": thread_count,
            "python_threads": threading.active_count(),
            "handles": int(handle_count.value),
        }


def _resource_summary(samples: list[dict[str, Any]], peak_vram_mb: float) -> dict[str, Any]:
    def series(key: str) -> list[float]:
        return [float(item[key]) for item in samples if item.get(key) is not None]

    rss = series("rss_mb")
    gpu_memory = series("gpu_memory_used_mb")
    handles = series("handles")
    threads = series("threads")
    return {
        "sampling_run_only": True,
        "sample_count": len(samples),
        "process_cpu_percent": _stats(series("process_cpu_percent")),
        "system_cpu_percent": _stats(series("system_cpu_percent")),
        "gpu_util_percent": _stats(series("gpu_util_percent")),
        "peak_process_rss_mb": max(rss) if rss else 0.0,
        "rss_growth_mb": rss[-1] - rss[0] if len(rss) >= 2 else 0.0,
        "peak_gpu_memory_used_mb": max(gpu_memory) if gpu_memory else 0.0,
        "gpu_memory_growth_mb": gpu_memory[-1] - gpu_memory[0] if len(gpu_memory) >= 2 else 0.0,
        "torch_peak_vram_mb": peak_vram_mb,
        "handles_start": handles[0] if handles else None,
        "handles_end": handles[-1] if handles else None,
        "handles_growth": handles[-1] - handles[0] if len(handles) >= 2 else None,
        "threads_start": threads[0] if threads else None,
        "threads_end": threads[-1] if threads else None,
        "threads_growth": threads[-1] - threads[0] if len(threads) >= 2 else None,
        "samples": samples,
    }


def _warmup(cfg, engine, images: list[Path], out_dir: Path, count: int) -> list[float]:
    values: list[float] = []
    for image in images[: max(0, count)]:
        started = time.perf_counter_ns()
        infer_one_image(cfg, engine, image, out_dir, profile_timing=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        values.append((time.perf_counter_ns() - started) / 1_000_000.0)
    return values


def _run_sequential(args: argparse.Namespace, images: list[Path]) -> dict[str, Any]:
    cfg = load_config(args.config, args.profile)
    memory, _ = load_memory_bank(args.memory_bank)
    init_started = time.perf_counter_ns()
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    engine_init_ms = (time.perf_counter_ns() - init_started) / 1_000_000.0
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_ms = _warmup(cfg, engine, images, out_dir / "warmup", args.warmup)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sampler = _ResourceSampler() if args.resource_sampling else None
    if sampler:
        sampler.start()
    per_image: list[dict[str, Any]] = []
    manifest_path = out_dir / "proposals.jsonl"
    run_started = time.perf_counter_ns()
    with manifest_path.open("w", encoding="utf-8", buffering=1024 * 1024) as manifest:
        for index, image in enumerate(images):
            started = time.perf_counter_ns()
            serialized: list[str] = []
            result = infer_one_image(
                cfg,
                engine,
                image,
                out_dir,
                profile_timing=args.profile_timing,
                return_timing=args.profile_timing,
                serialized_jsonl_out=serialized,
            )
            if args.profile_timing:
                rows, timing = result
            else:
                rows = result
                timing = {}
            online_end = time.perf_counter_ns()
            manifest.write(serialized[0])
            commit_end = time.perf_counter_ns()
            per_image.append(
                {
                    "index": index,
                    "image_path": str(image),
                    "proposal_count": sum(not row.get("empty") for row in rows),
                    "candidate_kernel_ms": float(timing.get("candidate_kernel_ms", 0.0)),
                    "candidate_online_ms": float(
                        timing.get("candidate_online_ms", (online_end - started) / 1_000_000.0)
                    ),
                    "candidate_commit_ms": float(
                        timing.get("candidate_online_ms", (online_end - started) / 1_000_000.0)
                    )
                    + (commit_end - online_end) / 1_000_000.0,
                    "latency_ms": (commit_end - started) / 1_000_000.0,
                    "stage_timing_ms": timing,
                }
            )
        manifest.flush()
    run_finished = time.perf_counter_ns()
    samples = sampler.close() if sampler else []
    elapsed_seconds = (run_finished - run_started) / 1_000_000_000.0
    observability = engine.backend_observability(speed_sensitive=True)
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "mode": "sequential",
        "formal_fps_eligible": not args.profile_timing and not args.resource_sampling,
        "profile_timing": bool(args.profile_timing),
        "resource_sampling": bool(args.resource_sampling),
        "environment": _environment(),
        "image_list": str(Path(args.image_list).resolve()),
        "image_count": len(images),
        "proposal_count": sum(item["proposal_count"] for item in per_image),
        "engine_init_ms": engine_init_ms,
        "cold_start_ms": engine_init_ms + (warmup_ms[0] if warmup_ms else 0.0),
        "warmup_ms": warmup_ms,
        "warmup_excluded": True,
        "elapsed_seconds": elapsed_seconds,
        "steady_state_fps": len(images) / elapsed_seconds,
        "candidate_kernel": _stats([item["candidate_kernel_ms"] for item in per_image]),
        "candidate_online": _stats([item["candidate_online_ms"] for item in per_image]),
        "candidate_commit": _stats([item["candidate_commit_ms"] for item in per_image]),
        "single_image_latency": _stats([item["latency_ms"] for item in per_image]),
        "fallback_count": int(observability["fallback_count"]),
        "degraded_fast_path": bool(observability["degraded_fast_path"]),
        "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
        "backend_observability": observability,
        "peak_vram_mb": peak_vram,
        "manifest": str(manifest_path),
        "per_image": per_image,
        "resource_metrics": _resource_summary(samples, peak_vram) if sampler else None,
    }


def _pipeline_rows(result) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in result.per_image:
        row = {"index": item.index, "image_path": str(item.image_path)}
        row.update({key: value for key, value in item.timing.items() if not key.endswith("_ns")})
        row["service_latency_ms"] = sum(
            float(row.get(key, 0.0))
            for key in ("reader_ms", "gpu_stage_ms", "cpu_finalize_ms", "writer_ms")
        )
        row["proposal_count"] = item.proposal_count
        rows.append(row)
    return rows


def _run_pipeline(args: argparse.Namespace, images: list[Path]) -> dict[str, Any]:
    cfg = load_config(args.config, args.profile)
    memory, _ = load_memory_bank(args.memory_bank)
    init_started = time.perf_counter_ns()
    engine = PatchCoreInferEngine(cfg, checkpoint=args.checkpoint, memory=memory)
    engine_init_ms = (time.perf_counter_ns() - init_started) / 1_000_000.0
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    warmup_ms = _warmup(cfg, engine, images, out_dir / "warmup", args.warmup)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sampler = _ResourceSampler() if args.resource_sampling else None
    if sampler:
        sampler.start()
    options = PipelineConfig(
        queue_depth=args.queue_depth,
        reader_workers=args.reader_workers,
        cpu_finalize_workers=args.cpu_finalize_workers,
        microbatch_images=args.microbatch_images,
    )
    result = CandidatePipeline(
        cfg, engine, out_dir, options, profile_timing=args.profile_timing
    ).run(images)
    samples = sampler.close() if sampler else []
    per_image = _pipeline_rows(result)
    observability = engine.backend_observability(speed_sensitive=True)
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        if torch.cuda.is_available()
        else 0.0
    )
    timing_keys = [
        "service_latency_ms",
        "pipeline_latency_ms",
        "reader_ms",
        "gpu_stage_ms",
        "candidate_gpu_core_ms",
        "cpu_finalize_ms",
        "serialize_json_ms",
        "writer_ms",
        "reader_input_wait_ms",
        "pinned_slot_wait_ms",
        "gpu_input_wait_ms",
        "writer_queue_wait_ms",
    ]
    timing_stats = {
        key.removesuffix("_ms"): _stats([float(item.get(key, 0.0)) for item in per_image])
        for key in timing_keys
    }
    timing_stats["single_image_latency"] = timing_stats.pop("service_latency")
    timing_stats["end_to_end_latency"] = timing_stats.pop("pipeline_latency")
    return {
        "mode": "pipeline",
        "formal_fps_eligible": not args.profile_timing and not args.resource_sampling,
        "profile_timing": bool(args.profile_timing),
        "resource_sampling": bool(args.resource_sampling),
        "environment": _environment(),
        "image_list": str(Path(args.image_list).resolve()),
        "image_count": len(images),
        "proposal_count": sum(item["proposal_count"] for item in per_image),
        "engine_init_ms": engine_init_ms,
        "cold_start_ms": engine_init_ms + (warmup_ms[0] if warmup_ms else 0.0),
        "warmup_ms": warmup_ms,
        "warmup_excluded": True,
        "elapsed_seconds": result.elapsed_seconds,
        "steady_state_fps": result.completed / result.elapsed_seconds,
        "pipeline": {
            "queue_depth": args.queue_depth,
            "reader_workers": args.reader_workers,
            "cpu_finalize_workers": args.cpu_finalize_workers,
            "microbatch_images": args.microbatch_images,
            "pinned_buffer_count": 2,
        },
        "timing": timing_stats,
        "queue_metrics": {
            "max_queue_sizes": result.max_queue_sizes,
            "reader_input_wait": timing_stats["reader_input_wait"],
            "pinned_slot_wait": timing_stats["pinned_slot_wait"],
            "gpu_input_wait": timing_stats["gpu_input_wait"],
            "writer_queue_wait": timing_stats["writer_queue_wait"],
        },
        "completed": result.completed,
        "failed": result.failed,
        "duplicate_indices": result.duplicate_indices,
        "missing_indices": result.missing_indices,
        "output_order_exact": result.output_order_exact,
        "thread_names_after_join": result.thread_names_after_join,
        "fallback_count": int(observability["fallback_count"]),
        "degraded_fast_path": bool(observability["degraded_fast_path"]),
        "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
        "backend_observability": observability,
        "peak_vram_mb": peak_vram,
        "manifest": str(result.manifest_path),
        "per_image": per_image,
        "resource_metrics": _resource_summary(samples, peak_vram) if sampler else None,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    scalar_rows = [
        {key: value for key, value in row.items() if isinstance(value, (str, int, float, bool))}
        for row in rows
    ]
    fieldnames = sorted({key for row in scalar_rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scalar_rows)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _compare_manifests(reference_path: Path, candidate_path: Path) -> dict[str, Any]:
    reference = _load_rows(reference_path)
    candidate = _load_rows(candidate_path)
    reference_proposals = [row for row in reference if not row.get("empty")]
    candidate_proposals = [row for row in candidate if not row.get("empty")]
    bbox_ious: list[float] = []
    score_deltas: list[float] = []
    row_mismatches: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(reference, candidate, strict=False)):
        if left != right and len(row_mismatches) < 20:
            row_mismatches.append(
                {
                    "index": index,
                    "reference_proposal_id": left.get("proposal_id"),
                    "candidate_proposal_id": right.get("proposal_id"),
                }
            )
        left_bbox = left.get("bbox_xyxy")
        right_bbox = right.get("bbox_xyxy")
        if left_bbox is not None and right_bbox is not None:
            x1 = max(left_bbox[0], right_bbox[0])
            y1 = max(left_bbox[1], right_bbox[1])
            x2 = min(left_bbox[2], right_bbox[2])
            y2 = min(left_bbox[3], right_bbox[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area_left = (left_bbox[2] - left_bbox[0]) * (left_bbox[3] - left_bbox[1])
            area_right = (right_bbox[2] - right_bbox[0]) * (right_bbox[3] - right_bbox[1])
            bbox_ious.append(inter / max(1, area_left + area_right - inter))
            score_deltas.append(abs(float(left.get("score", 0.0)) - float(right.get("score", 0.0))))
    return {
        "reference_manifest": str(reference_path.resolve()),
        "candidate_manifest": str(candidate_path.resolve()),
        "reference_rows": len(reference),
        "candidate_rows": len(candidate),
        "reference_proposals": len(reference_proposals),
        "candidate_proposals": len(candidate_proposals),
        "row_count_exact": len(reference) == len(candidate),
        "proposal_count_exact": len(reference_proposals) == len(candidate_proposals),
        "all_rows_exact": reference == candidate,
        "row_mismatch_count": sum(
            left != right for left, right in zip(reference, candidate, strict=False)
        )
        + abs(len(reference) - len(candidate)),
        "row_mismatch_examples": row_mismatches,
        "bbox_min_iou": min(bbox_ious) if bbox_ious else 1.0,
        "score_max_abs_delta": max(score_deltas) if score_deltas else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the bounded P6-D candidate stream.")
    parser.add_argument("--mode", choices=("sequential", "pipeline", "compare"), required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/p6d_5070_candidate_stream.yaml")
    parser.add_argument("--image-list", default="runs/validation_sets/raw_stratified_500.txt")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--memory-bank", default="artifacts/memory_bank/memory_bank.pt")
    parser.add_argument("--out-dir", default="runs/p6d_candidate_pipeline/formal")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--per-image-csv")
    parser.add_argument("--resource-json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--repeat-cycles", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--queue-depth", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--reader-workers", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--cpu-finalize-workers", type=int, default=1)
    parser.add_argument("--microbatch-images", type=int, choices=(1, 2), default=1)
    parser.add_argument("--profile-timing", action="store_true")
    parser.add_argument("--resource-sampling", action="store_true")
    parser.add_argument("--reference-manifest")
    parser.add_argument("--candidate-manifest")
    args = parser.parse_args()

    output_path = Path(args.output_json).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "compare":
        if not args.reference_manifest or not args.candidate_manifest:
            raise ValueError("compare mode requires --reference-manifest and --candidate-manifest")
        payload = _compare_manifests(Path(args.reference_manifest), Path(args.candidate_manifest))
    else:
        images = _resolve_images(Path(args.image_list), args.limit, args.repeat_cycles)
        payload = _run_sequential(args, images) if args.mode == "sequential" else _run_pipeline(args, images)
        if args.per_image_csv:
            _write_csv(Path(args.per_image_csv).resolve(), payload["per_image"])
        if args.resource_json and payload.get("resource_metrics") is not None:
            resource_path = Path(args.resource_json).resolve()
            resource_path.parent.mkdir(parents=True, exist_ok=True)
            resource_path.write_text(
                json.dumps(payload["resource_metrics"], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {key: payload.get(key) for key in ("mode", "image_count", "proposal_count", "steady_state_fps", "fallback_count", "all_rows_exact")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
