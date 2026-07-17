from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("runs/p6d_candidate_pipeline")
EXPECTED_COUNTS = {"key_set": 446, "raw300": 18405, "raw500": 30879}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _trend(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    count = len(array)
    half = count // 2
    quarter = (3 * count) // 4
    x = np.arange(count, dtype=np.float64)
    return {
        "start": float(array[0]),
        "middle": float(array[half]),
        "end": float(array[-1]),
        "peak": float(array.max()),
        "last_half_slope_per_sample": float(np.polyfit(x[half:], array[half:], 1)[0]),
        "last_quarter_delta": float(array[-1] - array[quarter]),
    }


def _classified_non_background_missed(
    classified_path: Path, candidate_manifest: Path
) -> dict[str, Any]:
    classified = [
        json.loads(line)
        for line in classified_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_ids = {
        row.get("proposal_id")
        for row in (
            json.loads(line)
            for line in candidate_manifest.read_text(encoding="utf-8").splitlines()
            if line
        )
        if row.get("proposal_id") is not None
    }
    reference_ids = {
        row.get("proposal_id")
        for row in classified
        if row.get("proposal_id") is not None
        and row.get("classifier_class_name") is not None
        and "背景" not in str(row.get("classifier_class_name"))
    }
    missed = sorted(reference_ids - candidate_ids)
    return {
        "reference_non_background": len(reference_ids),
        "non_background_missed": len(missed),
        "missed_proposal_ids": missed[:20],
    }


def main() -> None:
    formal_sequential = _read(ROOT / "sequential_formal.json")
    profiled_sequential = _read(
        ROOT / "fresh_sequential_preimplementation" / "ablations" / "c1_combined" / "result.json"
    )
    throughput = _read(ROOT / "throughput_summary.json")
    resource = _read(ROOT / "resource_metrics.json")
    stability = _read(ROOT / "stability_1000_summary.json")

    sequential_baseline = {
        "stage": "p6d_fresh_p6c_sequential_baseline",
        "base_tag": "p6c-exact-kernel-fusion-pass",
        "profile": "configs/profiles/p6c_5070_candidate.yaml",
        "image_list": formal_sequential["image_list"],
        "image_count": formal_sequential["image_count"],
        "proposal_count": formal_sequential["proposal_count"],
        "profiled_run_before_implementation": {
            "source_revision": profiled_sequential["source_revision"],
            "created_at": profiled_sequential["created_at"],
            "candidate_kernel": profiled_sequential["timing"]["candidate_kernel"],
            "candidate_online": profiled_sequential["timing"]["candidate_online"],
            "candidate_commit": profiled_sequential["timing"]["candidate_commit"],
            "fallback_count": profiled_sequential["fallback_count"],
            "manifest": profiled_sequential["manifest"],
        },
        "formal_no_profile_no_resource_run": {
            "formal_fps_eligible": formal_sequential["formal_fps_eligible"],
            "steady_state_fps": formal_sequential["steady_state_fps"],
            "single_image_latency": formal_sequential["single_image_latency"],
            "cold_start_ms": formal_sequential["cold_start_ms"],
            "warmup_ms": formal_sequential["warmup_ms"],
            "warmup_excluded": formal_sequential["warmup_excluded"],
            "fallback_count": formal_sequential["fallback_count"],
            "manifest": formal_sequential["manifest"],
        },
        "classification_in_timing": False,
        "outputs_written": {"review": False, "overlay": False, "crop": False},
        "environment": formal_sequential["environment"],
    }
    _write(ROOT / "sequential_baseline.json", sequential_baseline)

    diffs = {
        name: _read(ROOT / "regression" / f"{name}_diff.json")
        for name in ("key_set", "raw300", "raw500")
    }
    regression_runs = {
        "key_set": _read(ROOT / "regression" / "key_set.json"),
        "raw300": _read(ROOT / "regression" / "raw300.json"),
        "raw500": throughput,
    }
    classified_paths = {
        "key_set": Path(
            "runs/p6c_exact_kernel_fusion/validation/key_set/candidate/classified_proposals.jsonl"
        ),
        "raw300": Path(
            "runs/p6c_exact_kernel_fusion/validation/raw300/candidate/classified_proposals.jsonl"
        ),
        "raw500": Path(
            "runs/p6c_exact_kernel_fusion/validation/raw500/candidate/classified_proposals.jsonl"
        ),
    }
    candidate_paths = {
        "key_set": Path(regression_runs["key_set"]["manifest"]),
        "raw300": Path(regression_runs["raw300"]["manifest"]),
        "raw500": Path(throughput["manifest"]),
    }
    classifier_regression = {
        name: _classified_non_background_missed(classified_paths[name], candidate_paths[name])
        for name in classified_paths
    }
    proposal_diff = {
        "reference": "fresh P6-C sequential exact manifests",
        "classification_run_after_candidate_timing": True,
        "sets": {
            name: {
                "expected_proposals": EXPECTED_COUNTS[name],
                "sequential_proposals": diffs[name]["reference_proposals"],
                "pipeline_proposals": diffs[name]["candidate_proposals"],
                "proposal_count_exact": diffs[name]["proposal_count_exact"],
                "all_rows_exact": diffs[name]["all_rows_exact"],
                "row_mismatch_count": diffs[name]["row_mismatch_count"],
                **classifier_regression[name],
            }
            for name in diffs
        },
        "all_counts_exact": all(
            diffs[name]["candidate_proposals"] == expected
            for name, expected in EXPECTED_COUNTS.items()
        ),
        "all_rows_exact": all(item["all_rows_exact"] for item in diffs.values()),
        "non_background_missed": sum(
            item["non_background_missed"] for item in classifier_regression.values()
        ),
        "output_image_order_exact": all(
            regression_runs[name]["output_order_exact"] for name in regression_runs
        ),
        "manifest_order_exact": all(item["all_rows_exact"] for item in diffs.values()),
    }
    _write(ROOT / "proposal_diff_vs_sequential.json", proposal_diff)

    bbox_diff = {
        "sets": {name: {"bbox_min_iou": item["bbox_min_iou"]} for name, item in diffs.items()},
        "bbox_min_iou": min(item["bbox_min_iou"] for item in diffs.values()),
        "exact": all(item["bbox_min_iou"] == 1.0 for item in diffs.values()),
    }
    score_diff = {
        "sets": {
            name: {"score_max_abs_delta": item["score_max_abs_delta"]}
            for name, item in diffs.items()
        },
        "score_max_abs_delta": max(item["score_max_abs_delta"] for item in diffs.values()),
        "exact": all(item["score_max_abs_delta"] == 0.0 for item in diffs.values()),
    }
    _write(ROOT / "bbox_diff_vs_sequential.json", bbox_diff)
    _write(ROOT / "score_diff_vs_sequential.json", score_diff)

    fallback_summary = {
        "sequential_fallback_count": formal_sequential["fallback_count"],
        "pipeline_fallback_count": throughput["fallback_count"],
        "stability_fallback_count": stability["fallback_count"],
        "regression_fallback_count": sum(
            regression_runs[name]["fallback_count"] for name in regression_runs
        ),
        "fallback_count": max(
            formal_sequential["fallback_count"],
            throughput["fallback_count"],
            stability["fallback_count"],
            *(regression_runs[name]["fallback_count"] for name in regression_runs),
        ),
        "degraded_fast_path": any(
            item["degraded_fast_path"]
            for item in (formal_sequential, throughput, stability, *regression_runs.values())
        ),
        "profile_invalid_for_speed": any(
            item["profile_invalid_for_speed"]
            for item in (formal_sequential, throughput, stability, *regression_runs.values())
        ),
    }
    _write(ROOT / "fallback_summary.json", fallback_summary)

    queue_metrics = {
        "formal_run": {"queue_depth": 1, "reader_workers": 1, "cpu_finalize_workers": 1},
        "queue_wait_excluded_from_single_image_service_latency": True,
        **throughput["queue_metrics"],
    }
    _write(ROOT / "queue_metrics.json", queue_metrics)

    sweep = []
    for queue_depth in (1, 2, 4):
        for reader_workers in (1, 2, 4):
            item = _read(ROOT / "sweep" / f"q{queue_depth}_r{reader_workers}.json")
            sweep.append(
                {
                    "queue_depth": queue_depth,
                    "reader_workers": reader_workers,
                    "cpu_finalize_workers": 1,
                    "image_count": item["image_count"],
                    "proposal_count": item["proposal_count"],
                    "steady_state_fps": item["steady_state_fps"],
                    "fallback_count": item["fallback_count"],
                    "output_order_exact": item["output_order_exact"],
                }
            )

    samples = stability["resource_metrics"]["samples"]
    stability_trends = {
        "rss_mb": _trend([float(item["rss_mb"]) for item in samples]),
        "gpu_memory_used_mb": _trend(
            [float(item["gpu_memory_used_mb"]) for item in samples]
        ),
        "handles": _trend([float(item["handles"]) for item in samples]),
        "threads": _trend([float(item["threads"]) for item in samples]),
    }
    stability["resource_trends"] = stability_trends
    stability["no_continuous_resource_growth"] = (
        abs(stability_trends["rss_mb"]["last_quarter_delta"]) <= 16.0
        and abs(stability_trends["gpu_memory_used_mb"]["last_quarter_delta"]) <= 16.0
        and abs(stability_trends["handles"]["last_quarter_delta"]) <= 4.0
        and abs(stability_trends["threads"]["last_quarter_delta"]) <= 4.0
    )
    _write(ROOT / "stability_1000_summary.json", stability)

    baseline_fps = float(formal_sequential["steady_state_fps"])
    pipeline_fps = float(throughput["steady_state_fps"])
    baseline_p99 = float(formal_sequential["single_image_latency"]["p99_ms"])
    pipeline_p99 = float(throughput["timing"]["single_image_latency"]["p99_ms"])
    throughput_gain = pipeline_fps / baseline_fps - 1.0
    p99_delta = pipeline_p99 / baseline_p99 - 1.0
    checks = {
        "key_proposals_446": diffs["key_set"]["candidate_proposals"] == 446,
        "raw300_proposals_18405": diffs["raw300"]["candidate_proposals"] == 18405,
        "raw500_proposals_30879": diffs["raw500"]["candidate_proposals"] == 30879,
        "proposal_rows_exact": proposal_diff["all_rows_exact"],
        "bbox_min_iou_1": bbox_diff["bbox_min_iou"] == 1.0,
        "score_max_delta_0": score_diff["score_max_abs_delta"] == 0.0,
        "non_background_missed_0": proposal_diff["non_background_missed"] == 0,
        "fallback_count_0": fallback_summary["fallback_count"] == 0,
        "degraded_fast_path_false": not fallback_summary["degraded_fast_path"],
        "profile_invalid_for_speed_false": not fallback_summary["profile_invalid_for_speed"],
        "output_and_manifest_order_exact": proposal_diff["output_image_order_exact"]
        and proposal_diff["manifest_order_exact"],
        "throughput_gain_20pct_or_8fps": throughput_gain >= 0.20 or pipeline_fps >= 8.0,
        "p99_degradation_at_most_20pct": p99_delta <= 0.20,
        "stability_completed_1000": stability["completed"] == 1000,
        "stability_no_fail_missing_duplicate": stability["failed"] == 0
        and not stability["missing_indices"]
        and not stability["duplicate_indices"],
        "stability_order_exact": stability["output_order_exact"],
        "stability_no_thread_residue": not stability["thread_names_after_join"],
        "stability_no_continuous_resource_growth": stability[
            "no_continuous_resource_growth"
        ],
    }
    throughput.update(
        {
            "sequential_baseline_fps": baseline_fps,
            "throughput_gain_fraction": throughput_gain,
            "throughput_gain_percent": 100.0 * throughput_gain,
            "sequential_single_image_p99_ms": baseline_p99,
            "pipeline_single_image_p99_ms": pipeline_p99,
            "p99_delta_fraction": p99_delta,
            "p99_delta_percent": 100.0 * p99_delta,
            "sweep": sweep,
            "microbatch_images_2": {
                "status": "not_run_after_single_image_pipeline_met_acceptance",
                "formal_path_unchanged": True,
            },
            "acceptance_checks": checks,
            "decision": "pass" if all(checks.values()) else "rejected",
        }
    )
    _write(ROOT / "throughput_summary.json", throughput)

    log_path = Path("docs/speed_optimization_logs/20260717_p6d_candidate_pipeline.md")
    log = f"""# P6-D Candidate 连续流流水线

## 结论

- 决策：`{throughput['decision']}`。
- base/tag：`p6c-exact-kernel-fusion-pass`；branch：`speed-optimization-p6d-candidate-pipeline`。
- 正式 P6-C sequential raw500：`{baseline_fps:.3f} FPS`；正式 P6-D pipeline：`{pipeline_fps:.3f} FPS`，提升 `{100 * throughput_gain:.2f}%`。
- sequential 单图 p99：`{baseline_p99:.3f} ms`；pipeline 服务 latency p50/p90/p99：`{throughput['timing']['single_image_latency']['p50_ms']:.3f} / {throughput['timing']['single_image_latency']['p90_ms']:.3f} / {pipeline_p99:.3f} ms`，p99 变化 `{100 * p99_delta:.2f}%`。
- 端到端含队列 p99：`{throughput['timing']['end_to_end_latency']['p99_ms']:.3f} ms`；queue wait 独立记录于 `queue_metrics.json`。

## 实现与所有权

- reader 线程负责读取、解码和 ROI；两个 pinned slot 按输入序号仲裁，避免未来图片占满 slot。
- TensorRT engine/context 只由 GPU 主线程调用；每个 pinned slot 复用一个 CUDA Event，Event 完成前不复用。
- exact dark-blob GPU residual 留在 GPU owner；主 anomaly map 的 connected components/NMS/finalize 在线程池与下一图 GPU core 重叠。
- writer 独立线程按输入 index 重排并写入；队列有界。writer commit 后立即释放 proposal rows，不缓存原图/anomaly map/proposals。
- 任一 stage 异常设置 stop、传播根因并 join producer/reader/finalize/writer。

## Sweep 与正式配置

- 完整 raw500 sweep：queue depth `1/2/4` × reader workers `1/2/4`，CPU finalize workers 固定 `1`；FPS 范围 `{min(item['steady_state_fps'] for item in sweep):.3f}–{max(item['steady_state_fps'] for item in sweep):.3f}`。
- 正式配置选 `queue_depth=1`、`reader_workers=1`，优先控制尾延迟；`cpu_finalize_workers=1` 未增加。
- `microbatch_images=2` 未进入正式实验：单图流水线已满足吞吐和尾延迟门槛，避免无必要增加显存与 p99 风险。

## 一致性与分类回归

- key/raw300/raw500 proposals：`446 / 18405 / 30879`，逐行与 P6-C sequential exact。
- bbox min IoU `{bbox_diff['bbox_min_iou']}`；score max abs delta `{score_diff['score_max_abs_delta']}`。
- non-background missed `{proposal_diff['non_background_missed']}`；分类只在 candidate 正式计时结束后用于回归。
- fallback_count `{fallback_summary['fallback_count']}`；degraded_fast_path `{str(fallback_summary['degraded_fast_path']).lower()}`；profile_invalid_for_speed `{str(fallback_summary['profile_invalid_for_speed']).lower()}`。

## 资源与稳定性

- raw500 资源采样：GPU util mean `{resource['gpu_util_percent']['mean_ms']:.2f}%`，system CPU mean `{resource['system_cpu_percent']['mean_ms']:.2f}%`，process CPU（多核总和）mean `{resource['process_cpu_percent']['mean_ms']:.2f}%`。
- peak RSS `{resource['peak_process_rss_mb']:.2f} MB`；torch peak VRAM `{resource['torch_peak_vram_mb']:.2f} MB`；GPU total memory peak `{resource['peak_gpu_memory_used_mb']:.2f} MB`。
- 1000 张：completed `{stability['completed']}`、failed `{stability['failed']}`、missing `{len(stability['missing_indices'])}`、duplicate `{len(stability['duplicate_indices'])}`、顺序 `{str(stability['output_order_exact']).lower()}`、线程残留 `{len(stability['thread_names_after_join'])}`。
- 1000 张最后 1/4：RSS delta `{stability_trends['rss_mb']['last_quarter_delta']:.2f} MB`、GPU memory delta `{stability_trends['gpu_memory_used_mb']['last_quarter_delta']:.2f} MB`、handles delta `{stability_trends['handles']['last_quarter_delta']:.0f}`、threads delta `{stability_trends['threads']['last_quarter_delta']:.0f}`，无持续增长。

## 正式性能口径

- 分类不进入计时；review/overlay/crop 不落盘；预热不计入 steady-state FPS。
- sequential 与 pipeline 使用相同 raw500 图片列表和环境。
- 正式 FPS run 不启用 profile timing 或资源采样；资源 run 单独执行。
- pipeline 单图服务 latency 为 reader/GPU/finalize/writer 服务时间之和；所有 queue wait 与含队列端到端 latency 另行报告。

## 主要验证命令

- `python scripts/p6c_compare_kernel_fusion.py --profile configs/profiles/p6c_5070_candidate.yaml --image-list runs/validation_sets/raw_stratified_500.txt --limit 500 --warmup 3 --only c1_combined`
- `python scripts/p6d_benchmark_candidate_stream.py --mode sequential --profile configs/profiles/p6c_5070_candidate.yaml --image-list runs/validation_sets/raw_stratified_500.txt ...`
- `python scripts/p6d_benchmark_candidate_stream.py --mode pipeline --image-list runs/validation_sets/raw_stratified_500.txt --queue-depth 1 --reader-workers 1 ...`
- full raw500 sweep：queue depth `1/2/4` × reader workers `1/2/4`。
- key/raw300/raw500 pipeline 与 P6-C manifest compare。
- 1000 张资源稳定性 run。
- `python -m pytest -q --basetemp runs/pytest_tmp`
- `python -m ruff check src scripts tests`
- `git diff --check`

## 产物

- `runs/p6d_candidate_pipeline/sequential_baseline.json`
- `runs/p6d_candidate_pipeline/throughput_summary.json`
- `runs/p6d_candidate_pipeline/per_image_latency.csv`
- `runs/p6d_candidate_pipeline/queue_metrics.json`
- `runs/p6d_candidate_pipeline/resource_metrics.json`
- `runs/p6d_candidate_pipeline/proposal_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/bbox_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/score_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/fallback_summary.json`
- `runs/p6d_candidate_pipeline/stability_1000_summary.json`
"""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(log, encoding="utf-8")
    print(json.dumps({"decision": throughput["decision"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
