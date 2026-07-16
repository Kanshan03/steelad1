# P6-A unified candidate profile

## 结论

- 判定：通过。
- base：`p4d-fast-profile-validation-pass` (`6ad3910`)。
- branch：`speed-optimization-p6a-unified-candidate-profile`。
- 本阶段只统一候选计时边界和 profiling；未改变候选算法、阈值、tile、memory bank、分类语义或分类配置，未修改 `configs/default.yaml`。
- key/raw300/raw500 相对 P4-D candidate 的 proposal id、数量、bbox、score 全量 exact；分类回归 non-background missed 合计为 `0`。
- fallback_count=`0`，degraded_fast_path=`false`，profile_invalid_for_speed=`false`。
- profiling=false 最大性能回退为 `-3.326%`，即没有回退，满足 `<=3%`。
- 历史 `121.450 ms -> 160.334 ms` 差距解释率 `100%`，`unexplained_ms=0.0`。

## 实现

- `StageProfiler` 在 profiling=false 时不创建 stage timing 字典，不创建 CUDA Event/NVTX 文本，不增加同步；CPU stage 使用 `perf_counter_ns()`。
- profiling=true 且 CUDA 可用时，GPU stage 使用 CUDA Event，在 `snapshot_ms()` 统一同步并解析；对应范围发出 `steelad::<stage>` NVTX range。
- `infer_one_image()` 增加并统一以下边界：
  - `read_decode`
  - `roi_tiling`
  - `candidate_gpu_core`
  - `proposal_finalize`
  - `materialize_crop_images`
  - `serialize_json`
  - `commit_json`
  - `candidate_kernel`
  - `candidate_online`
  - `candidate_commit`
- proposal rows 和内存 JSON buffer 完成后才关闭 `candidate_online`；分类所需 crop 随后由 `materialize_crop_images()` 生成，因此 crop 与分类均不进入 candidate 口径。
- `scripts/p4_validate_fast_profile.py` 和 `scripts/demo_batch_images.py` 分别报告 kernel/online/crop/serialize/commit，不再用包含 crop 的单一外层 wall time 代表 candidate。
- 新增全量边界采集、Nsight workload/wrapper、最终验收汇总脚本和定向测试。

## 统一计时结果

以下为 profiling=true 的多图真实读取结果；CUDA Event/NVTX、crop materialization 和 JSON flush 的开销只用于归因，不与 profiling=false fast 数字混用。

| set | images | proposals | kernel p50 ms | online p50 ms | commit p50 ms | crop p50 ms | serialize p50 ms | write/flush p50 ms | GPU core p50 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| key | 7 | 446 | 144.148 | 151.573 | 151.654 | 9.748 | 0.593 | 0.103 | 83.197 |
| raw300 | 300 | 18405 | 137.992 | 140.901 | 141.032 | 8.287 | 0.554 | 0.074 | 81.915 |
| raw500 | 500 | 30879 | 146.935 | 150.210 | 150.300 | 9.449 | 0.572 | 0.080 | 87.598 |

- 同图热缓存 unified `infer_one_image` profiling=false：p50 `128.812 ms`，p90 `132.353 ms`，p99 `134.954 ms`。
- 计划规定的 `benchmark_fast_candidate.ps1`：候选 mean `123.516 ms`、`8.096 FPS`；相对 P4-D `121.450 ms` 为 `+1.70%`，小于 3%。
- 多图真实读取 profiling=false：
  - raw300 p50 `151.943 ms`，P4-D 新鲜同环境基线 `157.171 ms`，变化 `-3.326%`。
  - raw500 p50 `152.815 ms`，P4-D 新鲜同环境基线 `158.921 ms`，变化 `-3.842%`。
- profiling=true 资源：peak allocated VRAM `374.641 MiB`。
- 独立资源采样 run（不计入正式速度）：30 张、15 个样本，GPU utilization mean/max `48.4%/74.0%`，GPU memory used peak `3358 MiB`，进程 CPU utilization `49.74%`。

## Timing gap decomposition

历史 P4-D 数据中，同一张 `1002.jpg` 同时存在热缓存 benchmark 和 integrated per-image 记录，因此差距按实际同图与多图数据拆解：

| component | ms |
| --- | ---: |
| 历史 raw300 integrated p50 - hot benchmark 总差距 | 38.884 |
| 同图 crop materialization | 8.474 |
| 同图已命名 candidate stage 相对 hot benchmark | -0.161 |
| 同图 integrated 未命名 host/wrapper 边界 | 10.980 |
| raw300 图像混合相对同图 integrated 的差异 | 19.591 |
| explained | 38.884 |
| unexplained_ms | 0.000 |

- explanation_rate=`1.0`。
- P4-D 历史 `infer_seconds` 不包含批量 JSONL 写入；P6-A 单独测得 raw300 serialize p50 `0.554 ms`、write/flush p50 `0.074 ms`，没有错误地把它们补进历史差距。
- raw300 candidate_online 与 ROI width 的 Pearson `r=0.297`，与 proposal count 的 `r=0.707`；raw500 分别为 `0.165` 和 `0.679`。三组原图 width 与 tile count 固定，相关系数无方差，记录为 `null`，不做虚假解释。
- crop 移出 candidate 是计时边界修正，不是端到端算法提速。

## 输出一致性与分类回归

| set | P4-D -> P6-A proposals | bbox vs P4-D | score vs P4-D | non-background missed | fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| key | 446 -> 446 | exact, min IoU 1.0 | exact, max abs delta 0 | 0 | 0 |
| raw300 | 18405 -> 18405 | exact, min IoU 1.0 | exact, max abs delta 0 | 0 | 0 |
| raw500 | 30879 -> 30879 | exact, min IoU 1.0 | exact, max abs delta 0 | 0 | 0 |

- 带分类 baseline vs candidate 的 raw300/raw500 全 proposal bbox min IoU 仍为 P4-D 已知的 `0.8571428571`；P6-A instrumentation 对 P4-D candidate 的逐 proposal bbox/score 则为 exact。
- 分类 background/top1/top3：key `100%/100%/100%`；raw300 `99.9946%/99.9946%/99.9946%`；raw500 `99.9968%/99.9968%/99.9968%`，与 P4-D 结果一致。

## Nsight Systems

- `scripts/p6a_capture_nsight.ps1` 已实际执行。
- preflight：`nsys` 不在 PATH，`available=false`、`timeline_captured=false`。
- 原因已写入 `runs/p6a_unified_candidate_profile/nsight/preflight.json` 和 `boundary_profile.json`；按计划不阻塞 P6-A。
- 若后续环境安装 `nsys`，wrapper 会对 20 张真实图片运行带 NVTX 的 workload 并输出 timeline。

## 产物

- `runs/p6a_unified_candidate_profile/boundary_profile.json`
- `runs/p6a_unified_candidate_profile/per_image_timing.csv`
- `runs/p6a_unified_candidate_profile/timing_gap_decomposition.json`
- `runs/p6a_unified_candidate_profile/proposal_diff_vs_p4d.json`
- `runs/p6a_unified_candidate_profile/fallback_summary.json`
- `runs/p6a_unified_candidate_profile/acceptance_summary.json`
- `runs/p6a_unified_candidate_profile/benchmark_fps.json`
- `runs/p6a_unified_candidate_profile/stage_profile.json`
- `runs/p6a_unified_candidate_profile/validation/{key_set,raw300,raw500}/`
- `runs/p6a_unified_candidate_profile/nsight/preflight.json`

## 验证

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 -Output runs/p6a_unified_candidate_profile/benchmark_fps.json`：通过，`123.516 ms`，fallback=0。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/key_set.txt --out-dir runs/p6a_unified_candidate_profile/validation/key_set --classify`：通过，`446 -> 446`，non-background missed=0。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/raw_stratified_300.txt --out-dir runs/p6a_unified_candidate_profile/validation/raw300 --classify`：通过，`18405 -> 18405`，non-background missed=0。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/raw_stratified_500.txt --out-dir runs/p6a_unified_candidate_profile/validation/raw500 --classify`：通过，`30879 -> 30879`，non-background missed=0。
- `python scripts/p6a_finalize_results.py`：通过，9 项 acceptance checks 全为 true，decision=pass。
- `python -m pytest -q --basetemp runs/pytest_tmp_p6a`：通过，`74 passed`。
- `python -m ruff check src scripts tests`：通过，`All checks passed!`。
- `git diff --check`：通过，无 whitespace error；仅有 Git 的 LF/CRLF 转换提示。

## 风险与回滚

- profiling=true 会在 stage snapshot 解析 CUDA Event 并同步，不能将该 run 的 wall throughput 当成正式 fast 数字；正式对比已使用 profiling=false 独立轮次。
- 资源采样会调用 `nvidia-smi`，其 run 已与正式 timing 隔离。
- 本阶段没有算法优化；关闭 profiling 后回到 P4-D 候选行为，proposal/bbox/score exact 结果已验证。
- 回滚仍可直接使用 tag `p4d-fast-profile-validation-pass` 和 `configs/profiles/fast_5070_candidate.yaml`。

## Tag

- 验收结论：pass。
- 目标 tag：`p6a-unified-candidate-profile-pass`。
