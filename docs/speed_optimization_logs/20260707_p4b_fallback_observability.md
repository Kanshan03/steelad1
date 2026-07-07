# P4-B fallback observability

## Summary

- 做了什么：为 feature/TensorRT、KNN、anomaly map rebuild、aux map、dark_blob 增加 requested/actual、fallback_count、fallback_reasons、degraded_fast_path、profile_invalid_for_speed 可观测字段。
- 没做什么：未修改 `configs/default.yaml`；未修改 tile strategy；未切换 YOLO/RT-DETR；未启用 compressed memory bank 或 backbone INT8。
- 影响范围：推理 engine、backend fallback 状态、benchmark/demo 输出 JSON、fallback 单元测试。

## Baseline

- 分支/commit：`speed-optimization-p4a-fast-profile` / `74fe436` (`p4a-fast-profile-pass`)
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`
- candidate no-save：`129.137 ms/张`
- fixed 7 图候选：`446 proposals`
- proposal_count：`446`
- classifier：top-1/top-3/background `100%`

## After

- 分支/commit：`speed-optimization-p4b-fallback-observability` / working tree on `5fcfbe9`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`
- candidate no-save：`121.450 ms/张`
- core anomaly map：`95.396 ms/张`
- proposal postprocess：`26.054 ms/张`
- benchmark 输出：`runs/fast_5070_candidate/benchmark_fps.json`
- proposal_count：`31`
- backend actual：feature `tensorrt`，KNN `fp16_gemm_stream_top1`，map `gpu_fused`，aux `torch`，dark_blob `torch`
- fallback_count：`0`
- degraded_fast_path：`false`
- profile_invalid_for_speed：`false`

## Output Consistency

- proposal_count diff：未改候选生成阈值、tile strategy、memory bank 或 classifier bridge；正常 fast benchmark 单图 proposal_count 为 `31`。
- score diff：未做候选语义对比，本阶段仅增加 fallback 元数据。
- bbox diff：未做候选语义对比，本阶段仅增加 fallback 元数据。
- classifier diff：demo fallback 验证走原分类流程，未改 classifier。
- overlay 抽查：`runs/fast_5070_review/p4b_missing_trt_demo`
- fallback_count：正常 fast path 为 `0`；手动 TensorRT fallback probe 为 `2`。

## Validation

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`：通过，candidate no-save `121.450 ms/张`，proposal_count `31`，fallback_count `0`。
- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 -Trt512Engine artifacts/trt/missing.engine`：按 benchmark 默认 no-fallback fail-fast，退出码 `1`，原因 `TensorRT 512 engine not found: artifacts/trt/missing.engine`；sidecar `runs/fast_5070_candidate/benchmark_fps.failfast.json` 写入 `profile_invalid_for_speed=true`。
- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 -Trt512Engine artifacts/trt/missing.engine -AllowTrtFallback -Warmup 0 -Repeats 1 -StageProfileRepeats 1 -Output runs/fast_5070_candidate/benchmark_fps_missing_trt_fallback.json`：通过，feature actual `mixed:pytorch,tensorrt`，fallback_count `2`，profile_invalid_for_speed `true`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016" -ReviewMode -Trt512Engine artifacts/trt/missing.engine -OutDir runs/fast_5070_review/p4b_missing_trt_demo`：通过，fallback_count `2`，degraded_fast_path `true`，profile_invalid_for_speed `false`。
- `python -m pytest -q`：通过，`70 passed`。执行时将 `PATH` 指向 `steelad-trt` 环境，并将 pytest 临时目录放在仓库 `.tmp` 下以避开系统 temp 权限问题。
- `python -m ruff check src scripts tests`：通过。
- `git diff --check`：通过，仅有 Git 的 LF/CRLF 提示。

## Risks

- 召回风险：本阶段未修改候选阈值、tile strategy、memory bank 或后处理语义；fallback probe 的 PyTorch/TRT 混合结果不能计入 fast 性能。
- 误检风险：正常 fast path fallback_count 为 `0`；fallback 路径会显式标记 degraded/invalid，避免误当 fast 结果。
- fallback 风险：benchmark 默认仍 fail-fast；显式 `-AllowTrtFallback` 时会完成并写入 `profile_invalid_for_speed=true`。
- 部署风险：demo/review 允许 fallback，但会写入 `degraded_fast_path=true` 供审阅和日志消费。

## Next

- 下一步：P4-C baseline vs fast 自动验证脚本。
- 阻塞项：无。
