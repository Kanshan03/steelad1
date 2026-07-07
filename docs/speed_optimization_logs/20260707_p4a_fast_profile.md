# P4-A fast profile

## Summary

- 做了什么：新增 `fast_5070_candidate.yaml` 和 `fast_5070_review.yaml`，把 P3-B/P3-D/P3-E 快路径固化到显式 profile；新增 benchmark/demo wrapper；补充 profile 断言测试。
- 没做什么：未修改 `configs/default.yaml`；未切换 YOLO/RT-DETR；未改监督检测主线；未启用 compressed memory bank、P3-C tile strategy 或 backbone INT8。
- 影响范围：新增 fast profile、PowerShell wrapper、profile 默认行为测试。

## Baseline

- 分支/commit：`speed-optimization-p3e-postprocess-gpu` / `5cf30c5`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -NoTrtFallback -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused -AuxMapBackend torch -DarkBlobBackend torch -EnableDarkBlobTrigger -Output runs/p3e_postprocess_eval/benchmark_fps.json`
- candidate no-save：`120.459 ms/张`
- fixed 7 图候选：`446 proposals`
- proposal_count：`446`
- classifier：top-1/top-3/background `100%`

## After

- 分支/commit：`speed-optimization-p4a-fast-profile` / working tree on `5cf30c5`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`
- candidate no-save：`129.137 ms/张`
- core anomaly map：`100.152 ms/张`
- proposal postprocess：`28.985 ms/张`
- benchmark 输出：`runs/fast_5070_candidate/benchmark_fps.json`
- fixed 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -ReviewMode -OutDir runs/fast_5070_review/fixed7_acceptance`
- fixed 7 图候选：`446 proposals`
- online/no-save demo：`powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -OutDir runs/fast_5070_candidate/fixed7_acceptance`，候选推理 `1.230s / 7 张`，`446 proposals`
- classifier bridge：`input_mode=in_memory`，`batch_size=128`，本次 `input_mode_used=in_memory`，`crop_rows=446`

## Output Consistency

- reference：`runs/p3e_postprocess_eval_fixed7/classified_proposals.jsonl`
- candidate：`runs/fast_5070_review/fixed7_acceptance/classified_proposals.jsonl`
- proposal_count diff：`446 -> 446`，delta `0`
- per-image proposal delta：全部 `0`
- score diff：mean/max abs delta `0.0`
- bbox diff：min/mean IoU `1.0`，max center distance `0 px`
- classifier diff：background match `100%`，top-1 match `100%`，top-3 exact `100%`
- missed：`0`，非背景 missed `0`
- fallback_count：`0`，`degraded_fast_path=false`

## Validation

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`：通过，candidate no-save `129.137 ms/张`，proposal count `31`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -ReviewMode -OutDir runs/fast_5070_review/fixed7_acceptance`：通过，固定 7 图 `446 proposals`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -OutDir runs/fast_5070_candidate/fixed7_acceptance`：通过，online/no-save 固定 7 图 `446 proposals`。
- `python -m pytest -q`：通过，`65 passed`。首次使用系统 temp 目录时遇到权限错误，改用仓库内 `.tmp_pytest` 后通过。
- `python -m ruff check src scripts tests`：通过。
- `git diff --check`：通过，仅提示 `tests/test_runtime_defaults.py` 下次 Git 写入时会从 LF 转为 CRLF。

## Risks

- 召回风险：固定 7 图与 P3-E 输出逐框一致，非背景 missed 为 `0`；扩样验证仍属于 P4-D。
- 误检风险：proposal_count、bbox、score、classifier 均与 P3-E 固定集一致。
- fallback 风险：benchmark 默认 `--no-trt-fallback` fail-fast；demo 默认允许 fallback 并在 `batch_summary.json` / `run_metadata.json` 写入 fast_profile degraded 字段。更完整 backend actual 元数据留到 P4-B。
- 部署风险：默认配置保持 PyTorch/保守路径，fast profile 需显式指定。

## Next

- 下一步：进入 P4-B fallback/backend actual 可观测性。
- 阻塞项：无。
