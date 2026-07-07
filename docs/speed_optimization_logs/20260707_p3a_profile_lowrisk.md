# P3-A profile lowrisk

## Summary

- 做了什么：新增候选阶段 `stage_profile.json`，把候选 no-save 拆到 `h2d/backbone/embedding/KNN/map_interpolate/map_merge/threshold/cc/nms/dark_blob` 等细项；复用 512/768 tile CPU/GPU tensor buffer；用批量 gaussian filter、ROI 后处理和等价 `np.partition` 线性分位数减少重复分配与全图 CPU 工作。
- 没做什么：未做 TensorRT；未改 tile 策略；未改候选语义；未压缩 memory bank；未关闭 photometric、small_contrast 或 dark_blob。
- 影响范围：候选推理、stage profiling、benchmark 脚本、后处理计时拆分和分位数实现。

## Baseline

- 分支/commit：`speed-optimization-p2` / `2d20b58`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\p2_baseline_5913\benchmark_fps.json`
- candidate no-save：`347.598 ms/张`
- core anomaly map：`284.642 ms/张`
- fixed 7 图候选：`4.990s`，`445 proposals`
- proposal_count：单图 benchmark `32`；固定 7 图 `445`

## After

- 分支/commit：`speed-optimization-p3a-profile-lowrisk` / working tree on `2d20b58`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -Output runs/p3a_profile_lowrisk_fps_final2/benchmark_fps.json`
- candidate no-save：`320.439 ms/张`
- core anomaly map：`268.043 ms/张`
- proposal postprocess：`52.397 ms/张`
- fixed 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3a_profile_lowrisk_fixed7_final -KeepExtraOutputs`
- fixed 7 图候选：`4.625s`，`445 proposals`
- proposal_count：单图 benchmark `32`；固定 7 图 `445`

## Stage Profile

- 输出：`runs/p3a_profile_lowrisk/stage_profile.json`
- `backbone_ms`: `50.975`
- `embedding_ms`: `4.093`
- `knn_ms`: `23.573`
- `map_interpolate_ms`: `66.980`
- `map_merge_ms`: `14.372`
- `aux_photometric_ms`: `54.097`
- `aux_small_contrast_ms`: `38.466`
- `threshold_ms`: `4.309`
- `cc_ms`: `6.640`
- `dark_blob_ms`: `41.517`

## Output Consistency

- proposal_count diff：固定 7 图 `445 -> 445`，delta `0`
- score diff：`max_abs_diff 2.16e-05`，`mean_abs_diff 1.37e-06`
- bbox diff：`max_abs_delta 0 px`
- classifier diff：37 类 baseline top-1/top-3/background 均 `100%`
- overlay 抽查：`runs/p3a_profile_lowrisk/overlay_diff_vs_baseline.json` 中 7 张 localization overlay `changed_pixel_ratio=0`
- 主要输出：`runs/p3a_profile_lowrisk/benchmark_fps.json`、`stage_profile.json`、`proposal_diff_vs_baseline.json`、`classifier_diff_vs_baseline.json`、`overlay_review/`

## Validation

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -Output runs/p3a_profile_lowrisk_fps_final2/benchmark_fps.json`：通过，candidate no-save `320.439 ms/张`
- `powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3a_profile_lowrisk_fixed7_final -KeepExtraOutputs`：通过，`445 proposals`
- `python -m pytest -q`：第一次因系统临时目录 `C:\Users\kans\AppData\Local\Temp\pytest-of-kans` 权限失败；设置 `TMP/TEMP=runs/pytest_tmp_p3a` 后通过，`46 passed`
- `python -m ruff check src scripts tests`：通过
- `git diff --check`：通过，仅提示 CRLF 工作区换行 warning

## Risks

- 召回风险：候选框和 overlay 与 P2 baseline 一致，风险低。
- 误检风险：分位数实现为等价线性分位数，固定 7 图仅有 `2.16e-05` 级 score 浮点差异。
- 工程风险：stage profile 使用 CUDA synchronize，不能与 FPS 主计时相加解释；FPS 口径仍以非 profiling repeats 为准。

## Next

- 下一步：进入 P3-B 前先用 `stage_profile.json` 确认 backbone、map interpolate 和 photometric/dark_blob 的优先级。
- 阻塞项：P3-B 仍需要可用 ONNXRuntime/TensorRT 环境；P3-A 未处理 TensorRT。
