# P3-D KNN/anomaly map fusion

## Summary

- 做了什么：新增 `fp16_gemm_stream_top1` KNN backend，按 query/memory block 流式维护 top-1，避免完整 similarity matrix 常驻；新增 `gpu_fused` anomaly map rebuild，在 GPU 上完成 batch interpolate、SciPy-reflect 等价 Gaussian blur、tile/scale merge 和 robust normalize 后再一次性回 CPU。
- 做了什么：benchmark/demo 增加 KNN 与 map rebuild CLI 覆盖；新增 `scripts/p3d_compare_knn_map_fusion.py`，固定 7 图比较 baseline 与 P3-D candidate，输出 proposal/classifier/bbox/score diff、fallback test 与 overlay review。
- 没做什么：未做 P3-E 后处理 GPU/C++ 化；未改变 photometric、small_contrast、dark_blob 语义；未改变 tile 策略默认值，仍为 `full_dual_scale`。
- 影响范围：KNN backend、anomaly map rebuild/merge、benchmark/demo 参数和 P3-D 验证脚本；默认配置仍保留 `normalized_gemm` + `cpu_scipy` 稳定路径。

## Baseline

- 分支/commit：`speed-optimization-p3c-tile-ab` / `5a4e993`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -NoTrtFallback -KnnBackend normalized_gemm -MapRebuildBackend cpu_scipy -Output runs/p3d_knn_map_fusion/baseline_benchmark/benchmark_fps.json`
- candidate no-save：`283.908 ms/张`
- core anomaly map：`227.570 ms/张`
- proposal postprocess：`56.337 ms/张`
- key stages：KNN `22.105 ms`，map_interpolate `69.991 ms`，map_merge `14.109 ms`
- fixed 7 图候选：baseline compare 中 `446 proposals`
- proposal_count：单图 benchmark `31`，固定 7 图 `446`

## After

- 分支/commit：`speed-optimization-p3c-tile-ab` / working tree on `5a4e993`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -NoTrtFallback -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused -Output runs/p3d_knn_map_fusion/benchmark_fps.json`
- candidate no-save：`209.324 ms/张`
- core anomaly map：`152.522 ms/张`
- proposal postprocess：`56.802 ms/张`
- key stages：KNN `22.284 ms`，map_interpolate `2.172 ms`，map_merge `12.810 ms`
- KNN+map：`106.205 -> 37.266 ms`，下降 `68.939 ms`
- fixed 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3d_knn_map_fusion_fixed7 -KeepExtraOutputs -FeatureBackend tensorrt -NoTrtFallback -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused`
- fixed 7 图候选：`4.097s`，`446 proposals`

## Artifacts

- `runs/p3d_knn_map_fusion/benchmark_fps.json`
- `runs/p3d_knn_map_fusion/stage_profile.json`
- `runs/p3d_knn_map_fusion/proposal_diff_vs_baseline.json`
- `runs/p3d_knn_map_fusion/classifier_diff_vs_baseline.json`
- `runs/p3d_knn_map_fusion/bbox_diff_vs_baseline.json`
- `runs/p3d_knn_map_fusion/score_diff_vs_baseline.json`
- `runs/p3d_knn_map_fusion/fallback_test.json`
- `runs/p3d_knn_map_fusion/overlay_review/`
- `runs/p3d_knn_map_fusion_fixed7/batch_summary.json`

## Output Consistency

- compare 命令：`C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/p3d_compare_knn_map_fusion.py --out-dir runs/p3d_knn_map_fusion --warmup 1 --candidate-query-block 8192 --candidate-memory-block 2048`
- proposal_count diff：固定 7 图 `446 -> 446`，delta `0`
- per-image proposal delta：全部 `0`
- bbox diff：min IoU `1.0`，mean IoU `1.0`，max center distance `0 px`
- score diff：mean abs `6.27e-08`，p99 abs `2.75e-07`，max abs `9.07e-06`
- classifier diff：background match `100%`，top-1 match `100%`，top-3 exact `100%`
- fallback：非法 KNN backend 自动回退 `normalized_gemm`，`knn_fallback_count=2`
- overlay 抽查：`overlay_review` 生成 baseline/candidate 共 `42` 张 PNG；自动 diff 非背景 missed `0`，并查看 `1040`、`1209` candidate localization overlay，未见 key candidate 漏框。

## Validation

- `C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/p3d_compare_knn_map_fusion.py --out-dir runs/p3d_knn_map_fusion --warmup 1 --candidate-query-block 8192 --candidate-memory-block 2048`：通过，threshold status `ok=true`。
- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 ... -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused -Output runs/p3d_knn_map_fusion/benchmark_fps.json`：通过，candidate no-save `209.324 ms/张`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 ... -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused`：通过，固定 7 图 `446 proposals`。
- `TMP=D:\Desktop\steelad\.tmp_pytest TEMP=D:\Desktop\steelad\.tmp_pytest C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q`：通过，`57 passed`。
- `C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src scripts tests`：通过。
- `git diff --check`：通过，仅 CRLF working-copy warning。

## Risks

- 召回风险：固定 7 图 proposal/bbox/classifier 完全一致，当前未见 key overlay 漏检；更宽 ROI 或不同缺陷分布仍需沿用本脚本扩样验证。
- 误检风险：proposal_count delta 为 `0`，score 漂移仅浮点级；风险低。
- 工程风险：`gpu_fused` map rebuild 依赖 CUDA/PyTorch tensor path；配置保留 `cpu_scipy` fallback。KNN backend 保留 `normalized_gemm` fallback。
- 性能风险：本阶段主要收益来自 map rebuild；stream KNN 在当前 `5913` memory bank 下速度基本持平，但降低了单次 similarity 中间张量规模。

## Next

- 下一步：若继续 P3，只在确认后处理成为主瓶颈后进入 P3-E；当前不把 photometric/small_contrast/dark_blob 改成 GPU/C++ 默认路径。
- 阻塞项：无功能阻塞；若要上线启用 P3-D，需要在更多生产宽图上复跑 `p3d_compare_knn_map_fusion.py` 和 overlay review。
