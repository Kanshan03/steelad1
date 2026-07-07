# P3-E postprocess eval

## Summary

- 做了什么：新增显式 `aux_map_backend=torch`，用 torch/GPU 实现 photometric Gaussian residual 与 small_contrast 椭圆形态学；新增 `dark_blob.backend=torch` 与保守 trigger；将 NMS 改为等价向量化实现；新增 `scripts/p3e_compare_postprocess.py` 输出 proposal/bbox/score/classifier/overlay 对比。
- 没做什么：未改 KNN；未改 anomaly map rebuild；未改 tile 策略默认值；未改 TensorRT feature backend 默认值；未关闭 photometric、small_contrast、dark_blob 语义。
- 影响范围：后处理辅助图、dark_blob residual、NMS、benchmark/demo CLI 和 P3-E 对比脚本。默认仍是 `runtime.feature_backend=pytorch`、`tiling.strategy=full_dual_scale`、KNN `normalized_gemm`、map rebuild `cpu_scipy`，且新增后处理默认仍为 `aux_map_backend=cv2`、`dark_blob.backend=cv2`、trigger disabled。

## Baseline

- 分支/commit：`speed-optimization-p3e-postprocess-gpu` / `ede955e`，baseline variant 使用 P3-D 组合 + cv2 后处理。
- benchmark 命令：`C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/p3e_compare_postprocess.py --out-dir runs/p3e_postprocess_eval --warmup 1 --keep-extra-outputs`
- candidate no-save：固定 7 图 stage mean `213.162 ms/张`
- postprocess combined：固定 7 图 `157.983 ms/张`，含 `aux_photometric/aux_small_contrast/threshold/cc/nms/dark_blob`
- fixed 7 图候选：`446 proposals`
- proposal_count：固定 7 图 `446`

## After

- 分支/commit：`speed-optimization-p3e-postprocess-gpu` / working tree on `ede955e`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -NoTrtFallback -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused -AuxMapBackend torch -DarkBlobBackend torch -EnableDarkBlobTrigger -Output runs/p3e_postprocess_eval/benchmark_fps.json`
- candidate no-save：`120.459 ms/张`
- core anomaly map：`95.159 ms/张`
- proposal postprocess：`25.299 ms/张`，达到 `30~40ms` 目标口径。
- key stages：`aux_photometric 11.887 ms`，`aux_small_contrast 26.072 ms`，`dark_blob 14.054 ms`，`threshold 5.613 ms`，`cc 6.253 ms`，`nms 1.334 ms`
- fixed 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3e_postprocess_eval_fixed7 -KeepExtraOutputs -FeatureBackend tensorrt -NoTrtFallback -KnnBackend fp16_gemm_stream_top1 -KnnQueryBlock 8192 -KnnMemoryBlock 2048 -MapRebuildBackend gpu_fused -AuxMapBackend torch -DarkBlobBackend torch -EnableDarkBlobTrigger`
- fixed 7 图候选：`3.184s`，`446 proposals`
- 固定 7 图 combined postprocess：`157.983 -> 79.286 ms/张`，下降 `78.697 ms`；若把 aux 也算入 postprocess，因保留 exact small_contrast 与高密度 CC，仍未到 `30~40ms`。

## Artifacts

- `runs/p3e_postprocess_eval/benchmark_fps.json`
- `runs/p3e_postprocess_eval/stage_profile.json`
- `runs/p3e_postprocess_eval/p3e_postprocess_report.json`
- `runs/p3e_postprocess_eval/proposal_diff_vs_baseline.json`
- `runs/p3e_postprocess_eval/bbox_diff_vs_baseline.json`
- `runs/p3e_postprocess_eval/score_diff_vs_baseline.json`
- `runs/p3e_postprocess_eval/classifier_diff_vs_baseline.json`
- `runs/p3e_postprocess_eval/missed_candidate_report.jsonl`
- `runs/p3e_postprocess_eval/overlay_review/`
- `runs/p3e_postprocess_eval_fixed7/batch_summary.json`

## Output Consistency

- compare 命令：`C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/p3e_compare_postprocess.py --out-dir runs/p3e_postprocess_eval --warmup 1 --keep-extra-outputs`
- proposal_count diff：固定 7 图 `446 -> 446`，delta `0`
- per-image proposal delta：全部 `0`
- bbox diff：min IoU `1.0`，mean IoU `1.0`，max center distance `0 px`
- score diff：mean abs `1.18e-06`，max abs `8.15e-06`
- classifier diff：background match `100%`，top-1 match `100%`，top-3 exact `100%`
- missed：`0`，非背景 missed `0`
- overlay 抽查：`overlay_review` 生成 baseline/candidate 对照；`1040`、`1090`、`1209` localization/boxed overlay 未见 key candidate 漏框。

## Validation

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 ... -AuxMapBackend torch -DarkBlobBackend torch -EnableDarkBlobTrigger -Output runs/p3e_postprocess_eval/benchmark_fps.json`：通过，candidate no-save `120.459 ms/张`，proposal postprocess `25.299 ms/张`。
- `C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/p3e_compare_postprocess.py --out-dir runs/p3e_postprocess_eval --warmup 1 --keep-extra-outputs`：通过，threshold status `ok=true`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 ... -AuxMapBackend torch -DarkBlobBackend torch -EnableDarkBlobTrigger`：通过，固定 7 图 `446 proposals`。
- `TMP=D:\Desktop\steelad\.tmp_pytest TEMP=D:\Desktop\steelad\.tmp_pytest C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q`：通过，`63 passed`。
- `C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src scripts tests`：通过。
- `git diff --check`：通过，仅 CRLF working-copy warning。

## Risks

- 召回风险：固定 7 图 proposal/bbox/classifier 完全一致，非背景 missed 为 `0`；更多生产宽图仍需复跑 `p3e_compare_postprocess.py`。
- 误检风险：proposal_count delta 为 `0`，score 漂移仅浮点级；风险低。
- 工程风险：torch/GPU 后处理通过 CLI/profile 显式启用，cv2/CPU fallback 保留；默认配置不启用 torch 后处理。
- 性能风险：single-image proposal postprocess 已到 `25.299 ms`；固定 7 图若把 aux 与 CC/NMS 都计入 postprocess，仍为 `79.286 ms/张`，主要受 exact small_contrast、dense connected components 影响。继续压到 `30~40ms` 需要更激进的区域化 CC 或改变 small_contrast 近似/候选密度，召回风险更高。

## Next

- 下一步：在更多生产宽图上复跑 P3-E compare；如继续压 combined postprocess，优先研究基于 safe risk intervals 的 CC/dark_blob 局部化，并保持 baseline overlay 对比。
- 阻塞项：无功能阻塞；combined `30~40ms` 目标在不改变 small_contrast/dark_blob 语义和高密度候选上暂未证明可达。
