# P3-B TensorRT backbone embedding FP16 hybrid

## Summary

- 做了什么：新增 `PyTorchEmbeddingBackend`、`TensorRTEmbeddingBackend`、`CompareEmbeddingBackend`，候选链路只替换 backbone + patch embedding feature extractor；KNN、anomaly map、postprocess、classifier 仍走 PyTorch/现有 CPU 路径。
- 做了什么：导出 512/768 两个固定空间 ONNX，并构建 TensorRT engine；TensorRT 11 strongly typed 下采用 FP16 hybrid，卷积特征抽取走 FP16，输入/输出和最终 L2 normalize 子图保留 FP32，避免 PatchCore score 漂移。
- 没做什么：未重建 memory bank；未改 KNN；未改 anomaly map rebuild；未改 tile 策略；未关闭 photometric、small_contrast、dark_blob。
- 影响范围：候选 feature extractor runtime、benchmark/demo backend 参数、P3-B ONNX/engine 构建和一致性验证脚本。

## Baseline

- 分支/commit：`speed-optimization-p3a-profile-lowrisk` / `2d20b58`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -Output runs/p3a_profile_lowrisk_fps_final2/benchmark_fps.json`
- candidate no-save：`320.439 ms/张`
- core anomaly map：`268.043 ms/张`
- proposal postprocess：`52.397 ms/张`
- fixed 7 图候选：`4.625s`
- proposal_count：固定 7 图 `445`

## After

- 分支/commit：`speed-optimization-p3b-trt-backbone` / working tree on `959c9a2`
- ONNX 导出命令：`python scripts/p3_export_embedding_onnx.py --verify-onnxruntime --report runs/p3b_trt_backbone_fp16/onnx_export_report.json`
- engine 构建命令：`python scripts/p3_build_trt_embedding_engine.py --report runs/p3b_trt_backbone_fp16/trt_engine_metadata.json`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -Output runs/p3b_trt_backbone_fp16/benchmark_fps.json`
- candidate no-save：`279.999 ms/张`
- core anomaly map：`226.533 ms/张`
- proposal postprocess：`53.465 ms/张`
- fixed 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3b_trt_backbone_fp16_fixed7 -KeepExtraOutputs -FeatureBackend tensorrt`
- fixed 7 图候选：`4.376s`
- proposal_count：固定 7 图 `446`

## Artifacts

- `artifacts/onnx/steelad_embed_512_fp32.onnx`
- `artifacts/onnx/steelad_embed_768_fp32.onnx`
- `artifacts/onnx/steelad_embed_512_fp16.onnx`
- `artifacts/onnx/steelad_embed_768_fp16.onnx`
- `artifacts/trt/steelad_embed_512_fp16.engine`
- `artifacts/trt/steelad_embed_768_fp16.engine`
- `runs/p3b_trt_backbone_fp16/embedding_compare.json`
- `runs/p3b_trt_backbone_fp16/map_compare.json`
- `runs/p3b_trt_backbone_fp16/proposal_diff_vs_baseline.json`
- `runs/p3b_trt_backbone_fp16/trt_engine_metadata.json`
- `runs/p3b_trt_backbone_fp16/fallback_test.json`

## Output Consistency

- compare 命令：`python scripts/p3_compare_embedding_backend.py --out-dir runs/p3b_trt_backbone_fp16`
- embedding：mean abs `1.03e-4`，p99 abs `0.00166`，max abs `0.03224`，mean cosine `0.999925`，p1 cosine `0.999346`
- patch score：distance mean abs delta `0.00120`，p99 delta `0.00670`，Spearman `0.998536`，top1 index match `96.83%`
- anomaly map：mean abs delta `0.000642`，p99 delta `0.004874`，max threshold relative delta `0.000659`
- proposal_count diff：固定 7 图 `445 -> 446`，delta `+1`
- fallback：缺失 engine 时自动回退 PyTorch，`fallback_test.json` 中 `fallback_used=true`
- classifier diff：固定 7 图 demo 已完成分类，proposal crop 数 `446`；P3-B 未替换 classifier backend。
- overlay 抽查：输出在 `runs/p3b_trt_backbone_fp16_fixed7/localization_boxes_raw/` 和 `boxed_overlays/`

## Validation

- `python scripts/p3_export_embedding_onnx.py --verify-onnxruntime --report runs/p3b_trt_backbone_fp16/onnx_export_report.json`：通过，512/768 FP32 ONNX 已导出；ONNXRuntime CUDA EP 缺 CUDA 12 DLL，验证自动落 CPU EP。
- `python scripts/p3_build_trt_embedding_engine.py --report runs/p3b_trt_backbone_fp16/trt_engine_metadata.json`：通过，512/768 engine 均构建成功。
- `python scripts/p3_compare_embedding_backend.py --out-dir runs/p3b_trt_backbone_fp16`：通过必需项，fixed 7 proposal delta `+1`。
- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -FeatureBackend tensorrt -Output runs/p3b_trt_backbone_fp16/benchmark_fps.json`：通过，candidate no-save `279.999 ms/张`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1 -PythonExe C:\Users\kans\.conda\envs\steelad-trt\python.exe -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p3b_trt_backbone_fp16_fixed7 -KeepExtraOutputs -FeatureBackend tensorrt`：通过，`446 proposals`。
- `python -m pytest -q`：通过，`49 passed`。
- `python -m ruff check src scripts tests`：通过。
- `git diff --check`：通过。

## Risks

- 召回风险：固定 7 图 proposal_count delta 满足 `<= 1`；但 bbox/score 诊断项仍有微小后处理敏感性，`min_high_response_region_iou=0.946`，`max_top_score_relative_error=2.18%`，需要 overlay 人工复核后再默认启用。
- 误检风险：固定 7 图多 1 个 proposal，分类链路仍可过滤；线上默认配置仍为 `runtime.feature_backend=pytorch`。
- 工程风险：TensorRT engine 绑定当前 GPU/CUDA/TensorRT 版本；默认提供 PyTorch fallback，但 fallback 会牺牲 P3-B 加速。
- 性能风险：feature extractor 已从 P3-A `backbone+embedding 55.068 ms` 降到 TensorRT `11.579 ms`，但 candidate no-save 只到 `279.999 ms/张`，未进入 P3-B 计划的 `180~260 ms/张` 区间；当前主要剩余为 `map_interpolate 66.5 ms`、photometric `54.6 ms`、dark_blob `42.3 ms`、small_contrast `38.2 ms`。

## Next

- 下一步：进入 P3-D/P3-E 前先处理 anomaly map rebuild 和辅助图 CPU 成本；若坚持 P3-B 内达标，需要把 map interpolate/gaussian 和 photometric/small_contrast/dark_blob 从 CPU 路径继续拆掉。
- 阻塞项：无功能阻塞；性能目标 `180~260 ms/张` 未达成。
