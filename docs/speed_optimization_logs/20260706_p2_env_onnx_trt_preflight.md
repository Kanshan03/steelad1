# P2 env ONNX TensorRT preflight

## Summary

- 做了什么：新增 P2 环境探测、backbone+embedding ONNX 导出、classifier ONNX 导出脚本和 TensorRT build 模板。
- 没做什么：未安装 `onnx` / `onnxruntime` / `tensorrt`；未生成 TensorRT engine；未切换 YOLO/RT-DETR；未改变 PatchCore + memory bank KNN + crop 分类主线。
- 影响范围：仅新增 P2 前置脚本和实验产物目录，默认 PyTorch 推理路径不变。

## Code Changes

- 主要文件：`scripts/p2_probe_tensorrt_env.py`、`scripts/p2_export_onnx.py`。
- 新增配置/CLI：`p2_export_onnx.py --what backbone|classifier|all`、`--verify-onnxruntime`、`--report`；`p2_probe_tensorrt_env.py --output`。
- 兼容/回退路径：缺 ONNX/TensorRT 依赖时脚本写明 skipped/error 并退出成功，不破坏当前环境。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p2` / `007371b6c9fa9bd82656eec9ada2420dc501a95a`
- benchmark 命令：沿用 P1 baseline，无 ONNX/TensorRT 产物。
- 关键耗时：P1 final `candidate no-save 362.455 ms/张`，固定 7 图 `445` 候选。
- 7 图候选数：`445`。
- 分类耗时：P1 final `4.317s`。

### After

- 分支/commit：`speed-optimization-p2` / working tree
- 环境探测命令：`python scripts/p2_probe_tensorrt_env.py --output runs/p2_env_probe/tensorrt_onnx_env.json`
- ONNX 导出命令：`python scripts/p2_export_onnx.py --what all --report runs/p2_onnx_export/export_report.json`
- 关键结果：PyTorch `2.9.0+cu130` 可用，GPU `NVIDIA GeForce RTX 5070`；`onnx`、`onnxruntime`、`tensorrt`、`pycuda`、`trtexec` 均不可用。
- ONNX 导出：backbone embedding 与 classifier 均因 `ModuleNotFoundError: No module named 'onnx'` 被标记 skipped。
- TensorRT：已写出 `artifacts/trt/build_p2_trt_engines.ps1` 模板，但当前无法 build engine。

## Recall / Output Check

- proposal_count 变化：未启用 ONNX/TensorRT runtime，候选链路无变化。
- top score 分布：未启用 ONNX/TensorRT runtime，分布无变化。
- 关键 overlay 抽查：不适用，未生成 ONNX/TensorRT 输出。
- 分类 top-1/top-3 一致性：当前环境无法运行 ONNXRuntime/TensorRT 对比，已在 `runs/p2_classifier_runtime_compare/compare.json` 记录 skipped 原因。

## Risks

- 召回风险：当前无 runtime 替换，召回风险为零；未来 TensorRT backbone FP16 需做 embedding cosine similarity 和固定 7 图回归。
- 误检风险：当前无 runtime 替换，误检风险为零。
- 工程风险：本机缺 ONNX/TensorRT 依赖，P2 只能完成可回滚脚本、探测和降级说明，不能声称 TensorRT 收益。
- Backbone INT8 风险：只能作为实验项；必须重建 memory bank 并重新标定 threshold / min_score / min_peak_score，不能直接替换线上路径。

## Next

- 下一步：在具备 ONNXRuntime/TensorRT 的隔离环境中运行同一脚本，生成 ONNX、FP16 engine 和 PyTorch vs ONNX/TensorRT 一致性报告。
- 阻塞项：当前 conda 环境缺 `onnx`、`onnxruntime`、`tensorrt`、`pycuda` 和 `trtexec`。
