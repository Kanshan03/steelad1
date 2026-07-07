# P2 final regression

## Summary

- 做了什么：完成 P2 前置脚本、环境探测、ONNX 导出降级报告、classifier INT8 PTQ 清单、memory bank 压缩 sweep 和固定回归验证。
- 没做什么：未启用 ONNX/TensorRT runtime；未生成 FP16/INT8 engine；未切换 YOLO/RT-DETR；未替换 PyTorch 主链路。
- 影响范围：新增 P2 实验工具与文档，默认 P1 PyTorch 路径保持可回滚。

## Code Changes

- 主要文件：`scripts/p2_probe_tensorrt_env.py`、`scripts/p2_export_onnx.py`、`scripts/p2_prepare_classifier_ptq.py`、`scripts/p2_compare_classifier_runtimes.py`、`scripts/p2_memory_bank_sweep.py`、`scripts/p2_common.py`。
- 新增配置/CLI：`benchmark_fps.ps1`、`demo_batch.ps1`、`demo_leader_batch.ps1` 新增可选 `-MemoryBank`。
- 兼容/回退路径：所有新增脚本均为 P2 实验入口；默认 benchmark/demo 不传 `-MemoryBank` 时仍使用原始 `5913` bank 和 PyTorch 路径。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p1` / `007371b6c9fa9bd82656eec9ada2420dc501a95a`
- benchmark 命令：P1 final `powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30`
- 关键耗时：P1 final candidate no-save `362.455 ms/张`，core anomaly map `298.635 ms/张`。
- 7 图候选数：`445`。
- 分类耗时：`4.317s`。

### After

- 分支/commit：`speed-optimization-p2` / working tree
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\p2_baseline_5913\benchmark_fps.json`
- 关键耗时：core anomaly map `284.642 ms/张`；candidate no-save `347.598 ms/张`；单图候选 `32`。
- 7 图 demo 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult -KeepExtraOutputs`
- 7 图候选数：`445`，每图 `1016=66, 1040=62, 1042=69, 1090=34, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`4.019s`；`classifier_predict_ms 2859.601`。

## Recall / Output Check

- proposal_count 变化：P1 vs P2 baseline `445 -> 445`，delta `0`；单图 benchmark `32`。
- top score 分布：P1 vs P2 baseline 完全一致，`min 0.818306`、`p50 0.982535`、`p90 1.458236`、`p99 2.173785`、`max 3.342539`。
- 关键 overlay 抽查：`runs/show_batch_1016_7imgs_20260706_165103/boxed_overlays` 和 `localization_boxes_raw` 已生成；memory sweep overlay 差异见 `runs/p2_memory_bank_sweep/sweep_summary.json`。
- 分类 top-1/top-3 一致性：P1 vs P2 PyTorch 路径 top-1 `100%`、top-3 exact `100%`、background/non-background `100%`；PyTorch vs ONNX/TensorRT 因缺 ONNXRuntime/TensorRT engine 被标记 skipped。

## Risks

- 召回风险：当前 P2 baseline 未改变主链路，风险低；memory bank 压缩档位候选数下降明显，不能默认启用。
- 误检风险：memory bank 压缩导致 score 分布抬高，需要重新标定阈值。
- 工程风险：当前机器缺 ONNX/TensorRT 运行条件，无法量化 FP16/TensorRT 和 INT8 PTQ 实际收益。
- Backbone INT8 风险：只允许作为实验项；必须重建 memory bank 并重新标定 threshold、min_score、min_peak_score 和 dark_blob 合并策略，不能直接替换线上路径。

## Next

- 下一步：在隔离环境补齐 ONNXRuntime/TensorRT 后重跑 ONNX 导出、engine build、classifier top-1/top-3 一致性和 TensorRT speed benchmark。
- 阻塞项：当前本机缺 ONNX/TensorRT 依赖；INT8 PTQ 最终校准数据不足 `2000` crops。
