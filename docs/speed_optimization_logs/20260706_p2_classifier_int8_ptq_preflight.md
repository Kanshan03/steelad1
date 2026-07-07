# P2 classifier INT8 PTQ preflight

## Summary

- 做了什么：新增 classifier INT8 PTQ 校准 crop 清单生成脚本，并生成固定 7 图 smoke 清单。
- 没做什么：未执行 INT8 校准；未生成 INT8 engine；未替换 PyTorch classifier 路径。
- 影响范围：新增 `artifacts/calibration/classifier_int8_ptq/` 下的校准 manifest、crop list、summary 和 README。

## Code Changes

- 主要文件：`scripts/p2_prepare_classifier_ptq.py`、`scripts/p2_compare_classifier_runtimes.py`、`scripts/p2_common.py`。
- 新增配置/CLI：`p2_prepare_classifier_ptq.py --manifest --output-dir --limit`；`p2_compare_classifier_runtimes.py --manifest --onnx --trt-engine --limit`。
- 兼容/回退路径：缺 ONNXRuntime/TensorRT 时一致性脚本仅记录 skipped 原因；PyTorch classifier 保持默认路径。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p1` / P1 final run
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult`
- 关键耗时：固定 7 图候选 `445`；分类 `4.317s`。
- 7 图候选数：`445`。
- 分类耗时：`4.317s`。

### After

- 分支/commit：`speed-optimization-p2` / working tree
- 固定 7 图命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult -KeepExtraOutputs`
- PTQ 清单命令：`python scripts/p2_prepare_classifier_ptq.py --manifest runs/show_batch_1016_7imgs_20260706_165103/classified_proposals.jsonl --output-dir artifacts/calibration/classifier_int8_ptq`
- 分类一致性命令：`python scripts/p2_compare_classifier_runtimes.py --manifest runs/show_batch_1016_7imgs_20260706_165103/classified_proposals.jsonl --limit 256 --batch-size 64 --output runs/p2_classifier_runtime_compare/compare.json`
- 关键结果：校准 smoke 清单 `445` crops；背景 `60`，非背景 `385`；状态 `smoke_only_insufficient_for_final_ptq`。
- PyTorch classifier：`256` crops 跑通，耗时 `0.890s`。
- ONNX/TensorRT classifier：ONNXRuntime 缺失、无 TensorRT engine，top-1/top-3 一致性标记 skipped。

## Recall / Output Check

- proposal_count 变化：相对 P1 final，固定 7 图 `445 -> 445`。
- top score 分布：P1 vs P2 完全一致，`min 0.818306`、`p50 0.982535`、`p90 1.458236`、`p99 2.173785`、`max 3.342539`。
- 关键 overlay 抽查：`runs/show_batch_1016_7imgs_20260706_165103/boxed_overlays` 和 `localization_boxes_raw` 已生成。
- 分类 top-1/top-3 一致性：P1 vs P2 PyTorch 路径 top-1 `100%`、top-3 exact `100%`；PyTorch vs ONNX/TensorRT 因环境缺失未运行，见 `runs/p2_classifier_runtime_compare/compare.json`。

## Risks

- 召回风险：分类 PTQ 前置不改变候选生成，当前召回风险低。
- 误检风险：当前 smoke 清单不足以代表最终 INT8 PTQ 分布，不能用于生产 INT8 校准。
- 工程风险：最终 PTQ 需要 `2000~10000` 历史 proposal crops，覆盖 background/non-background、缺陷类别、亮度、尺寸、padding、ROI 位置。

## Next

- 下一步：补齐历史 proposal crop 池后重跑清单；在隔离环境安装 ONNXRuntime/TensorRT 后生成 FP16/INT8 engine 并跑 top-1/top-3 一致性。
- 阻塞项：当前只有 `445` crops，且本机缺 ONNXRuntime/TensorRT。
