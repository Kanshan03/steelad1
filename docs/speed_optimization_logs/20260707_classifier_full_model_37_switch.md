# Classifier full-model 37-class switch

## Summary

- 做了什么：将分类配置从 `maxvit_tiny_tf_224_best.pt` 32 类 checkpoint 切到 `maxvit_tiny_tf_224.pt` 37 类完整模型。
- 没做什么：未改变 PatchCore 候选生成；未改变 memory bank；未启用 TensorRT 分类线上路径。
- 影响范围：`configs/classifier.yaml`、`configs/default.yaml`、P2 ONNX/一致性脚本、分类类别文件。

## Files

- 新增类别文件：`ImageClassifier/maxvit_tiny_tf_224_all_classes.json`
- 配置切换：
  - `model_path: D:/desktop/steelad/ImageClassifier/maxvit_tiny_tf_224.pt`
  - `class_names_path: D:/desktop/steelad/ImageClassifier/maxvit_tiny_tf_224_all_classes.json`
  - `use_full_model: true`
- P2 脚本兼容：
  - `scripts/p2_export_onnx.py`
  - `scripts/p2_compare_classifier_runtimes.py`

## Validation

### pyd load smoke

- 入口：`ImageClassifier/image_classifier.cp310-win_amd64.pyd`
- 加载方式：`create_classifier_from_checkpoint(..., use_full_model=True)`
- 结果：加载成功。
- 类别数：`37`

### Existing 7-image proposal classification

- 输入候选：`runs/show_batch_1016_7imgs_20260706_162259/proposals.jsonl`
- 输出：`runs/classifier_full_model_37_test/classified_proposals.jsonl`
- 分类行数：`445 / 445`
- 背景类数量：`92`
- Top classes：
  - `线性夹杂1`: `102`
  - `起皮1`: `102`
  - `裂边`: `85`
  - `背景（线缝）`: `59`
  - `背景`: `33`

### P1 32-class vs 37-class comparison

- 候选数：`445 -> 445`
- bbox / score：完全一致，说明候选生成未变化。
- classifier top-1 match：`21 / 445 = 4.72%`
- classifier top-3 exact match：`0 / 445 = 0%`
- background/non-background match：`311 / 445 = 69.89%`

该差异来自分类模型和类别空间变化，不是候选生成变化。

### ONNX export

- 环境：`steelad-trt`
- 命令：`scripts/p2_export_onnx.py --what classifier --verify-onnxruntime --opset 18`
- 输出：`runs/classifier_full_model_37_test/onnx/classifier_maxvit_tiny_224.onnx`
- 输出 shape：`[2, 37]`
- ORT CUDA 校验：通过。
- max abs diff：约 `0.000392`
- mean abs diff：约 `0.000150`

### PyTorch vs ONNX top-k consistency

- 输入：固定 7 图候选中的前 `64` 个 crop。
- PyTorch vs ONNX top-1：`100%`
- PyTorch vs ONNX top-3 exact：`100%`

## Risks

- 37 类完整模型与原 32 类 best checkpoint 分类结果差异很大，不能按“无行为变化”处理。
- 背景/非背景判断会变化，需要重新验收关键 overlay 和 review sheet。
- 之前基于 `maxvit_tiny_tf_224_best.pt` 导出的 ONNX / TensorRT engine 不能复用，必须基于新 37 类模型重新导出和重测。
- `class_names_path` 必须使用 37 类列表；不传时 `.pyd` 可加载，但只会输出 `class_0` 到 `class_36`，不适合正式展示和统计。

## Next

- 用新 37 类模型重跑固定 7 图 demo，人工抽查关键 overlay。
- 重新生成 37 类 TensorRT FP16 engine。
- 如要继续 P2 TensorRT 分类接入，所有一致性基线改为 37 类模型。
