# SteelAD 速度优化咨询 Prompt

下面这段可以直接复制给 GPT / GitHub Copilot / 代码审查助手。

## 建议提问

我有一个钢带表面缺陷候选检测项目，当前速度达不到工业部署要求。请你基于我上传的代码和配置，做一次以“保留当前 PatchCore + 分类链路，并通过量化/工程加速提升推理速度”为目标的技术评审。

重要约束：

- 不要建议切换到 YOLO、RT-DETR 或其他监督式检测器。
- 不要把“重新标注并训练目标检测模型”作为主方案。
- 请在当前架构基础上优化：PatchCore 候选生成 + memory bank KNN + crop 分类。
- 重点考虑量化、TensorRT/ONNX、FP16/INT8、memory bank 压缩、KNN 加速、tile 批处理和输出裁剪。

当前任务：

- 输入图像：灰度钢带图，当前测试尺寸为 `2048x512`，实际生产图片可能更大。
- 当前目标：高召回地生成缺陷候选框，再把候选 crop 送入分类模型。
- 当前算法：PatchCore 风格无监督候选生成。
- 主干网络：`wide_resnet50_2`。
- 推理流程：ROI 检测 -> 多尺度横向 tile -> backbone 特征 -> patch embedding -> memory bank KNN -> anomaly map -> photometric/small_contrast 辅助图融合 -> 连通域/暗斑补充候选 -> crop -> 分类 -> 画框。
- 当前硬件：NVIDIA GeForce RTX 5070，CUDA。

当前速度：

- 7 张 `2048x512` 图批量演示：
  - 图片编号：`1016, 1040, 1042, 1090, 1139, 1188, 1209`
  - 候选数量：`444`
  - 候选推理总时长：`5.461s`，约 `0.78s/张`
  - 分类总时长：`4.642s`，约 `0.66s/张`
  - 候选 + 分类平均约 `1.44s/张`
- 单图 FPS benchmark，模型常驻、预热后，不写文件、不分类、不画图：
  - 核心 anomaly map 推理：约 `400.6 ms/张`，约 `2.50 FPS`
  - 候选检测合计：约 `466.8 ms/张`，约 `2.14 FPS`

这个速度对工业在线部署不可接受。请你重点回答：

1. 当前瓶颈最可能在哪里？请按优先级分析，例如 tile 数、WideResNet50、KNN memory bank、CPU 后处理、文件 IO、分类模型等。
2. 在保留当前 PatchCore 思路的前提下，哪些量化/工程优化最有效？请给出预计收益和实现复杂度。
3. 如何把当前实现改成更快的版本？请优先分析：
   - backbone FP16 / AMP 是否已经充分生效
   - backbone 导出 ONNX / TensorRT FP16 的可行性
   - backbone TensorRT INT8 PTQ / QAT 的可行性、校准数据要求和风险
   - 分类模型 `maxvit_tiny_tf_224` 的 ONNX / TensorRT / INT8 量化方案
   - PatchCore memory bank 是否能 FP16 / INT8 / PQ / product quantization
   - KNN 是否能用 FAISS GPU、cuML、torch.cdist 分块、半精度矩阵乘法近似
   - embedding 维度是否能降维，memory bank 是否能进一步 coreset 压缩
   - 多尺度 tile 是否可以批处理，避免 Python 循环逐 tile 推理
   - 不需要展示时跳过 heatmap/mask/crop/overlay 写盘
   - CPU 后处理是否能并行化或迁移到 OpenCV/CUDA/C++ 扩展
4. 不要建议 YOLO/RT-DETR。若认为当前架构无法达到目标速度，请说明在“仍保留 PatchCore”的前提下，最现实能优化到什么量级，以及主要上限在哪里。
5. 如果实际图片比 `2048x512` 更大，当前算法耗时如何增长？应该如何重构切图和 ROI？
6. 请基于上传代码指出具体应该修改的函数/模块，并给出改造顺序。
7. 请给一个分阶段方案：
   - 1 天内可做的快速优化
   - 1 周内可做的工程优化
   - 需要校准数据/少量重训的量化方案

请不要只给泛泛建议。请结合代码路径、配置和当前性能数据，给出明确的瓶颈判断、修改点、风险和预计收益。

## 建议上传的文件

优先上传这些文件。它们足够让对方理解当前推理链路和瓶颈。

### 配置和项目说明

- `README.md`
- `pyproject.toml`
- `environment.yml`
- `configs/default.yaml`
- `configs/profiles/formal_5070_recall.yaml`
- `configs/classifier.yaml`

### 推理主链路

- `src/steelad/cli.py`
- `src/steelad/config.py`
- `src/steelad/infer/engine.py`
- `src/steelad/infer/classify_adapter.py`
- `src/steelad/data/roi.py`
- `src/steelad/data/tiling.py`
- `src/steelad/data/transforms.py`
- `src/steelad/data/image_io.py`

### 模型和 PatchCore

- `src/steelad/models/backbone.py`
- `src/steelad/models/feature_pool.py`
- `src/steelad/patchcore/knn.py`
- `src/steelad/patchcore/anomaly_map.py`
- `src/steelad/patchcore/memory_bank.py`

### 后处理和输出

- `src/steelad/postprocess/proposals.py`
- `src/steelad/postprocess/crops.py`
- `src/steelad/postprocess/threshold.py`
- `src/steelad/eval/report.py`

### 当前演示和测速脚本

- `scripts/demo_single_image.py`
- `scripts/demo_batch_images.py`
- `scripts/demo_show.ps1`
- `scripts/demo_batch.ps1`
- `scripts/benchmark_single_image_fps.py`
- `scripts/benchmark_fps.ps1`

### 性能结果

- `runs/show_batch_requested_test/batch_summary.json`
- `runs/demo_1002_fps/benchmark_fps.json`

如果这些 run 文件不存在，就把最新一次批量 demo 的 `batch_summary.json` 和最新一次 FPS benchmark 的 `benchmark_fps.json` 上传。

## 不建议上传的内容

这些文件通常太大，或者涉及数据/权重，先不要上传：

- `artifacts/checkpoints/*.pt`
- `artifacts/memory_bank/*.pt`
- `ImageClassifier/*.pt`
- `ImageClassifier/*.pyd`
- `data/raw_unlabeled/*.jpg`
- `runs/**/crops/*.jpg`
- `runs/**/heatmaps/*.png`
- `runs/**/boxed_overlays/*.png`
- `runs/**/localization_boxes_raw/*.png`
- `__pycache__/`
- `.pytest_cache/`
- `.ruff_cache/`

如果对方必须看样例图，最多上传 1-2 张脱敏原图和对应 overlay，不要一次性上传全量数据。

## 我希望对方特别关注的代码点

- `src/steelad/infer/engine.py`
  - `PatchCoreInferEngine.infer_image_map`
  - `infer_one_image`
- `src/steelad/data/tiling.py`
  - `generate_horizontal_tiles`
  - 当前 2048 宽图使用 `512x512` 和 `768x512` 双尺度 tile。
- `src/steelad/patchcore/knn.py`
  - KNN 是否是主要瓶颈，是否能用 FAISS GPU、FP16、INT8/PQ、批处理或矩阵乘法近似优化。
- `src/steelad/postprocess/proposals.py`
  - photometric、small_contrast、dark_blob 和 connected components 的 CPU 耗时。
- `src/steelad/infer/classify_adapter.py`
  - 分类模型对 444 个 crop 的批处理耗时，是否可以 ONNX/TensorRT/INT8 量化，是否可以增大 batch 或减少 Python/IO 开销。

## 期望输出格式

请按这个格式回答：

1. **瓶颈排序**：按影响从大到小列出。
2. **最快可做优化**：不重新训练，1 天内能改的。
3. **中期工程优化**：1 周内能改的。
4. **量化路线**：FP16、INT8 PTQ、INT8 QAT、memory bank 量化分别怎么做。
5. **具体代码修改建议**：列出文件、函数、改法。
6. **预计速度收益**：用保守估计说明可能从 `1.44s/张` 优化到什么量级。
7. **风险**：召回率、误检率、维护成本、标注成本。
