# SteelAD 现有 PatchCore 架构量化与加速实施计划

## 1. 背景与当前性能

SteelAD 当前定位是高召回钢带缺陷候选生成系统，主链路为：

```text
ROI 检测
-> 多尺度横向 tile
-> wide_resnet50_2 特征提取
-> patch embedding
-> PatchCore memory bank KNN
-> anomaly map
-> photometric / small_contrast / dark_blob 辅助候选
-> crop
-> 外部分类器
-> 画框展示
```

当前约束是保留现有 `PatchCore 候选生成 + memory bank KNN + crop 分类` 架构，不切换 YOLO、RT-DETR 或其他监督式检测器，不把重新标注训练目标检测模型作为主路线。

当前性能基线：

| 口径 | 数据 |
| --- | ---: |
| 批量 demo 图片 | `1016, 1040, 1042, 1090, 1139, 1188, 1209` |
| 批量 demo 图片尺寸 | `2048x512` |
| 批量 demo 候选数 | `444 candidates / 7 images` |
| 批量 demo 候选推理总时长 | `5.461s`，约 `0.78s/张` |
| 批量 demo 分类总时长 | `4.642s`，约 `0.66s/张` |
| 批量 demo 候选 + 分类 | 约 `1.44s/张` |
| FPS benchmark 核心 anomaly map | 约 `400.6ms/张`，约 `2.50 FPS` |
| FPS benchmark no-save candidate | 约 `466.8ms/张`，约 `2.14 FPS` |

当前速度对工业在线部署不可接受。优化目标是先区分“真实算法耗时”和“展示/写盘耗时”，再在保留当前架构前提下推进 FP16、GEMM KNN、tile batch、in-memory 分类和 TensorRT/ONNX 量化。

## 2. 约束和非目标

必须遵守：

- 保留现有 PatchCore 候选生成和 crop 分类链路。
- 不引入 YOLO、RT-DETR 或其他新监督式检测器作为主方案。
- 不以重新标注训练目标检测模型作为主要优化路线。
- 优先保证缺陷召回，不用单纯降低候选数换取速度。
- 每个优化都必须能用固定 7 图 demo 和 FPS benchmark 回归。

非目标：

- P0/P1 不做大规模重训。
- P0/P1 不强依赖 TensorRT/ONNX 环境。
- P0 不改变分类结果 schema。
- P0 不删除 review/demo 展示能力，只新增 online/no-save 快路径。

## 3. 分支、Goal 和优化日志策略

### 分支策略

当前已建立两个安全点：

```text
main
└─ speed-optimization-prep   # 文档、demo、benchmark 工具基线
   └─ speed-optimization-p0  # 当前 P0 优化工作分支
```

后续阶段按顺序推进：

```text
speed-optimization-p0  # 只做 P0
└─ speed-optimization-p1  # P0 验收通过后创建，只做 P1
   └─ speed-optimization-p2  # P1 验收通过后创建，只做 P2
```

禁止在同一分支混做多个阶段。每个阶段通过验收并提交后，再从该阶段分支创建下一阶段分支。

### 可直接使用的 Goal

P0 goal：

```text
/goal 按照 docs/speed_optimization_implementation_plan.md 实施 P0 阶段优化，只做 P0，不做 P1/P2。要求完成 online/no-save、重复读图消除、KNN k=1、stage profiling、分类 batch size sweep，并跑 benchmark_fps.ps1 和 demo_leader_batch.ps1 做 before/after 对比。
```

P1 goal：

```text
/goal 按照 docs/speed_optimization_implementation_plan.md 实施 P1 阶段优化，基于 P0 结果做 FP16 normalized GEMM KNN、tile batch、anomaly map batch interpolate 和 in-memory 分类。不做 TensorRT/INT8。要求保留 cdist/file-crop fallback，并跑固定 benchmark/demo 回归。
```

P2 goal：

```text
/goal 按照 docs/speed_optimization_implementation_plan.md 实施 P2 阶段优化，基于 P1 结果推进 ONNX/TensorRT FP16、classifier INT8 PTQ、可选 backbone INT8 和 memory bank 压缩 sweep。要求记录校准数据、engine 元数据、召回回归和分类一致性。
```

### 每次优化必须落日志

每个优化提交前，必须在 `docs/speed_optimization_logs/` 下新增或更新一份日志。日志文件命名：

```text
docs/speed_optimization_logs/YYYYMMDD_<stage>_<short_topic>.md
```

示例：

```text
docs/speed_optimization_logs/20260706_p0_no_save_and_k1.md
docs/speed_optimization_logs/20260707_p1_fp16_gemm_knn.md
```

日志必须包含：

```markdown
# <stage> <short topic>

## Summary

- 做了什么：
- 没做什么：
- 影响范围：

## Code Changes

- 主要文件：
- 新增配置/CLI：
- 兼容/回退路径：

## Benchmarks

### Before

- 分支/commit：
- benchmark 命令：
- 关键耗时：
- 7 图候选数：
- 分类耗时：

### After

- 分支/commit：
- benchmark 命令：
- 关键耗时：
- 7 图候选数：
- 分类耗时：

## Recall / Output Check

- proposal_count 变化：
- top score 分布：
- 关键 overlay 抽查：
- 分类 top-1/top-3 一致性：

## Risks

- 召回风险：
- 误检风险：
- 工程风险：

## Next

- 下一步：
- 阻塞项：
```

若某次优化没有日志，不允许提交为阶段完成。日志和代码变更可以同一个 commit，也可以先提交代码再追加日志 commit，但阶段验收时日志必须齐全。

## 4. 瓶颈排序

按当前代码和性能结果，瓶颈优先级如下。

1. **逐 tile `wide_resnet50_2` backbone**
   当前 `2048x512` 图使用 `512x512` 和 `768x512` 双尺度 tile，推理按 tile 循环执行 backbone，Python 循环和 GPU kernel launch 开销高，GPU 利用率不充分。

2. **FP32 `torch.cdist` KNN**
   当前 memory bank 约 `5913x1536`，单图 query patch 数约数万级，KNN 计算量大。当前 KNN 强制 `float()`，配置里的 AMP 没有真正覆盖 KNN。

3. **`k=9` 但推理只用 top-1**
   当前配置 `patchcore.knn.k: 9`，但 anomaly score 实际只取 `dist[:, 0]`。生产推理是 top-1 使用方式，却支付了 top-k 成本。

4. **heatmap/mask/crop/overlay 写盘**
   `infer_one_image()` 固定保存 heatmap、overlay、crop、mask。demo 耗时明显高于 no-save benchmark，说明展示产物写盘放大了延迟。

5. **crop 落盘后再分类**
   分类阶段从 manifest 读取 `crop_path`，对大量小 JPEG 执行 PIL open/resize/tensor normalize，造成 IO 和 Python 开销。7 图 demo 产生 444 个 crop，分类总耗时约 `4.642s`。

6. **CPU 后处理**
   当前 CPU 后处理约 `66ms/张`，不是第一瓶颈；当 backbone/KNN 被压缩后，它会成为次级瓶颈。

7. **重复读图和同步点**
   `infer_one_image()` 和 `infer_image_map()` 对同一图片重复读取。demo/benchmark 中部分同步点用于计时合理，但不适合吞吐路径。

## 5. P0：1 天内低风险加速和精确 profiling

目标：不改变算法语义，先去掉明显浪费，拿到真实 stage timing，并把 demo/review 与 online 推理口径分开。

### P0.1 Online / no-save 模式

改造要求：

- 新增 online 推理开关，部署模式默认不保存 heatmap、mask、overlay。
- crop 保存从必选改为按需：review/demo 保存，online 可不保存或只保存必要 crop。
- 保留现有 review/demo 输出能力。

建议配置：

```yaml
runtime:
  mode: "review"          # review | online
  profile_timing: false

postprocess:
  outputs:
    save_crops: true
    save_masks: true
    save_heatmaps: true
    save_overlay: true
```

online profile 中：

```yaml
runtime:
  mode: "online"

postprocess:
  outputs:
    save_crops: false
    save_masks: false
    save_heatmaps: false
    save_overlay: false
```

验收：

- review/demo 输出保持不变。
- online 模式仍生成 proposals JSONL。
- online 模式候选数与 review 模式一致或在允许误差内一致。

### P0.2 消除重复读图

改造要求：

- `PatchCoreInferEngine` 增加基于灰度数组的推理入口，例如 `infer_image_array(gray)`.
- `infer_one_image()` 只调用一次 `load_gray()`，不再把路径传给内部函数重复读图。
- 保留原 `infer_image_map(image_path)` 作为兼容入口，内部可调用 array 版。

验收：

- 单图和批量 demo 输出候选数不变。
- no-save benchmark 记录读图耗时下降。

### P0.3 KNN 推理改 `k=1`

改造要求：

- 推理 profile 中将 `patchcore.knn.k` 改为 `1`，或在推理 fast path 中直接使用 top-1。
- 保留 `k=9` debug 配置，方便对照。
- 如果未来使用 PatchCore reweight，再恢复 top-k。

验收：

- 固定 7 图候选数、top score 分布、overlay 无明显召回损失。
- KNN stage timing 降低。

### P0.4 Stage profiling

必须拆分并输出以下耗时：

```text
read_gray_ms
roi_ms
tile_extract_ms
tensor_preprocess_ms
backbone_ms
embedding_ms
knn_ms
tile_to_map_ms
merge_ms
aux_photometric_ms
aux_small_contrast_ms
proposal_cc_ms
dark_blob_ms
crop_make_or_save_ms
classifier_preprocess_ms
classifier_model_ms
classifier_post_ms
draw_outputs_ms
```

输出位置：

- FPS benchmark 写入 `benchmark_fps.json`。
- demo batch 写入 `batch_summary.json`。

验收：

- 能独立看到 backbone、KNN、CPU 后处理和分类耗时。
- 每个优化 PR 都能比较 stage timing。

### P0.5 分类 batch size sweep

改造要求：

- 对 `batch_size = 32 / 64 / 128` 做固定 7 图对比。
- 记录分类总耗时、显存占用、失败情况。
- 选择默认 batch size，以不 OOM 为前提。

验收：

- 结果写入 benchmark 或单独 markdown。
- 分类 top-1/top-3 输出 schema 不变。

### P0 预期收益

保守目标：

```text
端到端：1.44s/张 -> 0.8~1.1s/张
```

P0 不追求极限速度，核心是去掉明显写盘/重复读图/k=9 浪费，并获得可靠 profiling。

## 6. P1：1 周内 FP16/GEMM KNN、tile batch、in-memory 分类

目标：仍在 PyTorch/Windows/CUDA 主环境内完成结构性加速，不强依赖 TensorRT 环境。

### P1.1 FP16 normalized GEMM top-1 KNN

改造要求：

- 新增 KNN fast path：`knn_l2_top1_normalized_mm`.
- 利用 embedding 已 L2 normalize 的事实，用矩阵乘法计算 nearest neighbor。
- memory bank resident tensor 支持 FP16，并缓存转置 `memory_t`.
- 旧 `torch.cdist` KNN 保留为 debug / regression backend。

建议配置：

```yaml
patchcore:
  knn:
    k: 1
    backend: "normalized_gemm"   # cdist | normalized_gemm
    memory_dtype: "fp16"
    chunk_query: 32768
```

验收：

- `cdist` 与 `normalized_gemm` 在固定样本上的 top-1 距离/排序差异可解释。
- 固定 7 图候选召回无明显下降。
- KNN stage timing 明显下降。

### P1.2 Tile 按尺度 batch 化

改造要求：

- 每个尺度内把 tile stack 成 batch，一次 backbone forward。
- `512x512` tile 和 `768x512` tile 分别 batch，避免不同 shape 混 batch。
- 保持现有 merge 逻辑和 ROI clipping 语义。

验收：

- 输出 anomaly map 尺寸不变。
- 固定 7 图候选数和 overlay 可接受。
- backbone stage timing 降低。

### P1.3 Anomaly map batch interpolate

改造要求：

- 新增 batch 版 patch score -> anomaly map。
- 减少每 tile `.cpu().numpy()` 同步。
- 初期可以仍在 CPU 做最终 gaussian / merge；后续再评估 GPU blur。

验收：

- anomaly map 数值与原实现差异在可接受范围。
- tile_to_map stage timing 降低。

### P1.4 In-memory crop 分类

改造要求：

- 候选生成后直接传 crop arrays / tensors 给分类 fallback。
- 避免先保存 JPEG crop，再通过 PIL 读回。
- 保留当前 manifest 的 `crop_path` 字段；review 模式继续可保存 crop。
- 分类输出 JSONL schema 保持兼容。

验收：

- PyTorch file-crop 分类 vs in-memory crop 分类 top-1/top-3 一致率可接受。
- 分类 stage timing 降低。
- 固定 7 图 `classified_proposals.jsonl` schema 不变。

### P1 预期收益

保守目标：

```text
端到端：0.45~0.8s/张
```

如果 P1 后候选阶段仍高于 `300ms/张`，必须依据 stage timing 决定是否进入 TensorRT backbone 或 memory bank 压缩。

## 7. P2：TensorRT/ONNX/INT8 量化和 memory 压缩

目标：基于 P0/P1 profiling 结果，对收益最高的部分做工程化量化。

### P2.1 Backbone + embedding TensorRT FP16

改造要求：

- 导出 backbone + embedding wrapper，而不是完整后处理链路。
- 分别构建 `512x512` 和 `768x512` 两个 TensorRT FP16 engine。
- dynamic batch 支持每尺度 tile batch。

建议产物：

```text
artifacts/onnx/backbone_embed_512.onnx
artifacts/onnx/backbone_embed_768.onnx
artifacts/trt/backbone_embed_512_fp16.engine
artifacts/trt/backbone_embed_768_fp16.engine
```

验收：

- TensorRT embedding 与 PyTorch FP16 embedding cosine similarity 达标。
- 使用 TensorRT embedding 重建 anomaly map 后，固定 7 图候选结果可接受。

### P2.2 Classifier TensorRT FP16 / INT8

改造顺序：

1. PyTorch FP16 + in-memory batch。
2. ONNX + TensorRT FP16。
3. TensorRT INT8 PTQ。
4. 如 PTQ 分类一致性不足，再考虑 QAT。

INT8 校准数据：

```text
至少 2000~10000 个历史 proposal crop
包含 background 和 non-background
覆盖不同缺陷类别、亮度、尺寸、padding、ROI 位置
```

验收：

- PyTorch vs TensorRT FP16 top-1/top-3 一致率。
- PyTorch vs TensorRT INT8 top-1/top-3 一致率。
- background / non-background 一致率。
- 低置信样本人工抽查。

### P2.3 Backbone INT8

约束：

- Backbone INT8 风险高于 classifier INT8。
- INT8 backbone 会改变 feature distribution。
- 必须重建 memory bank。
- 必须重新标定 threshold、min_score、min_peak_score、dark_blob 合并策略。

验收：

- 重建 memory bank 后通过固定 7 图、normal_val、synthetic hit、人工关键样例回归。
- 如果召回下降明显，停止 INT8 backbone，回退 FP16 backbone。

### P2.4 Memory bank 压缩 sweep

按以下规模做 sweep：

```text
5913 -> 4096 -> 2048 -> 1024
```

每档记录：

```text
candidate_no_save_ms
proposal_count
normal_val avg proposals
synthetic hit rate
关键人工样例 recall
top score distribution
```

默认不直接做 INT8 memory bank，除非 FP16 GEMM + coreset 压缩仍不能满足速度目标。

### P2 预期收益

保守目标：

```text
工程化 FP16/TensorRT 后：0.2~0.4s/张
激进 INT8 + memory 压缩后：0.12~0.27s/张
```

更低耗时需要接受召回、候选数、双尺度策略或 embedding 维度的取舍。

## 8. 代码改造点

### 推理主链路

重点文件：

- `src/steelad/infer/engine.py`
- `src/steelad/patchcore/knn.py`
- `src/steelad/data/transforms.py`
- `src/steelad/patchcore/anomaly_map.py`

必须改造：

- `PatchCoreInferEngine` 支持 FP16 memory、`memory_t`、KNN backend 选择。
- `infer_image_map()` 拆成 array 输入和 path 兼容入口。
- tile 推理从逐 tile 循环改成按尺度 batch。
- `infer_one_image()` 读取 `postprocess.outputs`，按模式决定是否保存产物。

### 分类链路

重点文件：

- `src/steelad/infer/classify_adapter.py`
- `scripts/demo_batch_images.py`
- `scripts/demo_single_image.py`

必须改造：

- 支持 in-memory crop 输入。
- 分类 batch size 可配置并可 benchmark。
- 保持 JSONL 输出 schema 不变。
- 保留 file-crop fallback，方便回归和调试。

### Benchmark 和 demo

重点文件：

- `scripts/benchmark_single_image_fps.py`
- `scripts/benchmark_fps.ps1`
- `scripts/demo_batch_images.py`
- `scripts/demo_batch.ps1`

必须改造：

- 增加 stage timing。
- 分清 online benchmark 和 review/demo 输出。
- 固定 7 图 batch demo 作为回归入口。

## 9. 性能验证方法

每个优化 PR 必须至少运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 `
  -ImagePath data\raw_unlabeled\1002.jpg `
  -Warmup 5 `
  -Repeats 30
```

以及固定 7 图 demo：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult
```

必须记录：

- `candidate_no_save_ms`
- `core_anomaly_map_ms`
- stage timing
- 7 图 `proposal_count`
- 每图 `proposal_count`
- 分类总耗时
- `boxed_overlays` 抽查结果

性能结果写入对应 run JSON，并在 PR 描述中列出 before/after。

每次运行后，还必须把关键 before/after 摘要写入 `docs/speed_optimization_logs/` 对应日志，避免后续无法追踪优化历史。

## 10. 召回与分类一致性回归

候选生成改动必须比较：

- 固定 7 图 proposal 数。
- top score 分布。
- ROI 边界是否正常。
- 关键大缺陷是否仍有候选。
- 浅色小缺陷是否仍有候选。
- 深色缺陷本体框是否仍完整。

分类链路改动必须比较：

- PyTorch file-crop vs in-memory crop top-1/top-3。
- PyTorch FP16 vs TensorRT FP16 top-1/top-3。
- PyTorch FP16 vs TensorRT INT8 top-1/top-3。
- background / non-background 一致率。

允许的默认策略：

- 如果速度提升明显但候选召回下降，默认不接受。
- 如果分类类别轻微变化但 background / non-background 一致，进入人工抽查。
- 如果关键缺陷漏候选，必须回退对应优化。

## 11. 风险与回滚策略

### 召回风险

FP16 风险低，INT8 backbone、embedding 降维、memory 压缩、减少尺度风险高。所有改变 feature distribution 的优化都必须重新标定阈值和 memory bank。

### 误检风险

memory 压缩或 KNN 近似可能增加 normal patch 距离，导致候选变多。必须同时观察 normal_val 平均候选数和固定 7 图候选数。

### 分类一致性风险

in-memory crop 与 JPEG crop 可能存在预处理差异。必须固定 crop padding、RGB 转换、resize、normalize 逻辑。

### TensorRT 维护风险

TensorRT engine 与 GPU 架构、TensorRT 版本、CUDA 版本相关。engine 产物必须记录：

```text
TensorRT version
CUDA version
GPU model
input shape
precision
source checkpoint hash
calibration dataset hash
```

### 回滚策略

每个优化必须保留旧 backend：

- KNN：`cdist` fallback。
- 分类：file-crop PyTorch fallback。
- Backbone：PyTorch fallback。
- 输出：review/demo 保存模式 fallback。

默认以配置开关控制新旧路径，不直接删除旧实现。
