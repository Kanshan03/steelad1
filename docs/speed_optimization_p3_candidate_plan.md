# SteelAD P3 候选生成加速实施计划

## 1. 背景与结论

本计划承接 `speed-optimization-p2` 之后的下一阶段优化。P0/P1/P2 已经完成 online/no-save、KNN `k=1`、stage profiling、FP16 GEMM KNN、tile batch、in-memory 分类、ONNX/TensorRT 前置探测、分类器 TensorRT 实验和 memory bank sweep，但 P2 的主要工作仍是量化前置与分类器实验，候选生成本身还没有结构性突破。

当前必须继续遵守以下约束：

- 不切换 YOLO、RT-DETR 或其他监督式检测器。
- 不重做监督检测主线。
- 保留 PatchCore-style candidate generation、memory bank KNN 和 crop classifier。
- 优先保证候选召回，不用单纯减少候选数换速度。
- 每次优化必须在 `docs/speed_optimization_logs/` 落日志。
- 每个新 backend 必须保留 PyTorch fallback 和可回滚配置。

当前关键性能状态：

| 阶段 | 关键结果 |
| --- | --- |
| P0 | candidate no-save `487.715 -> 462.267 ms/张`，固定 7 图候选 `6.910s -> 5.714s`，proposal `444 -> 444` |
| P1 | candidate no-save `362.455 ms/张`，core anomaly map `298.635 ms/张`，固定 7 图 `445 proposals` |
| P2 | candidate no-save `347.598 ms/张`，固定 7 图候选约 `5.230s`，固定 7 图 `445 proposals` |
| P2 memory sweep | `5913=350.804ms/445候选`，`4096=330.028ms/405候选`，`2048=327.180ms/358候选`，`1024=324.965ms/392候选` |

P2 结论很明确：memory bank 压缩只省约 `20~26ms`，但候选数量变化明显，不适合作为默认提速路线。下一阶段主线必须转向候选生成本身，优先处理双尺度 tile、`wide_resnet50_2` backbone、patch embedding、anomaly map rebuild 和 CPU 后处理。

P3 的总目标：

```text
短期 P3-A：candidate no-save 310~330 ms/张
P3-B：candidate no-save 180~260 ms/张
P3-B + P3-C：candidate no-save 120~220 ms/张
P3-B + P3-C + P3-D/E：candidate no-save 90~180 ms/张
```

如果目标是 `>=300 FPS`，也就是 `<=3.33ms/张`，在保留当前 PatchCore 多尺度 tile、WideResNet、数万 patch、memory bank nearest neighbor 和后处理逻辑的前提下不现实。P3 的目标是把候选阶段从目前约 `347ms/张` 推到更接近工业可讨论范围，而不是承诺 300 FPS。

## 2. 当前瓶颈排序

1. **tile 数和双尺度策略**
   - 当前 `2048x512` 图在 ROI 接近全宽时，`512x512 stride=384` 约 5 个 tile，`768x512 stride=512` 约 4 个 tile，合计约 9 个 tile。
   - 实际生产图更宽时，tile 数近似随宽度线性增长，是最大结构性风险。

2. **`wide_resnet50_2` backbone**
   - P1 已把 KNN 改为 FP16 GEMM top-1，memory bank sweep 证明继续压 bank 收益小。
   - 剩余候选主耗时最可能来自 9 个高分辨率 tile 的 backbone 前向。

3. **patch embedding**
   - layer2/layer3 对齐、上采样、concat、L2 normalize 与 backbone 紧密耦合。
   - 后续 TensorRT 化应把 backbone + embedding 作为一个 feature extractor 导出，而不是只导 backbone。

4. **FP16 GEMM KNN**
   - P1 后已不是第一瓶颈，但仍有几十毫秒级成本。
   - 后续优化重点是 stream top-1、减少完整 similarity matrix 常驻和减少中间张量写读。

5. **anomaly map interpolate / merge**
   - P1 已做 batch interpolate，但仍需要确认 GPU/CPU 往返和 merge 同步点。
   - TensorRT backbone 后，这部分会变成更显眼的次级瓶颈。

6. **photometric / small_contrast / dark_blob**
   - 这几类辅助图对浅色小缺陷和深色缺陷补框有召回价值，不能简单删除。
   - 当前预计与 proposal 后处理一起占 `50~70ms` 区间。

7. **connected components / NMS**
   - NMS 通常不是大头，connected components 和 stats 更可能是 CPU 成本来源。
   - 后续优先做 ROI crop 限定和触发区域限定，再评估 GPU/C++ 化。

8. **IO、Python loop、GPU sync**
   - P0 已去掉主要写盘路径，P1 已做按尺度 tile batch。
   - 仍需继续查隐式 `.cpu()`、`torch.cuda.synchronize()`、重复 tensor 分配和 Python 调度。

## 3. P3-A：精确 profiling 和低风险优化

目标：不改变候选语义，先把 P2 `347.598ms/张` 的构成拆清，并压掉显性同步、重复分配和 CPU/GPU 往返。

建议分支：

```text
speed-optimization-p3a-profile-lowrisk
```

必须新增或完善 stage profile，至少包含：

```text
read_gray_ms
roi_ms
tile_extract_ms
h2d_ms
backbone_ms
embedding_ms
knn_ms
map_interpolate_ms
map_merge_ms
aux_photometric_ms
aux_small_contrast_ms
threshold_ms
cc_ms
dark_blob_ms
nms_ms
crop_ms
classifier_ms
draw_ms
```

实现要求：

- `scripts/benchmark_single_image_fps.py` 增加 `--profile-stages`。
- FPS 主计时和 stage profile 分开，避免 stage profiling 的同步开销污染 FPS 口径。
- `runs/<stage>/stage_profile.json` 写入每个 stage 的平均值、p50、p90、p99。
- 检查 no-save candidate 路径中是否仍有非必要 `.cpu()` 或同步点。
- 对 512 和 768 两个尺度建立可复用 buffer，减少每图重复分配。
- 保持 proposals 与 P2 一致，P3-A 不引入召回语义变化。

可选评估：

- CUDA graph：只针对固定 shape 的 `512` 和 `768` scale path，输入 batch padding 到固定大小。
- `torch.compile`：只尝试封装后的 feature embedding 模块，若 Windows/cu130 环境不稳定或 graph break 多，立即放弃。

验收目标：

```text
candidate no-save <= 330ms/张
proposal_count 与 P2 一致
top score delta 仅允许浮点误差
fixed 7 图 key overlay 无变化
```

阶段日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3a_profile_lowrisk.md
```

建议 tag：

```text
p3a-profile-lowrisk-pass
```

## 4. P3-B：TensorRT FP16 feature backend

目标：把候选阶段最大 compute 模块迁移到 TensorRT FP16。只替换 feature extractor，KNN、anomaly map 和 postprocess 先保留 PyTorch，降低一次性改动风险。

建议分支：

```text
speed-optimization-p3b-trt-backbone
```

导出策略：

- 分别导出 512 和 768 两个固定空间 ONNX，不先做一个大动态 H/W 模型。
- ONNX wrapper 必须包含 backbone、layer2/layer3 对齐、concat 和 L2 normalize。
- 输出优先使用 `[B,1536,Hf,Wf]`，也可使用 `[B,N,1536]`，但必须在 compare 脚本里固定 shape 和数值验证。

建议产物：

```text
artifacts/onnx/steelad_embed_512_fp32.onnx
artifacts/onnx/steelad_embed_768_fp32.onnx
artifacts/trt/steelad_embed_512_fp16.engine
artifacts/trt/steelad_embed_768_fp16.engine
```

建议 dynamic batch profile：

```text
512 engine:
min = 1x3x512x512
opt = 5x3x512x512
max = 8x3x512x512

768 engine:
min = 1x3x512x768
opt = 4x3x512x768
max = 8x3x512x768
```

接口设计：

```python
class FeatureExtractorBackend:
    def infer_embeddings(self, x: torch.Tensor, scale_name: str) -> torch.Tensor:
        ...
```

必须实现：

```text
PyTorchEmbeddingBackend
TensorRTEmbeddingBackend
CompareEmbeddingBackend
```

配置建议：

```yaml
runtime:
  feature_backend: "pytorch"  # pytorch | tensorrt | compare
  trt_512_engine: "artifacts/trt/steelad_embed_512_fp16.engine"
  trt_768_engine: "artifacts/trt/steelad_embed_768_fp16.engine"
  trt_fallback_on_error: true
  compare_trt_pytorch: false
```

一致性验收分 4 层：

```text
embedding:
  mean_abs_error <= 2e-3
  p99_abs_error <= 1e-2
  max_abs_error <= 5e-2
  mean cosine similarity >= 0.999
  p1 cosine similarity >= 0.995

patch score:
  top1 nearest index 一致率只记录，不强制 100%
  patch distance mean_abs_delta <= 1e-2
  patch distance p99_abs_delta <= 3e-2
  Spearman rank correlation >= 0.995

anomaly map:
  fused map mean_abs_delta <= 0.01
  fused map p99_abs_delta <= 0.03
  global quantile threshold delta <= 1%
  high response region IoU >= 0.98

proposal:
  fixed 7 图 proposal_count delta <= 1
  matched bbox IoU >= 0.95
  top score relative error <= 2%
  key overlay 人工确认无漏检
  classifier background/non-background 一致
```

TensorRT FP16 是否重建 memory bank：

- 默认先不重建，用原 PyTorch memory bank 做一致性验证。
- 如果 score、map、proposal 漂移超阈值，再用 TensorRT feature extractor 重建 memory bank 并重新标定阈值。
- TensorRT INT8 backbone 一定要重建 memory bank，并且重新标定阈值，不作为 P3-B 默认目标。

验收目标：

```text
candidate no-save 180~260ms/张
fixed 7 图 proposal_count delta <= 1
关键 overlay 不漏检
TensorRT 异常时自动 fallback PyTorch backend
```

阶段日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3b_trt_backbone_fp16.md
```

建议 tag：

```text
p3b-trt-embed-export
p3b-trt-hybrid-pass
p3b-trt-hybrid-rejected
```

## 5. P3-C：tile 策略 A/B

目标：在不明显损失召回的情况下减少平均 tile 数。该阶段属于中风险，不允许只看速度和 proposal_count，必须人工抽查关键 overlay。

建议分支：

```text
speed-optimization-p3c-tile-ab
```

当前 tile 数近似：

```text
n512(W) = 1 + ceil(max(W - 512, 0) / 384)
n768(W) = 1 + ceil(max(W - 768, 0) / 512)
n_total = n512 + n768
```

典型 ROI 宽度：

| ROI 宽度 | 512 tile | 768 tile | 合计 |
| ---: | ---: | ---: | ---: |
| 2048 | 5 | 4 | 9 |
| 4096 | 11 | 8 | 19 |
| 8192 | 21 | 16 | 37 |
| 12288 | 32 | 24 | 56 |

必须实验的策略：

```text
A0: baseline 双尺度全量
A1: only 512 全量
A2: only 768 全量
A3: 512 全量 + 768 只对高响应 x 区域 refine
A4: 灰度预筛 tile + 双尺度可疑 tile
A5: 512 stride 384 -> 448/512
A6: 768 stride 512 -> 640/768
```

推荐优先实现 A3：

```text
1. 512 全图扫，得到 fused_map_512。
2. 根据 fused_map_512、photometric、small_contrast 找 risk intervals。
3. 对 risk intervals 扩张 256~384 px。
4. 只在这些 x 区间运行 768 tile。
5. 512 map 与局部 768 map max 融合。
```

A3 的保守策略：

- risk interval 阈值取低，宁可多跑 768 局部补扫。
- 不能依赖分类结果决定是否补扫，因为补扫发生在候选生成阶段。
- 对关键图保留 `full_dual_scale` 对照输出。
- 可保留 periodic 768 audit 作为在线监控策略，但不作为第一版默认。

验收重点：

```text
不能漏关键暗斑
不能漏浅色小缺陷
不能漏大缺陷
不能把相邻独立缺陷粗暴合并
candidate no-save 在 P3-B 基础上再降 15~35%
```

输出报告：

```text
runs/<stage>/tile_strategy_ab_summary.csv
runs/<stage>/missed_candidate_report.jsonl
runs/<stage>/per_strategy_key_overlay/
```

阶段日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3c_tile_ab.md
```

建议 tag：

```text
p3c-tile-ab-results
```

## 6. P3-D：KNN/anomaly map 融合

目标：减少 similarity matrix 和 anomaly map rebuild 的中间张量、显存读写和 Python 调度。

建议分支：

```text
speed-optimization-p3d-knn-map-fusion
```

实现方向：

- 保留当前 FP16 normalized GEMM top-1 作为默认稳定路径。
- 新增 stream top-1 backend，避免完整 `[query_count, memory_count]` similarity matrix 常驻。
- query 分块维护 `best_sim` 和 `best_idx`，每块完成后直接更新 top-1。
- anomaly map 支持 GPU merge，尽量推迟 `.cpu()` 到最终 connected components 前。
- 只有 profiling 证明 KNN+map 仍超过 `40~50ms` 时，才评估 CUDA C++ extension。

建议配置：

```yaml
patchcore:
  knn:
    backend: "fp16_gemm_stream_top1"
    query_block: 16384
    memory_block: 5913
```

验收目标：

```text
KNN+map stage 再降 10~25ms
proposal_count 与 P3-B 一致或 delta <= 1
score 分布无系统性漂移
显存峰值下降或不升高
```

阶段日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3d_knn_map_fusion.md
```

建议 tag：

```text
p3d-knn-map-fusion-pass
```

## 7. P3-E：后处理 GPU/C++ 化评估

目标：在 backbone/KNN 压低后，评估 CPU 后处理是否成为主瓶颈，并只迁移确实值得迁移的部分。

建议分支：

```text
speed-optimization-p3e-postprocess-gpu
```

低风险优先项：

- 只在 ROI crop 上做 connected components，不在全图上做。
- `dark_blob` 增加 trigger，只在存在高 dark residual 或疑似暗斑区域时运行。
- quantile 使用 `np.partition` 或 GPU `torch.quantile` 评估，减少全图排序成本。

GPU 评估项：

- photometric Gaussian blur 用 torch separable conv 试验。
- small_contrast 用 max/min pooling 近似局部对比度。
- dark residual 用 GPU tensor 计算。
- torch 辅助图必须与 cv2 版本并行输出做 proposal diff，不允许直接替换默认语义。

不轻易改的逻辑：

- photometric / small_contrast / dark_blob 不能默认关闭。
- dark_blob 的目标是补完整深色缺陷本体，不是全局合并相邻热图候选。
- NMS 只去高度重复框，不能把邻近独立缺陷粗暴合并。

验收目标：

```text
postprocess stage <= 30~40ms
dark_blob key case 不丢
proposal bbox 与 baseline 高 IoU
关键 overlay 人工抽查通过
```

阶段日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3e_postprocess_eval.md
```

建议 tag：

```text
p3e-postprocess-eval
```

## 8. 验证与日志

每个 P3 阶段必须运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1
powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

每个候选生成改动必须比较：

```text
proposal_count
per-image proposal_count
score mean/std/p50/p90/p99/max
top score per image delta
bbox match IoU
center distance
area ratio
empty/non-empty
key overlay
classifier background/non-background
classifier top-1/top-3
```

每个阶段必须输出：

```text
runs/<stage>/benchmark_fps.json
runs/<stage>/stage_profile.json
runs/<stage>/proposal_diff_vs_baseline.json
runs/<stage>/classifier_diff_vs_baseline.json
runs/<stage>/overlay_review/
```

P3-B 额外输出：

```text
runs/<stage>/embedding_compare.json
runs/<stage>/map_compare.json
runs/<stage>/trt_engine_metadata.json
runs/<stage>/fallback_test.json
```

P3-C 额外输出：

```text
runs/<stage>/tile_strategy_ab_summary.csv
runs/<stage>/per_strategy_key_overlay/
runs/<stage>/missed_candidate_report.jsonl
```

每个阶段必须写日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p3x_<topic>.md
```

日志必须包含：

```markdown
# <stage> <topic>

## Summary
- 做了什么：
- 没做什么：
- 影响范围：

## Baseline
- 分支/commit：
- benchmark 命令：
- candidate no-save：
- fixed 7 图候选：
- proposal_count：

## After
- 分支/commit：
- benchmark 命令：
- candidate no-save：
- fixed 7 图候选：
- proposal_count：

## Output Consistency
- proposal_count diff：
- score diff：
- bbox diff：
- classifier diff：
- overlay 抽查：

## Risks
- 召回风险：
- 误检风险：
- 工程风险：

## Next
- 下一步：
- 阻塞项：
```

## 9. 分支与回滚

当前基线：

```text
branch: speed-optimization-p2
tag: p2-preflight-baseline
```

P3 分支顺序：

```text
speed-optimization-p3a-profile-lowrisk
speed-optimization-p3b-trt-backbone
speed-optimization-p3c-tile-ab
speed-optimization-p3d-knn-map-fusion
speed-optimization-p3e-postprocess-gpu
```

每阶段通过后再从当前阶段创建下一阶段分支。不要在同一分支混做多个阶段。

建议 tag：

```text
p3a-profile-lowrisk-pass
p3b-trt-embed-export
p3b-trt-hybrid-pass
p3b-trt-hybrid-rejected
p3c-tile-ab-results
p3d-knn-map-fusion-pass
p3e-postprocess-eval
```

如果某阶段失败，也要保留 rejected tag 和日志，避免后续重复走同一条无效路线。

所有新路径必须有 fallback：

| 模块 | 新路径 | fallback |
| --- | --- | --- |
| feature extractor | TensorRTEmbeddingBackend | PyTorchEmbeddingBackend |
| KNN | stream top-1 / fused path | FP16 GEMM top-1 |
| tile strategy | refine / prefilter | full_dual_scale |
| postprocess | torch/GPU aux maps | cv2/CPU aux maps |
| classifier | TensorRT classifier | PyTorch / ImageClassifier `.pyd` |

必须重新标定阈值的改动：

```text
TensorRT backbone 输出导致 score 分布漂移
INT8 backbone
更小 backbone
embedding 降维
memory bank compression 默认启用
tile 策略改变 fused map 分布
photometric/small_contrast/dark_blob 语义改变
```

必须重建 memory bank 的改动：

```text
backbone 架构改变
APC checkpoint 改变
embedding 维度改变
INT8 backbone
QAT backbone
PCA/projection 后的 embedding
```

默认接受策略：

- 速度提升但关键缺陷漏候选：不接受。
- proposal_count 变化但 key overlay 无漏检：进入人工抽查。
- TensorRT FP16 embedding 漂移小且 proposal 稳定：可不重建 memory bank。
- TensorRT INT8 backbone：必须重建 memory bank 并重新标定。

## 10. 下一步执行顺序

最建议的下一步是：

```text
1. 从 speed-optimization-p2 创建 speed-optimization-p3a-profile-lowrisk。
2. 做 P3-A 精确 stage profile，确认 backbone/KNN/postprocess 真实占比。
3. P3-A 通过后创建 speed-optimization-p3b-trt-backbone。
4. 做 512/768 两个 scale 的 backbone + embedding TensorRT FP16 hybrid。
5. P3-B 稳定后再进入 P3-C tile 策略 A/B。
```

当前不建议优先做：

- 继续压 memory bank 默认规模。
- 把 classifier TensorRT 纯 forward 成绩当作候选生成已经解决。
- 直接删除 768 尺度。
- 直接关闭 photometric、small_contrast 或 dark_blob。
- 未做 proposal diff 和 overlay 抽查就接受 tile 策略变化。
