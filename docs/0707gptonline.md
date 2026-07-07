According to a document from 2026-07-07，当前 `speed-optimization-p2` 已经完成 P0/P1/P2 的多项加速与验证，但 P2 主要是 ONNX/TensorRT/量化前置和分类器实验，**候选生成本身还没有发生结构性提速**；P2 candidate no-save 仍约 `347.598 ms/张`，固定 7 图候选推理约 `5.230s`，也就是约 `0.75s/张`。这和你给出的约束一致：不能切监督检测器，必须继续保留 PatchCore-style 候选生成、memory bank KNN 和 crop 分类链路。

## 1. 当前 P0/P1/P2 状态判断

P0 是有效的低风险优化。它把 online/no-save、跳过 heatmap/mask/overlay/crop 写盘、消除重复读图、PatchCore `k=1`、stage profiling 和分类 batch sweep 做完了。P0 的候选 no-save 从 `487.715 ms/张` 降到 `462.267 ms/张`，core anomaly map 从 `417.041 ms/张` 降到 `397.030 ms/张`，固定 7 图候选从 `6.910s` 降到 `5.714s`，且 proposals 保持 `444 -> 444`，top score 和分类 top-1/top-3 一致。这说明 P0 的改动基本属于“速度优化，不改变候选语义”。

P1 是目前真正有效的候选阶段工程加速。P1 做了 FP16 normalized GEMM top-1 KNN、FP16 resident memory bank、`memory_t` 转置缓存、按尺度 tile batch、batch anomaly map interpolate、in-memory crop 分类，candidate no-save 降到 `362.455 ms/张`，core anomaly map 降到 `298.635 ms/张`，也就是候选主链路有实质收益。P1 代价是固定 7 图 proposals 从 `444` 到 `445`，并且 `1040/1042/1090` 有临界候选进出，需要 overlay 抽查。

P2 到现在主要是“环境与量化前置”，不是候选生成加速。P2 完成了 ONNX/TensorRT 环境探测、导出脚本、classifier PTQ 数据准备、runtime compare、memory bank sweep，并验证了 `steelad-trt` 环境、classifier ONNX、原生 TensorRT Python API、classifier FP32/FP16 engine。但 P2 baseline candidate no-save 只是 `347.598 ms/张`，相对 P1 的 `362.455 ms/张` 只有小幅改善；这不是结构性突破。

memory bank sweep 不建议默认启用。`5913 -> 4096/2048/1024` 的速度分别是 `350.804 / 330.028 / 327.180 / 324.965 ms`，只省了约 `20–26 ms`，但 proposals 从 `445` 变成 `405/358/392`，候选变化明显且不单调。这说明当前 KNN 已经不是唯一主瓶颈，压 bank 会直接改变 normal manifold 覆盖，进而改变 anomaly score、阈值二值化和连通域输出。

当前真正瓶颈仍是：**双尺度 tile 数 × `wide_resnet50_2` backbone/embedding 计算**，其次才是 FP16 GEMM KNN、anomaly map rebuild、CPU 后处理。memory bank 压缩收益小，反过来说明 KNN 已经被 P1 大幅压下去了；候选阶段剩余大头应优先看 backbone + tile 策略，而不是继续压 bank。

## 2. 候选阶段瓶颈排序

**第 1 位：tile 数量和双尺度策略。**
对 `2048×512` 且 ROI 接近全宽的图，`512×512 stride=384` 大约 5 个 tile，`768×512 stride=512` 大约 4 个 tile，合计约 9 个 tile。每张图实际跑了两套尺度。双尺度对召回有价值，但它几乎直接放大 backbone、embedding、KNN、map rebuild 的工作量。实际生产图更宽时，tile 数按宽度近似线性增长，这是后续部署的最大结构性风险。

**第 2 位：`wide_resnet50_2` backbone。**
P1 已经把 KNN 改成 FP16 GEMM top-1，memory sweep 又证明大幅压 memory 只省二十多毫秒；因此候选主耗时不可能仍主要来自 memory bank。`wide_resnet50_2` 对 9 个高分辨率 tile 提取 layer2/layer3，是当前最值得 TensorRT 化的对象。你的原方案本来就采用 `wide_resnet50_2 + layer2/layer3 + PatchCore memory bank` 的主线，不能跳过 backbone 的工程加速。

**第 3 位：patch embedding。**
layer2/layer3 对齐、上采样、concat、normalize 的计算量和内存带宽都不小。它和 backbone 紧密耦合，最适合作为 TensorRT feature extractor 的一部分一起导出，而不是导出 backbone 后再回 PyTorch 做大量 tensor 处理。

**第 4 位：FP16 GEMM KNN。**
它仍有成本，但已经不是第一瓶颈。用 memory sweep 反推，如果把 bank 从 5913 压到 1024 只省约 25.8ms，而理论上减少了约 83% 的 memory 向量，则完整 KNN 部分上限大约几十毫秒量级。后续 KNN 优化空间主要是减少中间 similarity matrix 写读、流式 top1 和 kernel fusion，而不是单纯压 memory bank。

**第 5 位：anomaly map interpolate/merge。**
P1 已经做了 batch anomaly map interpolate，但如果当前仍有 GPU→CPU 往返、逐尺度 CPU merge、逐图 Gaussian/resize，同样会留下几十毫秒。它不是最大头，但会在 TensorRT backbone 后变成明显瓶颈。

**第 6 位：photometric / small_contrast / dark_blob。**
这几类灰度后处理主要在 CPU/OpenCV/NumPy 上跑。当前 candidate no-save 与 core anomaly map 的差值大致可把 CPU 辅助图 + proposal 后处理估到 50–70ms 区间。它们对召回和暗缺陷补框有实际贡献，不能简单删除。

**第 7 位：connected components / NMS。**
NMS 本身通常不大，因为候选数最多几十到八十级；connected components、stats、连通域过滤才是更主要 CPU 成本。OpenCV CPU 版对 2048×512 还可接受，但在 backbone TensorRT 后会更显眼。

**第 8 位：ROI / image IO。**
P0 已经消除重复读图，并支持 no-save；单张 2048×512 灰度图的 ROI 与读图不是主瓶颈。但生产图更大时，ROI 和预处理也线性增长，应做 streaming/ROI strip 化。

**第 9 位：Python 循环和 GPU sync。**
P1 已按尺度 tile batch，Python overhead 已降低；但如果每个尺度仍有多个 Python 调用、多个 tensor 分配、多个同步点，CUDA graph 和 buffer reuse 仍有收益。PyTorch 官方说明 CUDA Graphs 在 tensor shape 静态时可把多次 kernel launch 捕获为一次 replay，从而减少 CPU launch overhead；torch.compile 的收益也主要来自减少 Python overhead 和 GPU read/write，但具体收益取决于模型和 batch。([PyTorch][1])

**第 10 位：文件写盘。**
P0 已经把 benchmark/deploy no-save 做掉，因此在 candidate no-save 里不是瓶颈；但 fixed 7 图 demo 如果还写 crop、overlay、review，耗时会明显高于 no-save。工业在线路径必须继续保持 no-save/in-memory。

## 3. 候选生成继续优化路线

### A. 低风险继续优化，不改变候选语义

第一步是把 P3-A 做成“精确 profiling + 静态 shape 快路径”。不要再只看 `candidate_ms`，必须拆出 `roi_ms / tile_extract_ms / h2d_ms / backbone_ms / embedding_ms / knn_ms / map_interpolate_ms / map_merge_ms / aux_map_ms / threshold_ms / cc_ms / dark_blob_ms / nms_ms`。如果没有这些 stage，后续 TensorRT、CUDA graph、postprocess GPU 化都会盲改。

第二步是减少 CPU/GPU 往返。候选主链建议保持：tile tensor 在 GPU、backbone/embedding 在 GPU、KNN 在 GPU、tile anomaly map interpolate 在 GPU、scale map 尽量在 GPU；只有最终 fused map 或二值 mask 需要进入 CPU connected components 时再 `.cpu()`。如果当前 photometric/small_contrast 还从 numpy/cv2 生成并与 GPU map 来回转换，应明确记录同步点。

第三步是预分配 tensor 和 buffer reuse。对 2048×512 当前形状，512 scale 最大 batch 约 5，768 scale 最大 batch 约 4。可以在 `PatchCoreInferEngine.__init__` 或 first warmup 后预分配 `x512_buf / x768_buf / emb_buf / score_buf / map_buf`，避免每图重复 new tensor。若生产图 tile 数动态，按 tile_count bucket 建 buffer。

第四步是 CUDA Graph。适合的捕获单元不是整张图，而是两个静态 scale path：`x512_buf -> backbone/embedding -> KNN -> map512_buf` 和 `x768_buf -> backbone/embedding -> KNN -> map768_buf`。由于 ROI/tile count 可能变化，需要 pad 到固定 batch size 并用 valid mask 忽略无效 tile。NVIDIA 对 CUDA Graph 的官方实践说明其收益来自减少 kernel launch overhead 和提升 GPU 利用率，但前提是形状和执行图稳定。([NVIDIA Docs][2])

第五步是尝试 `torch.compile`，但不要把它当成主线保证。优先 compile 一个封装好的 `FeatureEmbeddingModule`，输入固定 `[B,3,H,W]`，输出 `[B,N,1536]`；如果 graph break 多或 Windows 上编译不稳，立即回滚。PyTorch 文档也提示 torch.compile 的收益因模型结构、batch 和是否计算瓶颈而变化。([PyTorch Docs][3])

### B. 中风险结构优化，需要一致性验证

第一优先是 **backbone + patch embedding ONNX/TensorRT FP16 hybrid**。只把 feature extractor 迁到 TensorRT，KNN/anomaly map/postprocess 暂留 PyTorch。这是最符合当前架构的提速点：不改变 PatchCore 主线，不改 memory bank KNN 逻辑，只替换特征生成后端。NVIDIA 官方文档说明 TensorRT 用于把 PyTorch/ONNX 等训练模型优化成高吞吐低延迟推理 engine，并支持混合精度和 dynamic shapes。([NVIDIA Docs][4])

第二是 KNN + anomaly map fused torch/CUDA path。P1 已经把 KNN 从 `cdist` 改到 FP16 GEMM top-1，后续若还要压几十毫秒，需要把 `similarity -> top1 -> distance -> reshape -> interpolate` 串起来，减少中间大矩阵写回和 CPU 同步。但这一步工程复杂度高，应放在 TensorRT backbone 之后。

第三是 CPU 后处理迁移。photometric/small_contrast 的 Gaussian、morphology 可以先用 torch tensor 或 OpenCV CUDA 尝试；connected components 不建议一开始押 OpenCV CUDA Python，因为 Python binding 兼容性不一定好，可靠路线是 C++ extension 或只把前面的灰度响应图 GPU 化，连通域仍留 CPU。OpenCV CPU 的 `connectedComponentsWithStats` 是常规路径；GPU CCL 在 Python 侧不一定顺滑，需以本机实际可用 API 为准。([PyImageSearch][5])

第四是 tile overlap/stride 策略优化。它会影响召回，属于中风险，必须 A/B。可以先做“不改变主尺度召回”的二阶段：512 主扫全量，768 只对高风险 x 区间补扫，而不是双尺度全量跑。

### C. 高风险但可能大幅提速

更小 backbone 是高风险但收益最大。它会改变 embedding 分布，必须重建 memory bank、重新标定阈值、重新看 key overlay。它不是 P3 首选，因为你当前还没把 `wide_resnet50_2` TensorRT 化。

单尺度主扫 + 局部二阶段 refine 是现实的结构加速候选。比如 512 全图扫，只有在 512 fused map 或灰度辅助图出现高响应/长条结构时，对对应 x 区域运行 768 refine。它可能把平均 tile 从 9 降到 5–7，但对一些只在宽尺度稳定出现的长条/弱纹理缺陷有漏检风险。

轻量灰度异常筛 tile、低分辨率粗扫 + 高分辨率局部补框也可大幅提速，但都属于召回风险项。适合在有足够人工 key set 后做，不应直接替换当前双尺度全量策略。

memory 降维/PCA/PQ/FAISS 目前不是优先项。你的 memory bank 只有 5913 vectors，压 bank 已经证明速度收益有限而候选变化大；PCA/PQ 会进一步改变距离空间，风险更高。

## 4. Backbone TensorRT 详细实施方案

应导出两个 ONNX，不要只导一个动态 H/W 大模型：

```text
artifacts/onnx/steelad_embed_512_fp32.onnx
input:  [B,3,512,512]
output: [B,4096,1536] 或 [B,1536,64,64]

artifacts/onnx/steelad_embed_768_fp32.onnx
input:  [B,3,512,768]
output: [B,6144,1536] 或 [B,1536,64,96]
```

建议输出 `[B,1536,Hf,Wf]`，因为它更接近 backbone feature map，可以在 PyTorch 侧 reshape 成 `[B,N,C]` 做 KNN；也可以导出 `[B,N,1536]`，但 ONNX reshape/transpose 需要仔细检查。关键是把 layer2/layer3 对齐、concat、L2 normalize 包进导出 wrapper，避免 TensorRT 输出 layer2/layer3 后又回 PyTorch 做大量 embedding 操作。

512 和 768 两个 scale 应分别导出。原因是 TensorRT 对固定空间 shape 的优化更强，engine 构建和 workspace 也更可控。dynamic batch 可以这样设：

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

如果生产图更大导致每个 scale batch 超过 8，则按 tile batch chunk 分多次推理，不改变 engine。

TensorRT 11 不再按旧方式使用 `BuilderFlag.FP16`。NVIDIA TensorRT 11.x 迁移文档明确说明 `BuilderFlag.FP16` 和其他 weak typing flags 已移除，应使用 ModelOpt AutoCast 把 FP32 ONNX 转成 mixed precision，再用 strongly typed network 构建。([NVIDIA Docs][6]) 因此 P3-B 推荐两条路：

```text
路线 1：FP32 ONNX → ModelOpt AutoCast FP16/mixed ONNX → TensorRT strongly typed engine
路线 2：PyTorch wrapper half/export FP16 ONNX → TensorRT strongly typed engine
```

优先路线 1，因为它更符合 TensorRT 11 的迁移方向，也能保留必要层为 FP32。TensorRT GitHub 也说明 11.x 移除了 weakly-typed networks，替换为 strongly typed networks，implicit quantization 也被 explicit quantization 替代。([GitHub][7])

比较 PyTorch vs TensorRT embedding 时，不能只看 embedding error，要分 4 层验收：

第一层是 embedding 数值：

```text
mean_abs_error <= 2e-3
p99_abs_error  <= 1e-2
max_abs_error  <= 5e-2
mean cosine similarity >= 0.999
p1 cosine similarity   >= 0.995
```

这些阈值是初始工程阈值，不是理论保证；如果最终 proposal 完全一致，可以放宽 max error，因为局部极值可能出现在无关 patch 上。

第二层是 patch score：

```text
top1 nearest index 一致率：记录但不强制 100%
patch distance mean_abs_delta <= 1e-2
patch distance p99_abs_delta <= 3e-2
Spearman rank correlation >= 0.995
```

最近邻 index 很容易因 FP16 数值扰动在等距附近变化，不能要求 100%；更重要的是距离分布和排序稳定。

第三层是 anomaly map：

```text
fused map mean_abs_delta <= 0.01
fused map p99_abs_delta <= 0.03
global_quantile threshold delta <= 1%
高响应区域 IoU >= 0.98
```

第四层是 proposal：

```text
固定 7 图 proposal_count delta <= 0 或 <=1
matched bbox IoU >= 0.95
top score 相对误差 <= 2%
key overlay 人工确认无漏检
classifier background/non-background 一致
top-1/top-3 一致或仅发生低置信临界样本变化
```

TensorRT backbone 可以只作为 feature extractor，KNN/anomaly map/postprocess 留在 PyTorch。这是最推荐的 P3-B hybrid：`TensorRT engine -> torch.Tensor embedding -> existing FP16 GEMM KNN -> existing anomaly map/postprocess`。这样回滚简单，风险集中在 embedding 生成，不会一次性改变全链路。

fallback 设计：

```yaml
runtime:
  feature_backend: "pytorch"  # pytorch | tensorrt
  trt_512_engine: "artifacts/trt/steelad_embed_512_fp16.engine"
  trt_768_engine: "artifacts/trt/steelad_embed_768_fp16.engine"
  trt_fallback_on_error: true
  compare_trt_pytorch: false
```

代码层面新增 `FeatureExtractorBackend` 接口：

```python
class FeatureExtractorBackend:
    def infer_embeddings(self, x: torch.Tensor, scale_name: str) -> torch.Tensor:
        ...
```

实现：

```text
PyTorchEmbeddingBackend
TensorRTEmbeddingBackend
CompareEmbeddingBackend  # debug only: 同时跑 PyTorch/TRT，写 error json
```

TensorRT FP16 是否需要重建 memory bank？不一定。第一步应使用原 PyTorch memory bank 做一致性验证；如果 proposal 差异超出阈值，再用 TensorRT feature extractor 重建 memory bank，并重新标定阈值。TensorRT INT8 则一定要重建 memory bank，因为 INT8 会显著改变 embedding 空间。

## 5. KNN 后续优化方案

当前 KNN 仍可能是瓶颈，但不是第一瓶颈。P1 已有 FP16 normalized GEMM top-1 和 `memory_t` cache，memory sweep 从 5913 压到 1024 只省约 26ms，说明 KNN 完整成本大概就是几十毫秒级，而不是几百毫秒级。继续优化 KNN 仍值得，但优先级低于 backbone TensorRT。

不建议把 FAISS GPU 作为 Windows 原生主线。FAISS 官方安装说明长期更偏 Linux GPU 包，Windows 官方可用性通常集中在 CPU 包或源码构建；在你当前 Windows/cu130/TensorRT 11 环境里，引入 FAISS GPU 会增加依赖风险。此前方案也已明确提醒 Windows 原生不要把主方案押在 Faiss GPU 上。

cuBLAS 手写 top-1 只有在 profiling 证明 KNN 仍超过 40–50ms 时才值得做。当前 PyTorch FP16 GEMM 底层已经走高度优化矩阵乘，手写收益主要来自“不要 materialize 完整 similarity matrix”和“GEMM 分块后直接 top1”。可行路径：

```text
query block [Qb,1536]
memory [5913,1536]
→ 分块 dot
→ 每个 query 维护 best_sim/best_idx
→ 不把 [Qb,5913] 完整矩阵留到下一步
```

如果用 PyTorch 实现，仍会生成 block similarity；如果写 CUDA kernel，可以把 dot+top1 fuse。但 1536 维 dot 与 5913 memory 的组合更像 GEMM 场景，自定义 kernel 未必超过 cuBLAS，除非设计得很好。

是否把 distance -> top1 -> score map 合并成 kernel：P3-D 可以评估，但不要 P3-A/P3-B 做。它能减少中间张量和 Python 调度，预计收益 10–25ms；实现成本和验证成本高。

可以避免完整 similarity matrix 常驻内存。当前应采用 query chunk 流式 top1，不要一次生成 `[45056,5913]`。即便每个 FP16 元素 2 bytes，这个矩阵也是约 532MB；分块能降低峰值显存和同步压力。建议在 `knn.py` 中暴露：

```yaml
patchcore:
  knn:
    backend: "fp16_gemm_stream_top1"
    query_block: 8192 | 16384 | 32768
    memory_block: 5913
```

memory bank 进一步压缩不应默认启用。候选变化大的原因是：PatchCore memory bank 不是普通 cache，而是正常纹理流形的覆盖集合。压缩 bank 会改变每个 patch 的最近邻距离，二值阈值又用分位数/最小分数，微小分布变化会被连通域和 NMS 放大。`2048` 候选少到 358，`1024` 又回到 392，说明不是简单“越小越严格”，而是 normal manifold 的局部覆盖被破坏后，异常响应空间结构发生变化。

## 6. Tile 策略优化

当前 2048×512 大约 9 个 tile。公式近似为：

```text
n512(W) = 1 + ceil(max(W - 512, 0) / 384)
n768(W) = 1 + ceil(max(W - 768, 0) / 512)
n_total = n512 + n768
```

典型宽度下：

| ROI 宽度 | 512 tile | 768 tile | 合计 |
| -----: | -------: | -------: | -: |
|   2048 |        5 |        4 |  9 |
|   4096 |       11 |        8 | 19 |
|   8192 |       21 |       16 | 37 |
|  12288 |       32 |       24 | 56 |

因此生产图如果宽度翻倍，候选耗时基本翻倍；如果宽度到 8192，当前架构候选可能接近 4 倍耗时，除非改 tile 策略或 streaming。

双尺度耗时倍增是否合理？从召回角度合理，因为 512 尺度保小缺陷，768 尺度保长条/上下文。但从工业速度角度，它是最大结构性成本。P3 应做 A/B，而不是直接删 768。

建议 A/B 方案：

```text
A0: baseline 双尺度全量
A1: only 512 全量
A2: only 768 全量
A3: 512 全量 + 768 只对高响应 x 区域 refine
A4: 灰度预筛 tile + 双尺度可疑 tile
A5: 512 stride 从 384 调到 448/512
A6: 768 stride 从 512 调到 640/768
```

单尺度主扫 + 局部补扫是最值得尝试的中风险方案。流程：

```text
1. 512 全图扫，得到 fused_map_512。
2. 根据 fused_map_512、photometric、small_contrast 找 risk intervals。
3. 对 risk intervals 扩张 256–384 px。
4. 只在这些 x 区间运行 768 tile。
5. 512 map 与局部 768 map max 融合。
```

这样平均 tile 可能从 9 降到 5–7，速度可再降 15–35%。风险是某些只有宽尺度才明显的缺陷在第一阶段 512 或灰度图里没有触发 risk interval。为保守不漏，risk interval 必须用低阈值，并且保留 periodic 768 audit，例如每 N 张或每张图低频跑部分 768 tile 监控。

降低 overlap 也能提速，但对边界小缺陷有风险。512 stride 从 384 到 512，tile 从 5 降到 4，省约 20% 的 512 分支；但落在 tile 边界的细缺陷可能变弱。A/B 验证要看 key overlay 和 proposal recall，而不是只看 proposal_count。

只对 ROI 内有效纹理区域切 tile 已经是基本要求，但还可以做更细：如果 ROI 内有局部黑段/无钢带段，应生成 x-valid segments，而不是整段 ROI 均匀切。生产图更大时建议把 ROI 变成 segment list：

```python
valid_segments = [(x1, x2), ...]
for seg in valid_segments:
    generate_horizontal_tiles(seg)
```

## 7. 后处理优化方案

photometric / small_contrast / dark_blob 可以部分 GPU 化。Gaussian blur 可用 `torch.nn.functional.conv2d` separable kernel，top-hat/black-hat 可用 max/min pooling 近似 morphology；dark residual 可直接在 torch tensor 上做：

```python
bg = gaussian_blur_torch(gray_gpu)
dark = torch.clamp(bg - gray_gpu, min=0)
bright = torch.clamp(gray_gpu - bg, min=0)
```

small_contrast 可近似为：

```python
local_max = F.max_pool2d(gray, kernel, stride=1, padding=k//2)
local_min = -F.max_pool2d(-gray, kernel, stride=1, padding=k//2)
contrast = local_max - local_min
```

这些操作语义和 OpenCV morphology 不完全一致，需要 A/B。若只用于辅助召回，可以先并行输出 `torch_aux_map` 与 `cv_aux_map`，看 proposal 是否一致。

connected components 是否值得迁 GPU/C++：现在还不是 P3-A/P3-B 的主线。它可能占 20–40ms，dark_blob 加起来可能 50–70ms；但迁移 CCL 的工程成本高，Python OpenCV CUDA binding 不一定稳定。建议先做两件低风险优化：

```text
1. 只在 ROI crop 上做 connectedComponents，不在全图上做。
2. quantile 用 np.partition 或 torch.quantile GPU，减少全图排序成本。
```

哪些后处理不能轻易改：photometric/small_contrast/dark_blob 的召回逻辑不能删，尤其 dark_blob 是为深色缺陷本体补框服务。可以优化实现，但不能把它们从 pipeline 中默认关闭。前期调试里暗斑补框的目标就是“补完整深色缺陷本体，不全局合并”，这类规则属于候选召回语义的一部分。

“保守不漏”的快速后处理方案是：

```text
1. PatchCore fused_map 保持原阈值。
2. photometric/small_contrast 在 GPU 快速算，但阈值取更低，宁可多给。
3. CPU connectedComponents 只处理 union binary mask。
4. dark_blob 只在存在高 dark residual 的局部 x 区间运行。
5. NMS 不合并邻近独立响应，只去除高度重复框。
```

## 8. 分类 TensorRT 接入是否值得优先做

分类 TensorRT 值得做，但不应作为候选优化主线。你已有 classifier FP16 TensorRT 纯 forward `84.49 ms / batch-128`，约 `0.66 ms/crop`；这说明分类模型 forward 已具备很大加速潜力，但它不包含 crop、resize、normalize、JSONL、Python 调度，也不优化候选生成。

如果 7 图 445 crops，纯 TRT forward 大约 4 个 batch，也就是约 340ms；加上 preprocessing 和调度，实际可能在 0.8–1.5s/7图。相对当前 4.3s/7图分类，可能节省 2.8–3.5s，也就是每图 0.4–0.5s。这个收益很可观，但候选 no-save 仍是 0.35s/图，固定 demo 候选仍约 0.75s/图，最终仍受候选限制。

所以建议：**分类 TensorRT 作为并行支线推进，但 P3 主线必须是候选生成**。如果先做分类 TensorRT，端到端展示会好看，但会掩盖候选阶段仍不达标的问题。

外部 `ImageClassifier` 文档已支持 `predict_batch` 和 `export_to_onnx`，也支持 PIL Image 输入；你的 in-memory crop 链路可以继续保留 file fallback，同时为 TensorRT classifier 提供 tensor backend。

## 9. 具体代码修改建议

### `src/steelad/infer/engine.py`

`PatchCoreInferEngine.infer_image_map`：

```text
P3-A:
- 增加 detailed timing dict：tile_extract、h2d、backbone、embedding、knn、map_interpolate、merge、aux_map。
- 确保 no-save benchmark 中没有隐式 .cpu() / synchronize。
- 对 512/768 分支使用固定 buffer，避免每图分配。
- 支持 feature_backend 参数：pytorch / tensorrt / compare。

P3-B:
- 把 PyTorch feature extraction 封装为 PyTorchEmbeddingBackend。
- 新增 TensorRTEmbeddingBackend，输入 batch tile tensor，输出 embedding tensor。
- infer_image_map 不关心 backend，只接收 embedding 后继续走原 KNN。

P3-D:
- 可选 fused_knn_map_backend：pytorch_gemm / stream_top1 / cuda_ext。
```

`infer_one_image`：

```text
- 保持 online/no-save 默认。
- 增加 run_mode=benchmark/review/online。
- online 模式不生成 overlay、heatmap 文件、mask 文件。
- 若 classify_in_memory=true，直接把 crop tensor/array 放入 classify_adapter，不再落盘。
```

### `src/steelad/data/tiling.py`

`generate_horizontal_tiles`：

```text
- 返回 tile_count、scale_name、valid_ratio、segment_id。
- 支持 valid_segments，不只支持单个 ROI x1/x2。
- 支持 strategy：
  full_dual_scale
  primary_512_only
  primary_512_plus_768_refine
  grayscale_prefilter
- 支持固定 batch padding，为 CUDA graph / TensorRT dynamic batch 做准备。
```

建议新增：

```python
def generate_tiles_for_segments(segments, tile_w, stride_x, height=512):
    ...
```

### `src/steelad/patchcore/knn.py`

```text
- 保留当前 FP16 normalized GEMM top1。
- 增加 stream_top1 参数，不 materialize 超大 sim matrix。
- 记录 knn_block_count、query_count、memory_count、dtype、max_memory_allocated。
- 不建议默认开启 compressed memory bank。
```

建议接口：

```python
def knn_top1_scores(
    query: torch.Tensor,
    memory_t: torch.Tensor,
    backend: str = "fp16_gemm",
    query_block: int = 16384,
    return_indices: bool = False,
) -> torch.Tensor:
    ...
```

### `src/steelad/patchcore/anomaly_map.py`

```text
- batch interpolate 已有，继续确保它全程 GPU。
- 新增 option：merge_on_gpu=true。
- Gaussian blur 如果仍在 CPU，先改为 scale/full-map 一次，而不是每 tile 一次。
- 输出 debug 时才 .cpu().numpy() 保存 heatmap。
```

### `src/steelad/postprocess/proposals.py`

```text
- 把 postprocess 拆 timing：
  threshold_ms
  photometric_ms
  small_contrast_ms
  dark_blob_ms
  cc_ms
  nms_ms
- 只在 ROI crop 做 connectedComponents。
- dark_blob 增加 trigger：只有 dark residual 高于阈值或 fused map 存在疑似暗斑区域时运行。
- 增加 torch_aux_maps 试验开关，但默认仍用 cv2 语义。
```

### `src/steelad/infer/classify_adapter.py`

```text
- 继续保留 .pyd ImageClassifier 路径。
- 新增 backend=tensorrt_classifier。
- 支持 input_crops: list[np.ndarray] / torch.Tensor，不要求 crop_path。
- manifest schema 保持不变；无 crop_path 时仍可写 crop_bbox 和 classification。
```

### `scripts/p2_export_onnx.py`

```text
- 扩展为 export feature embedding ONNX：
  --target backbone-embed
  --scale 512 | 768
  --checkpoint apc_feature_adapter.pt
  --output steelad_embed_512_fp32.onnx
- 支持 --output-format grid | sequence。
- 导出后自动跑 PyTorch vs ONNX embedding compare。
```

### `scripts/p2_compare_classifier_runtimes.py`

```text
- 保留 classifier compare。
- 增加 --include-preprocess，用实际 crop resize/normalize 计时。
- 区分 pure_forward_ms 与 end_to_end_classifier_ms。
```

### `scripts/benchmark_single_image_fps.py`

```text
- 增加 --profile-stages。
- 输出 per-stage JSON。
- 支持 --feature-backend pytorch/tensorrt/compare。
- 支持 --tile-strategy。
- 支持 --memory-bank。
- 输出 proposal diff summary。
```

## 10. 建议的下一阶段 P3 目标

### P3-A：候选阶段精确 profiling 和低风险优化

目标：不改变候选语义，把 P2 `347ms/张` 的构成拆清，并压掉显性同步/分配/CPU 往返。

步骤：

```text
1. 新建分支：speed-optimization-p3a-profile-lowrisk
2. benchmark_single_image_fps.py 增加 --profile-stages。
3. engine.py 全链路打 timing。
4. torch.cuda.Event 计 GPU stage，perf_counter 计 CPU stage。
5. 增加 JSON 输出：runs/.../stage_profile.json。
6. 预分配 scale buffer。
7. 减少 .cpu() 和 synchronize。
8. 保持 proposals 完全一致。
9. tag：p3a-profile-lowrisk
```

验收：

```text
candidate no-save ≤ 330ms/张
proposal_count 与 P2 一致
top score delta < 1e-5 或仅浮点误差
pytest / ruff / git diff --check
```

### P3-B：backbone + patch embedding TensorRT FP16 hybrid

目标：把最大 compute 模块迁移到 TensorRT FP16，KNN/postprocess 保持 PyTorch，降低风险。

步骤：

```text
1. 新建分支：speed-optimization-p3b-trt-backbone
2. scripts/p2_export_onnx.py 扩展导出 steelad_embed_512 和 steelad_embed_768。
3. 新增 scripts/p3_build_trt_embedding_engine.py。
4. 新增 TensorRTEmbeddingBackend。
5. 新增 CompareEmbeddingBackend。
6. 固定 7 图跑 PyTorch vs TRT embedding/score/map/proposal 对比。
7. 不通过则自动 fallback PyTorch backend。
8. tag：p3b-trt-backbone-fp16
```

验收：

```text
embedding mean cosine ≥ 0.999
fused map p99 abs delta ≤ 0.03
固定 7 图 proposal_count delta ≤ 1
matched bbox IoU ≥ 0.95
candidate no-save 目标 180–260ms/张
key overlay 人工抽查通过
```

### P3-C：tile 策略 A/B 实验

目标：在不明显掉召回的情况下减少平均 tile 数。

步骤：

```text
1. 新建分支：speed-optimization-p3c-tile-ab
2. tiling.py 增加 strategy。
3. 实验 A0/A1/A2/A3/A4/A5/A6。
4. 每个策略跑 benchmark_fps + 固定 7 图 demo。
5. 输出 proposal diff、bbox diff、score diff、classifier diff。
6. 只把通过 key overlay 的策略纳入候选 profile。
7. tag：p3c-tile-ab-results
```

验收：

```text
高召回策略不能漏 key defect
proposal_count 可变，但不能丢关键暗斑/细划伤
candidate no-save 目标在 TRT backbone 基础上再降 15–35%
```

### P3-D：KNN/anomaly map fused path

目标：减少 similarity matrix 和 map rebuild 的内存流量。

步骤：

```text
1. 新建分支：speed-optimization-p3d-knn-map-fusion
2. knn.py 增加 stream_top1 backend。
3. anomaly_map.py 支持 GPU merge_on_gpu。
4. 可选评估 CUDA C++ extension；若本机 Build Tools/nvcc 不具备，先不做。
5. 输出 KNN memory/time profile。
6. tag：p3d-knn-map-fusion
```

验收：

```text
KNN+map stage 降低 10–25ms
proposal_count 与 P3-B 一致或 delta ≤ 1
score 分布无系统性漂移
```

### P3-E：后处理 GPU/C++ 化评估

目标：在 backbone/KNN 压低后，评估 CPU 后处理是否成为主瓶颈。

步骤：

```text
1. 新建分支：speed-optimization-p3e-postprocess-gpu
2. photometric/small_contrast torch 实现与 cv2 实现并行输出。
3. dark_blob trigger 机制。
4. connectedComponents 先保留 CPU，只做 ROI crop 限定。
5. 若 CPU 后处理仍 >40ms，再评估 C++ extension。
6. tag：p3e-postprocess-eval
```

验收：

```text
postprocess stage ≤ 30–40ms
dark_blob key case 不丢
proposal bbox 与 baseline 高 IoU
```

## 11. 验收标准

每个阶段必须跑：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1
```

固定 7 图 demo：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1
```

一致性检查至少包括：

```text
proposal_count 对比
score 分布对比：mean/std/p50/p90/p99/max
top score per image delta
bbox match：IoU、center distance、area ratio
empty/non-empty 对比
key overlay 人工抽查
classifier background/non-background 对比
top-1/top-3 对比
```

工程检查：

```powershell
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

新增每阶段报告：

```text
runs/<stage>/benchmark_fps.json
runs/<stage>/stage_profile.json
runs/<stage>/proposal_diff_vs_baseline.json
runs/<stage>/classifier_diff_vs_baseline.json
runs/<stage>/overlay_review/
```

P3-B 额外验收：

```text
embedding_compare.json
map_compare.json
trt_engine_metadata.json
fallback_test.json
```

P3-C 额外验收：

```text
tile_strategy_ab_summary.csv
per_strategy_key_overlay/
missed_candidate_report.jsonl
```

## 12. 预计收益

只做分类 TensorRT：固定 7 图分类可能从约 4.3s 降到 0.8–1.5s，总端到端能省约 0.4–0.5s/张。但 candidate no-save 仍是约 0.35s/张，固定 demo 候选仍约 0.75s/张，所以它不能解决候选瓶颈。

做 backbone TensorRT FP16：candidate no-save 从 `347ms/张` 保守可到 `180–260ms/张`。如果 wide_resnet50_2 backbone 占比很高，接近 180ms；如果 postprocess/KNN 比重更高，则接近 240–260ms。

做 tile 策略优化：在 TensorRT backbone 后，单尺度主扫 + 768 局部 refine 可能再降 15–35%。如果平均 tile 从 9 降到 6，理论 compute 约少三分之一；实际受 postprocess 固定成本影响，最终可能是 30–70ms 级收益。

做 KNN fusion：预计再省 10–25ms。memory sweep 已经证明 KNN 不再是几百毫秒级，因此不要期待 KNN fusion 带来翻倍收益。

做后处理 GPU/C++：如果 postprocess 现在占 50–70ms，优化后可能降到 20–40ms，收益约 20–40ms。它应放在 backbone TensorRT 后评估。

保持高召回前提下，现实目标：

```text
短期 P3-A：310–330 ms/张 candidate no-save
P3-B：180–260 ms/张 candidate no-save
P3-B + P3-C：120–220 ms/张 candidate no-save
P3-B + P3-C + P3-D/E：90–180 ms/张 candidate no-save
```

如果目标是 `>=300 FPS`，即 `≤3.33ms/张`，当前 PatchCore 架构不现实。原因不是 Python 细节，而是架构复杂度：多尺度 tile、wide_resnet50_2、数万 patch、memory bank nearest neighbor、异常图重建和后处理都远超 3ms 预算。即使用 TensorRT 和 fused KNN，保留高召回 PatchCore 主线也很难进入这个量级。这里不建议换 YOLO/RT-DETR，但必须承认当前 PatchCore-style 候选生成的物理计算上限。

## 13. 风险和回滚

只影响速度、不应影响语义的改动：

```text
stage profiling
减少 synchronize
buffer reuse
pinned memory / async copy
no-save 输出控制
CUDA graph，前提是输入与输出完全一致
```

可能影响候选召回的改动：

```text
TensorRT backbone FP16
tile stride/overlap 改动
单尺度主扫 + 局部 refine
photometric/small_contrast/dark_blob GPU 近似实现
KNN fused/custom kernel
memory bank compression
embedding 降维/PCA/PQ
```

必须重新标定阈值的改动：

```text
TensorRT backbone 输出导致 score 分布漂移
INT8 backbone
更小 backbone
embedding 降维
memory bank compression/default bank 变化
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

TensorRT backbone FP16 是否需要重建 memory bank：**不一定**。先用原 bank 比较 PyTorch vs TRT proposal。如果差异在验收阈值内，可不重建；如果 score/map/proposal 漂移明显，则用 TensorRT feature extractor 重建 bank，并重新标定。

TensorRT backbone INT8 是否一定需要重建 memory bank：**是**。INT8 改变特征空间，原 FP16/FP32 bank 不再是同一分布下的 normal reference。INT8 还需要更多 calibration tile，且必须回归关键样例。

Git 回滚建议：

```text
当前：
speed-optimization-p2
tag: p2-preflight-baseline
tag: p2-classifier-37class-switch

P3：
branch: speed-optimization-p3a-profile-lowrisk
tag: p3a-profile-lowrisk-pass

branch: speed-optimization-p3b-trt-backbone
tag: p3b-trt-embed-export
tag: p3b-trt-hybrid-pass
tag: p3b-trt-hybrid-rejected   # 若不通过也打 tag 留证据

branch: speed-optimization-p3c-tile-ab
tag: p3c-tile-ab-results

branch: speed-optimization-p3d-knn-map-fusion
tag: p3d-knn-fusion-pass

branch: speed-optimization-p3e-postprocess-gpu
tag: p3e-postprocess-eval
```

每个 tag 必须附带：

```text
benchmark_fps.json
stage_profile.json
proposal_diff_vs_previous.json
fixed7_demo_summary.json
overlay_review/
pytest/ruff/git diff --check 日志
```

最建议的下一步不是继续做 classifier PTQ，也不是继续压 memory bank，而是：

```text
P3-A：先拆精确 stage profile，确认 backbone/KNN/postprocess真实占比；
P3-B：立即做 512/768 两个 scale 的 backbone+embedding TensorRT FP16 hybrid；
P3-C：在 P3-B 稳定后，再做单尺度主扫 + 局部 768 refine 的 A/B。
```

这条路线保留当前 PatchCore-style 主线，也能最大概率把候选 no-save 从 `347ms/张` 推到 `180–260ms/张`，再通过 tile 策略和后处理工程优化逼近 `100–180ms/张`。当前要避免的方向是：继续无验证地压 memory bank，或者把分类 TensorRT 的纯 forward 成绩误认为候选生成已经被解决。

[1]: https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/?utm_source=chatgpt.com "Accelerating PyTorch with CUDA Graphs"
[2]: https://docs.nvidia.com/dl-cuda-graph/?utm_source=chatgpt.com "CUDA Graph Best Practice for PyTorch"
[3]: https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html?utm_source=chatgpt.com "Introduction to torch.compile"
[4]: https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html?utm_source=chatgpt.com "NVIDIA TensorRT Documentation"
[5]: https://pyimagesearch.com/2021/02/22/opencv-connected-component-labeling-and-analysis/?utm_source=chatgpt.com "OpenCV Connected Component Labeling and Analysis"
[6]: https://docs.nvidia.com/deeplearning/tensorrt/latest/api/migration/tensorrt-10x-to-11x-python-api-patterns.html?utm_source=chatgpt.com "Migrating from Weak Typing to Strong Typing"
[7]: https://github.com/nvidia/tensorrt?utm_source=chatgpt.com "NVIDIA® TensorRT™ is an SDK for high-performance ..."
