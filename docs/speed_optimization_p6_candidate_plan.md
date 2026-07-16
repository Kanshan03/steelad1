# SteelAD P6 候选生成专项加速实施计划

## 1. 文档定位

本计划基于 `docs/0716gpt.md`，承接 P4-D 已通过的 fast candidate 路径，专门推进候选生成速度优化。

本阶段只优化：

```text
图像读取
-> ROI
-> 双尺度 tiling
-> TensorRT FP16 backbone + embedding
-> memory bank KNN
-> anomaly map
-> photometric / small_contrast / dark_blob
-> threshold / connected components / NMS
-> proposal rows
-> proposals.jsonl
```

分类模块不属于 P6 性能优化范围。分类仅在回归验证中使用，用于判断候选变化是否造成 non-background candidate 丢失；分类耗时必须放在 candidate 计时窗口之外。

## 2. 总体结论

P6 必须从以下稳定点开始：

```text
base tag: p4d-fast-profile-validation-pass
base branch: speed-optimization-p4d-fast-profile-validation
stable profile: configs/profiles/fast_5070_candidate.yaml
```

不得从以下 rejected 实验继续开发：

```text
p4e-risk-interval-postprocess-rejected
p5b-pyd-trt-consistency-rejected
p5y-pyd-trt-b32-consistency-rejected
```

原因：P4-E 没有取得候选速度收益；P5 系列属于分类器实验，与 P6 候选专项无关。

P6 的执行顺序固定为：

```text
P6-A 统一真实 candidate 计时与 profiling
  -> P6-B TensorRT buffer、传输和同步优化
  -> P6-C 等价 KNN/map/aux kernel 融合
  -> P6-D CPU/GPU 连续流流水线
  -> P6-E 宽图与生产容量 benchmark
```

阶段间采用串行 pass tag 依赖。某阶段 rejected 时，下一阶段从最近一个 pass tag 创建，不继承 rejected 实现。

## 3. 当前基线

### 3.1 性能基线

硬件和环境：

```text
GPU: NVIDIA GeForce RTX 5070
Python: 3.10
PyTorch: 2.9.0+cu130
TensorRT: 11.1
OS: Windows
environment: C:\Users\kans\.conda\envs\steelad-trt
```

当前候选速度：

| 口径 | 当前结果 | 说明 |
| --- | ---: | --- |
| candidate no-save benchmark | `121.450 ms/张` | 模型常驻、同图预热，不含分类、JSON 落盘和 crop materialization |
| raw300 candidate p50 | `160.282 ms/张` | P4-D integrated validation 路径 |
| raw500 candidate p50 | `161.498 ms/张` | P4-D integrated validation 路径 |
| 当前串行真实吞吐 | 约 `6.2 FPS` | 按 `160~161 ms/张` 估算 |

`121 ms` 与 `160 ms` 不是相同调用边界。P6-A 必须先量化差异，不能在差异未解释前声称某个 kernel 是主瓶颈。

### 3.2 回归基线

| 数据集 | 图像数 | proposal baseline -> fast | non-background missed |
| --- | ---: | ---: | ---: |
| key set | 7 | `446 -> 446` | `0` |
| raw300 | 300 | `18405 -> 18405` | `0` |
| raw500 | 500 | `30879 -> 30879` | `0` |
| normal_val | 27 | proposal delta `0` | 无系统性变化 |
| wide_large | 50 | `1152 -> 1152` | `0` |

额外基线：

```text
主候选 bbox min IoU = 1.0
fallback_count = 0
degraded_fast_path = false
profile_invalid_for_speed = false
```

`synthetic_val` 中 P4-D 已记录 1 个低置信非主候选变化。该样本继续进入 watchlist，不得删除记录，也不得把它扩大解释为真实召回已通过。

## 4. 约束与非目标

### 4.1 必须遵守

- 保留 PatchCore-style candidate generation、原始 `5913` memory bank 和双尺度 full tile 策略。
- 保留 photometric、small_contrast、dark_blob。
- 不通过减少 proposal、提高阈值、限制 top-N 换取速度。
- 不修改 `configs/default.yaml`。
- 不修改 `configs/classifier.yaml`、`ImageClassifier/` 或分类 JSONL schema。
- 不重建 memory bank，不改变 embedding、距离度量或 anomaly score 定义。
- 每个新 backend 都必须有显式配置、fallback 和 actual backend 元数据。
- 任何 fallback run 不得计入 fast 性能。
- 每个阶段必须写独立日志到 `docs/speed_optimization_logs/`。
- 每个阶段必须提交 commit 并打 pass 或 rejected tag。

### 4.2 本阶段不做

- YOLO、RT-DETR 或其他监督检测器。
- only-512、only-768、stride/overlap sweep、局部 768 refine。
- memory bank 压缩、embedding 降维、backbone INT8。
- approximate quantile 直接进入默认路径。
- GPU connected components 先行重写。
- 分类器 PyTorch、ONNX、TensorRT 或 `.pyd` 优化。
- 画框、heatmap、mask、crop JPG、overlay 落盘优化。

## 5. 统一性能口径

P6-A 后所有阶段必须同时报告以下口径，不能只报告一个 `candidate_ms`：

### 5.1 `candidate_kernel_ms`

```text
已在内存中的灰度数组
-> ROI / tiling
-> GPU candidate core
-> CPU proposal objects
```

不包含图像文件读取、crop 像素生成、分类、JSON 写入和图片输出。

### 5.2 `candidate_online_ms`

```text
image_path
-> 读图
-> 完整候选生成
-> proposal rows
-> JSON serialization 到内存 buffer
```

不包含 crop 像素生成、分类和磁盘 flush。

### 5.3 `candidate_commit_ms`

```text
candidate_online
+ proposals.jsonl buffered write / flush
```

### 5.4 `candidate_stream_fps`

固定输入列表、模型常驻、预热后连续处理的 sustained throughput。必须单独报告单图 latency，不得用流水线 FPS 反推单图 latency。

### 5.5 分类回归口径

分类 crop 必须在 candidate 计时结束后 materialize。分类结果只用于：

```text
non-background missed
background/non-background match
关键候选是否消失
```

分类时间不进入任何 P6 candidate 性能结果。

## 6. 阶段依赖和质量门

```text
p4d-fast-profile-validation-pass
  -> p6a-unified-candidate-profile-pass
  -> p6a-candidate-plan-ready（只增加 P6 来源材料和计划文档）
  -> p6b-trt-buffer-sync-pass
  -> p6c-exact-kernel-fusion-pass（若 rejected，则继续使用 P6-B pass）
  -> p6d-candidate-pipeline-pass（若 rejected，则继续使用最近 pass）
  -> p6e-wide-production-benchmark-complete
```

每阶段进入下一阶段前必须满足：

- 工作区中没有本阶段未提交改动；用户已有无关未跟踪文件保持不动。
- 日志、benchmark JSON、proposal diff、fallback metadata 已生成。
- pass/rejected 判定与 tag 一致。
- rejected 实验不得合入稳定 profile。

## 7. P6-A：统一真实 Candidate Profile

### 7.1 阶段定位

P6-A 是测量和边界治理阶段，不以算法提速为目标。它必须解释 `121 ms` benchmark 与 `160 ms` integrated path 的差异，并建立后续阶段唯一认可的性能口径。

### 7.2 Git

```text
base: p4d-fast-profile-validation-pass
branch: speed-optimization-p6a-unified-candidate-profile
commit: perf(p6a): 统一候选计时边界
pass tag: p6a-unified-candidate-profile-pass
rejected tag: p6a-unified-candidate-profile-rejected
```

### 7.3 Goal

拆分 candidate core、proposal finalize、crop materialization、JSON serialization 和 commit；用统一调用边界、CUDA Event、NVTX 和可选 Nsight Systems 量化真实耗时，解释 `121 ms -> 160 ms` 差异的至少 90%，且 profiling 关闭时不改变候选输出、不引入明显性能回退。

### 7.4 主要修改点

```text
src/steelad/infer/engine.py
src/steelad/utils/profiling.py
scripts/benchmark_single_image_fps.py
scripts/p4_validate_fast_profile.py
scripts/demo_batch_images.py
```

建议新增：

```text
scripts/p6a_profile_candidate_boundaries.py
scripts/p6a_compare_timing_modes.py
scripts/p6a_capture_nsight.ps1
```

### 7.5 实施任务

1. 将 `infer_one_image()` 的时间边界拆为：

   ```text
   read_decode
   roi_tiling
   candidate_gpu_core
   proposal_finalize
   materialize_crop_images
   serialize_json
   commit_json
   ```

2. 增加 `candidate_kernel_ms`、`candidate_online_ms`、`candidate_commit_ms`。
3. candidate-only 验证不创建 `crop_images`；需要分类回归时，在候选计时结束后再生成 crop。
4. GPU stage 使用 CUDA Event；CPU stage 使用 `perf_counter_ns()`。
5. profiling 开关关闭时不创建 stage 字典、NVTX 文本或额外同步。
6. benchmark 增加同图热缓存和多图真实读取两种模式。
7. 记录图片尺寸、ROI 宽度、tile 数、proposal 数，分析它们与耗时的相关性。
8. 如果本机有 `nsys`，抓取 20~50 张 timeline；若未安装，记录 preflight 结果，不阻塞基础阶段。
9. 输出 CPU/GPU 利用率和 peak VRAM；采样工具开销单独报告。

### 7.6 产物

```text
runs/p6a_unified_candidate_profile/boundary_profile.json
runs/p6a_unified_candidate_profile/per_image_timing.csv
runs/p6a_unified_candidate_profile/timing_gap_decomposition.json
runs/p6a_unified_candidate_profile/proposal_diff_vs_p4d.json
runs/p6a_unified_candidate_profile/fallback_summary.json
runs/p6a_unified_candidate_profile/nsight/（工具可用时）
docs/speed_optimization_logs/YYYYMMDD_p6a_unified_candidate_profile.md
```

### 7.7 验收

```text
key set proposals = 446
raw300 proposals = 18405
raw500 proposals = 30879
non-background missed = 0
主候选 bbox min IoU = 1.0
fallback_count = 0
121ms -> 160ms 差异解释率 >= 90%
未解释时间必须单独输出 unexplained_ms
profiling=false 相对 P4-D 性能回退 <= 3%
```

注意：把 crop materialization 移出 candidate 口径属于测量边界修正，不是端到端算法提速，日志必须明确区分。

### 7.8 Rejected 条件

- instrumentation 导致 proposal、bbox 或 score 变化。
- profiling 关闭后仍有超过 3% 的性能回退。
- 无法区分 crop、JSON、profiling 与 candidate core。
- 只用同一张热缓存图片解释 integrated path。

### 7.9 回滚

关闭新 profiling flags 后必须恢复 P4-D 行为；无法做到时直接回滚至 `p4d-fast-profile-validation-pass`。

### 7.10 可直接使用的 Goal 提示词

```text
/goal 从 tag p4d-fast-profile-validation-pass 创建分支 speed-optimization-p6a-unified-candidate-profile，严格按照 docs/speed_optimization_p6_candidate_plan.md 的 P6-A 执行。只统一候选计时边界和 profiling，不优化分类、不改变候选语义、不修改 configs/default.yaml。拆分 candidate kernel/online/commit、crop materialization 和 JSON 时间，使用 CUDA Event/NVTX，并在 nsys 可用时抓取 timeline。必须解释 121ms 与 160ms 差异的至少 90%，保持 key/raw300/raw500 proposal 数、bbox、score、non-background missed 和 fallback 与 P4-D 基线一致。运行 pytest、ruff、git diff --check，写日志 docs/speed_optimization_logs/YYYYMMDD_p6a_unified_candidate_profile.md，提交 perf(p6a): 统一候选计时边界，并根据结果打 pass 或 rejected tag。
```

## 8. P6-B：TensorRT Buffer、传输与同步优化

### 8.1 阶段定位

P6-B 只做理论上不改变数学结果的内存与调度优化。必须从 P6-A 的真实 profile 证据选择修改点，不能一次开启所有选项后无法归因。

### 8.2 Git

```text
base: p6a-candidate-plan-ready
branch: speed-optimization-p6b-trt-buffer-sync
commit: perf(p6b): 复用 TensorRT 缓冲并减少同步
pass tag: p6b-trt-buffer-sync-pass
rejected tag: p6b-trt-buffer-sync-rejected
```

### 8.3 Goal

在候选输出完全一致的前提下，消除 TensorRT 输入输出重复分配、重复 shape/binding 设置、FP32 到 FP16 的额外 device 转换和不必要同步，使 `candidate_online_ms` p50 至少改善 `5 ms` 或 `5%`，且 peak VRAM 增长不超过 10%。

### 8.4 主要修改点

```text
src/steelad/infer/engine.py
src/steelad/models/embedding_backend.py
tests/test_embedding_backend.py
tests/test_runtime_defaults.py
```

建议新增：

```text
configs/profiles/p6b_5070_candidate.yaml
scripts/p6b_compare_trt_buffer_sync.py
scripts/p6b_sweep_copy_streams.py
```

实验配置不得覆盖稳定 profile，建议开关：

```yaml
runtime:
  trt_reuse_io_buffers: true
  trt_skip_shape_if_unchanged: true
  trt_bind_addresses_once: true
  tile_device_dtype: "float16"
  async_h2d: true
  copy_stream: false
  cuda_graph: false
```

### 8.5 实施顺序

1. `_TensorRTSession` 缓存固定 shape 的 output buffer。
2. shape 不变时跳过重复 `set_input_shape()` 和 output shape 查询。
3. input/output pointer 不变时复用 tensor address binding。
4. tile device buffer 改为直接 FP16，验证与原转换结果逐元素一致或处于已有 FP16 容差内。
5. 清点所有 `.contiguous()`、`.to(dtype)`、`.cpu()` 和显式 synchronize。
6. 单独 A/B `async_h2d`，再单独 A/B copy stream；禁止将两者混在一个不可归因实验中。
7. 只有在 pointer、shape、workspace 固定后才评估 CUDA Graph；CUDA Graph 不作为 P6-B pass 的必要条件。
8. 每个开关记录独立收益、输出一致性和显存变化。

### 8.6 产物

```text
runs/p6b_trt_buffer_sync/ablation_summary.csv
runs/p6b_trt_buffer_sync/timing_summary.json
runs/p6b_trt_buffer_sync/proposal_diff_vs_p6a.json
runs/p6b_trt_buffer_sync/bbox_diff_vs_p6a.json
runs/p6b_trt_buffer_sync/score_diff_vs_p6a.json
runs/p6b_trt_buffer_sync/fallback_summary.json
docs/speed_optimization_logs/YYYYMMDD_p6b_trt_buffer_sync.md
```

### 8.7 验收

```text
proposal count exact
主候选 bbox min IoU = 1.0
non-background missed = 0
fallback_count = 0
candidate_online p50 改善 >= 5ms 或 >= 5%
p90/p99 不得系统性恶化
peak VRAM 增长 <= 10%
```

### 8.8 Rejected 条件

- 任何确定性的 proposal 或 bbox 变化。
- 收益小于 3%，且增加了长期维护复杂度。
- 出现 TensorRT shape、binding、pointer 生命周期错误。
- fallback_count 大于 0。
- CUDA Graph 只能在单一图片上工作，无法覆盖真实 tile batch shape。

### 8.9 回滚

所有开关关闭后回到 P6-A backend；pass 配置仍独立于 `fast_5070_candidate.yaml`，待 P6-E 完成后再决定是否固化。

### 8.10 可直接使用的 Goal 提示词

```text
/goal 从 tag p6a-candidate-plan-ready 创建分支 speed-optimization-p6b-trt-buffer-sync，严格按照 docs/speed_optimization_p6_candidate_plan.md 的 P6-B 执行。只优化 TensorRT feature backend 的 I/O buffer、shape/binding、FP16 device buffer、H2D 和同步，不改 tile、memory bank、阈值、候选语义、分类或 configs/default.yaml。每项优化单独 A/B 并记录收益，保持 key/raw300/raw500 proposal、bbox、score、non-background missed 完全一致，fallback_count=0。candidate_online p50 至少改善 5ms 或 5%，peak VRAM 增长不超过 10%；不达标按 rejected 记录。运行完整验证，写阶段日志，提交 perf(p6b): 复用 TensorRT 缓冲并减少同步，并打 pass 或 rejected tag。
```

## 9. P6-C：等价 KNN、Map 与 Aux Kernel 融合

### 9.1 阶段定位

P6-C 是中风险阶段，按 C1、C2、C3 三道门推进。先完成低风险 shared GPU aux，再决定是否引入 Triton/CUDA kernel。不得因工具链不可用而强装或破坏稳定环境。

### 9.2 Git

```text
base: p6b-trt-buffer-sync-pass
branch: speed-optimization-p6c-exact-kernel-fusion
commit: perf(p6c): 融合等价辅助图与异常图内核
pass tag: p6c-exact-kernel-fusion-pass
rejected tag: p6c-exact-kernel-fusion-rejected
```

### 9.3 Goal

在不改变数学语义、不重新标定阈值的前提下，共享 gray ROI GPU tensor、让 auxiliary maps 保持在 GPU、缓存 Gaussian/reflect workspace，并仅在 profiling 证明有必要时实现 exact ellipse morphology 或进一步 KNN/map fusion，使 `candidate_online_ms` p50 改善至少 `8 ms`，所有关键候选保持一致。

### 9.4 主要修改点

```text
src/steelad/infer/engine.py
src/steelad/patchcore/anomaly_map.py
src/steelad/patchcore/knn.py
src/steelad/kernels/ellipse_morph.py       # 仅 C2 需要时新增
src/steelad/kernels/map_merge.py           # 仅 profile 证明需要时新增
tests/test_anomaly_map_equivalence.py
tests/test_knn_equivalence.py
```

建议新增：

```text
configs/profiles/p6c_5070_candidate.yaml
scripts/p6c_compare_kernel_fusion.py
scripts/p6c_preflight_kernel_toolchain.py
```

### 9.5 C1：低风险 Shared Aux

1. 每图只创建一次 `gray_roi_gpu`。
2. photometric、small_contrast、dark_blob 共享该 tensor。
3. photo/small map 保持 GPU tensor，融合结束后只进行必要的一次 D2H。
4. 缓存 Gaussian kernel、reflect indices、ellipse offsets 和可复用 workspace。
5. 去除重复 dtype、device 和 contiguous 转换。

C1 可以独立 pass；若收益达到阶段目标，不强制进入 C2/C3。

### 9.6 C2：Exact Ellipse Morphology

仅在 P6-A/C1 profile 显示 small_contrast morphology 仍是显著瓶颈时执行：

1. 检查 Windows、CUDA 13.0、Python 3.10 下 Triton 或 CUDA extension 工具链。
2. 工具链不可用时写明结果并保留 torch reference，不强行更换环境。
3. 实现与当前 ellipse mask、padding、erode/dilate 顺序完全一致的 kernel。
4. 用随机图、边界图、实际 ROI 对比中间 map 和最终 proposal。
5. kernel 必须有 `torch_reference` fallback。

### 9.7 C3：可选 KNN/Map Fusion

仅在 P6-A 最新 profile 中 KNN 仍稳定超过 `20 ms` 或 map merge 仍有明确收益上限时执行：

1. sweep query/memory block，先寻找配置收益。
2. workspace reuse，减少 similarity 临时 tensor。
3. 评估 direct tile scatter-max，避免完整中间 tile map。
4. fused top-1 kernel 作为最后选项，不改变距离公式和 reduction 语义。

### 9.8 数值一致性

中间 map 参考门槛：

```text
mean abs delta <= 1e-6
p99 abs delta <= 1e-5
max delta 必须定位和解释
```

最终输出门槛高于中间 map 门槛：proposal 必须 exact；若仅有浮点边界差异，必须逐例人工审阅并满足全局 non-background missed `0`，不得通过改阈值修复。

### 9.9 产物

```text
runs/p6c_exact_kernel_fusion/preflight.json
runs/p6c_exact_kernel_fusion/ablation_summary.csv
runs/p6c_exact_kernel_fusion/map_equivalence.json
runs/p6c_exact_kernel_fusion/proposal_diff_vs_p6b.json
runs/p6c_exact_kernel_fusion/classifier_regression.json
runs/p6c_exact_kernel_fusion/overlay_review/
docs/speed_optimization_logs/YYYYMMDD_p6c_exact_kernel_fusion.md
```

### 9.10 验收

```text
key/raw300/raw500 proposal count exact
主候选 bbox min IoU = 1.0
non-background missed = 0
fallback_count = 0
candidate_online p50 改善 >= 8ms
p90/p99 不得系统性恶化
无需修改阈值或 memory bank
```

### 9.11 Rejected 条件

- Triton/CUDA 工具链在当前正式环境不稳定。
- 需要改阈值、tile、memory bank 才能恢复一致性。
- 关键候选消失或 non-background missed 大于 0。
- 收益小于 5ms 且引入高维护成本。
- kernel 仅在单一尺寸或单一图片正确。

### 9.12 回滚

```text
shared_gray_roi_tensor=false
aux_keep_on_gpu=false
morph_backend=torch_reference
direct_tile_scatter_max=false
knn workspace/fused backend关闭
```

若整个 P6-C rejected，P6-D 从 `p6b-trt-buffer-sync-pass` 创建。

### 9.13 可直接使用的 Goal 提示词

```text
/goal 从 tag p6b-trt-buffer-sync-pass 创建分支 speed-optimization-p6c-exact-kernel-fusion，严格按照 docs/speed_optimization_p6_candidate_plan.md 的 P6-C 执行。先做 C1 shared gray ROI 与 aux maps GPU 常驻、Gaussian/reflect/workspace 缓存；只有 profiling 证明 morphology 或 KNN/map 仍是瓶颈时才进入 C2/C3。不得改变数学语义、阈值、tile、memory bank 或分类，不得强行破坏当前 Windows CUDA 环境安装 kernel 工具链。要求 key/raw300/raw500 proposal exact、bbox和score一致、non-background missed=0、fallback_count=0，candidate_online p50 改善至少 8ms；收益或一致性不达标则保留日志并打 rejected tag。运行完整验证，提交 perf(p6c): 融合等价辅助图与异常图内核。
```

## 10. P6-D：CPU/GPU Candidate 连续流流水线

### 10.1 阶段定位

P6-D 主要提高连续钢带图 sustained throughput，不承诺等比例降低单图 latency。任何结果必须同时报告 latency 和 throughput。

### 10.2 Git

```text
base: p6c-exact-kernel-fusion-pass
fallback base: p6b-trt-buffer-sync-pass（P6-C rejected 时）
branch: speed-optimization-p6d-candidate-pipeline
commit: perf(p6d): 流水化候选 CPU 与 GPU 阶段
pass tag: p6d-candidate-pipeline-pass
rejected tag: p6d-candidate-pipeline-rejected
```

### 10.3 Goal

把读取/解码/ROI、GPU candidate core、CPU proposal finalize 和 JSON writer 组织成有界流水线，在逐图输出完全一致、顺序稳定、无内存增长的前提下，使 raw500 稳态吞吐提升至少 20% 或达到 `8 FPS`，同时 p99 单图 latency 恶化不超过 20%。

### 10.4 主要修改点

```text
src/steelad/infer/pipeline.py
src/steelad/infer/engine.py
src/steelad/data/image_io.py
src/steelad/data/roi.py
scripts/demo_candidate_stream.py
tests/test_candidate_pipeline.py
```

建议新增：

```text
configs/profiles/p6d_5070_candidate_stream.yaml
scripts/p6d_benchmark_candidate_stream.py
```

建议初始配置：

```yaml
pipeline:
  enabled: true
  queue_depth: 2
  reader_workers: 2
  cpu_finalize_workers: 1
  writer_thread: true
  microbatch_images: 1
  async_h2d: true
  overlap_cpu_finalize: true
```

### 10.5 实施任务

1. 明确数据所有权，GPU buffer 在 CUDA Event 完成前不得复用。
2. Reader 线程执行文件读取、解码和可并行的 ROI 准备。
3. 使用双缓冲 pinned memory，queue 必须有上限。
4. GPU 主线程保持单一 engine/context 所有权，避免不安全的跨线程 TensorRT 调用。
5. CPU connected components/NMS/finalize 与下一图 GPU core 重叠。
6. JSON writer 保持输入图顺序，异常时可安全停止并输出已完成范围。
7. sweep queue depth `1/2/4`、reader workers `1/2/4`。
8. `microbatch_images=2` 只作为最后实验，必须验证显存和 p99。
9. 连续运行至少 1000 张检查内存、句柄、线程和输出顺序。

### 10.6 产物

```text
runs/p6d_candidate_pipeline/throughput_summary.json
runs/p6d_candidate_pipeline/per_image_latency.csv
runs/p6d_candidate_pipeline/queue_metrics.json
runs/p6d_candidate_pipeline/resource_metrics.json
runs/p6d_candidate_pipeline/proposal_diff_vs_sequential.json
runs/p6d_candidate_pipeline/fallback_summary.json
docs/speed_optimization_logs/YYYYMMDD_p6d_candidate_pipeline.md
```

### 10.7 验收

```text
raw500 proposals = 30879
逐图 proposal rows 与 sequential baseline 一致
输出顺序一致
non-background missed = 0
fallback_count = 0
steady-state throughput 提升 >= 20% 或 >= 8 FPS
p99 latency 恶化 <= 20%
1000张连续运行无内存持续增长、死锁或句柄泄漏
```

### 10.8 Rejected 条件

- 吞吐提升小于 10%。
- GPU 竞争导致 candidate core 明显变慢。
- p99 latency 恶化超过 20%。
- 输出乱序、缺行、重复或 manifest 不稳定。
- 队列无界、内存持续增长、线程无法干净退出。

### 10.9 回滚

`pipeline.enabled=false` 时走原 sequential `infer_one_image`；P6-D 不替换稳定 wrapper，直到 P6-E 容量验证完成。

### 10.10 可直接使用的 Goal 提示词

```text
/goal 从最近一个通过的 P6-C 或 P6-B tag 创建分支 speed-optimization-p6d-candidate-pipeline，严格按照 docs/speed_optimization_p6_candidate_plan.md 的 P6-D 执行。只优化候选连续流吞吐，不优化分类、不删候选、不修改阈值、tile、memory bank 或 configs/default.yaml。建立有界 reader/ROI、GPU core、CPU finalize、JSON writer 流水线，保持 TensorRT engine 单线程所有权和逐图输出顺序。要求 raw500 proposal rows 与 sequential 完全一致、non-background missed=0、fallback_count=0，稳态吞吐提升至少20%或达到8 FPS，p99恶化不超过20%，1000张运行无内存增长或死锁。完整记录 latency与throughput，提交 perf(p6d): 流水化候选 CPU 与 GPU 阶段，并打 pass 或 rejected tag。
```

## 11. P6-E：宽图与生产容量 Benchmark

### 11.1 阶段定位

P6-E 原则上不改候选算法。它验证最新 accepted 路径在不同宽度和持续运行下的性能、显存与稳定性，为现场图像尺寸和硬件容量提供依据。

### 11.2 Git

```text
base: p6d-candidate-pipeline-pass
fallback base: 最近一个 accepted P6 tag
branch: speed-optimization-p6e-wide-production-benchmark
commit: bench(p6e): 增加宽图与生产流性能验证
tag: p6e-wide-production-benchmark-complete
```

### 11.3 Goal

在不修改候选算法的前提下，建立真实 `2048/4096/8192 x 512` 图像的 latency、吞吐、tile 数、GPU/CPU 利用率和显存曲线，验证至少 1000 张连续运行稳定性，并给出不同生产宽度下的容量建议和可汇报速度口径。

### 11.4 主要修改点

```text
scripts/p6e_benchmark_wide_images.py
scripts/p6e_benchmark_production_stream.py
docs/fast_profile_deployment_guide.md
```

建议输出目录：

```text
runs/p6e_wide_production/
```

### 11.5 数据要求

- `2048x512` 使用现有 raw 分层集。
- `4096x512`、`8192x512` 优先使用真实生产图。
- 如果真实宽图不足，可用拼接图做纯性能与稳定性测试，但必须标记 `synthetic_width=true`。
- 拼接图不得用于宣称真实宽图召回验证通过。
- 真实宽图必须检查 tile seam、ROI 边缘和 proposal 坐标。

当前 full dual-scale tile 数理论值：

| ROI 宽度 | 512 tiles | 768 tiles | 总数 |
| ---: | ---: | ---: | ---: |
| 2048 | 5 | 4 | 9 |
| 4096 | 11 | 8 | 19 |
| 8192 | 21 | 16 | 37 |

### 11.6 必须输出

```text
image width / ROI width
tile_count_512 / tile_count_768
candidate_kernel p50/p90/p99
candidate_online p50/p90/p99
candidate_commit p50/p90/p99
sequential FPS / stream FPS
GPU utilization avg/p90
CPU utilization avg/p90
peak VRAM
fallback_count
proposal_count
non-background missed（有真实回归依据时）
```

### 11.7 产物

```text
runs/p6e_wide_production/width_summary.csv
runs/p6e_wide_production/latency_summary.json
runs/p6e_wide_production/throughput_summary.json
runs/p6e_wide_production/resource_summary.json
runs/p6e_wide_production/stability_1000_summary.json
runs/p6e_wide_production/overlay_review/
docs/speed_optimization_logs/YYYYMMDD_p6e_wide_production_benchmark.md
```

### 11.8 验收

```text
fallback_count = 0
与 sequential baseline 输出一致
真实宽图无 seam 引入的系统性候选变化
耗时与 tile/pixel 数关系可解释
VRAM 不随处理图片数量持续增长
至少 1000 张连续运行无崩溃、死锁或资源泄漏
```

### 11.9 Rejected / 不完整条件

- 只使用拼接图却宣称真实宽图召回通过。
- 宽图 seam 产生未解释的候选变化。
- VRAM、内存或句柄随图片数持续增长。
- p99 极端不稳定且无法定位。
- 结果缺少 width、tile count 或 fallback 元数据。

P6-E 是 benchmark 阶段，若真实宽图数据不足，状态应记录为 `partial`，不能伪造 pass。

### 11.10 回滚

不涉及算法默认切换。出现问题时继续使用最近 accepted P6 profile 和 P4-D stable profile。

### 11.11 可直接使用的 Goal 提示词

```text
/goal 从最近一个 accepted P6 tag 创建分支 speed-optimization-p6e-wide-production-benchmark，严格按照 docs/speed_optimization_p6_candidate_plan.md 的 P6-E 执行。不修改候选算法和分类，建立2048/4096/8192x512真实图优先的宽图与生产流 benchmark，分别报告 candidate kernel/online/commit latency、sequential/stream FPS、tile数、GPU/CPU利用率、peak VRAM和fallback。真实宽图不足时允许拼接图仅用于性能测试并标记 synthetic_width=true，不得宣称召回通过。至少连续运行1000张验证无内存增长、死锁或输出异常，更新部署文档，提交 bench(p6e): 增加宽图与生产流性能验证，并打 complete tag；数据不足则明确记录 partial。
```

## 12. 每阶段统一验证

### 12.1 必跑命令

使用正式环境：

```powershell
$env:PYTHONPATH = "src"
$python = "C:\Users\kans\.conda\envs\steelad-trt\python.exe"
```

每个有代码改动的阶段至少运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1

& $python scripts/p4_validate_fast_profile.py `
  --image-list runs/validation_sets/key_set.txt `
  --out-dir runs/<stage>/key_set `
  --classify

& $python scripts/p4_validate_fast_profile.py `
  --image-list runs/validation_sets/raw_stratified_300.txt `
  --out-dir runs/<stage>/raw300 `
  --classify

& $python scripts/p4_validate_fast_profile.py `
  --image-list runs/validation_sets/raw_stratified_500.txt `
  --out-dir runs/<stage>/raw500 `
  --classify

& $python -m pytest -q --basetemp runs/pytest_tmp
& $python -m ruff check src scripts tests
git diff --check
```

分类回归必须在 candidate 计时结束后执行。`--classify` 如果仍会污染 candidate 计时，P6-A 必须先修正后才能继续。

### 12.2 每阶段输出

```text
benchmark_fps.json
stage_profile.json 或统一 timing JSON
proposal_diff_vs_baseline.json
bbox_diff_vs_baseline.json
score_diff_vs_baseline.json
classifier_diff_vs_baseline.json
fallback_summary.json
overlay_review/
对应阶段 Markdown 日志
```

### 12.3 性能判定方法

- 先预热 engine 和 CUDA allocator。
- 速度对比使用同一图片列表、同一运行环境、同一电源/GPU状态。
- 报告 p50/p90/p99，不只报告 mean。
- 至少记录图片数、ROI width、tile count 和 proposal count。
- 小于 3% 的差异默认视为噪声，除非多轮可重复。
- 任何 fallback、profiling sync 或资源采样 run 不得混入正式 fast 数字。

## 13. 全局 Pass / Rejected 标准

### 13.1 Pass 必须满足

```text
key set proposals = 446
raw300 proposals = 18405
raw500 proposals = 30879
key/raw300/raw500 non-background missed = 0
normal_val proposal delta = 0
wide_large proposal delta = 0
主候选 bbox min IoU = 1.0
score分布无系统漂移
fallback_count = 0
degraded_fast_path = false
profile_invalid_for_speed = false
```

阶段有不同的最低性能收益时，还必须达到对应阶段门槛。

### 13.2 全局 Rejected 条件

- 通过减少候选数、提高阈值或关闭辅助图取得速度。
- key defect 消失或 non-background missed 大于 0。
- 需要重新标定阈值才能通过。
- 需要重建 memory bank 才能通过。
- fallback 后仍汇报 fast 速度。
- 只给最终耗时，无法解释收益来自哪个阶段。
- 只在同一张热缓存图片上有效。
- 为安装实验 kernel 破坏稳定 `steelad-trt` 环境。

## 14. 预期收益与决策门

### 14.1 单图 candidate latency

| 阶段 | 保守预期 | 说明 |
| --- | ---: | --- |
| 当前 P4-D integrated | `160~162 ms` | 包含验证路径额外开销 |
| P6-A 统一 candidate-only | `130~145 ms` | 主要是口径澄清，不等同端到端计算减少 |
| P6-B buffer/sync | `120~138 ms` | 预计真实计算减少 `5~15 ms` |
| P6-C exact fusion | `105~125 ms` | 预计再减少 `12~25 ms`，取决于工具链和等价性 |
| challenge | `95~110 ms` | 不承诺，需要多个优化同时成功 |

### 14.2 连续流吞吐

```text
当前：约 6.2 FPS
P6-D 第一目标：>= 8 FPS
P6-D 挑战目标：>= 10 FPS
```

`10 FPS` 不等于单图 latency 必须低于 `100 ms`；流水线可以通过阶段重叠提高吞吐。

### 14.3 阶段决策门

- P6-A 未解释计时边界前，不进入复杂 kernel 开发。
- P6-B 小于 3% 且不可重复时 rejected。
- P6-C 的 C1 成功后可停止，不为追求数字强制实现 Triton/CUDA。
- P6-C 如果需要改阈值或出现 non-background missed，直接 rejected。
- P6-D 只提升 throughput 时可以 pass，但必须明确单图 latency 未改善。
- P6-E 数据不足时标记 partial，不虚构真实宽图结论。

## 15. 日志模板

每阶段日志至少包含：

```text
日期
branch / base tag / commit / result tag
环境版本和 GPU
本阶段 Goal
修改文件和配置
未修改范围
baseline 与 candidate 命令
计时口径
性能 p50/p90/p99/FPS
stage profile
proposal/bbox/score diff
non-background missed
fallback/degraded/profile_invalid 状态
资源占用
测试/ruff/diff-check
人工 overlay 检查
Pass/Rejected/Partial 决策
残余风险
回滚方法
Goal 用时
```

## 16. 最终交付标准

P6 完成不以所有挑战目标都达成为前提。最终交付必须做到：

1. 有统一、不会被 crop/classifier 污染的 candidate 性能口径。
2. 至少一个可复现的低风险候选计算优化进入 accepted profile。
3. 连续流 throughput 与单图 latency 被分开测量和汇报。
4. 2048/4096/8192 宽度容量曲线有真实数据或明确的 partial 标记。
5. 所有实验都有日志、Git tag、fallback 和回滚点。
6. 稳定入口始终可回到 `p4d-fast-profile-validation-pass`。
