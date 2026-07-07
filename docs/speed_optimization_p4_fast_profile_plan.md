# SteelAD P4 Fast Candidate Profile 实施计划

## 1. 背景与结论

本计划基于 `docs/0707gpt_2.md`，承接当前分支 `speed-optimization-p3e-postprocess-gpu` 的 P0 到 P3-E 优化结果。P3-E 已经把候选 no-save benchmark 推到 `120.459 ms/张`，固定 7 图验证为 `446 -> 446`，bbox IoU `1.0`，classifier top-1/top-3/background `100%`，非背景 missed `0`。这说明 P3-E 快路径已经具备候选上线 profile 的技术基础。

但当前快路径仍只在固定 7 图和单图 benchmark 上验证过，不能直接替换默认配置。因此 P4 的核心目标不是继续盲目追单图速度，而是把 P3-E 快路径固化为显式启用的 fast profile，并补齐 fallback 可观测性、扩样验证和回滚策略。

结论：

- 新增 `configs/profiles/fast_5070_candidate.yaml` 作为候选上线高性能 profile。
- 新增 `configs/profiles/fast_5070_review.yaml` 作为抽查和展示 profile。
- 不替换 `configs/default.yaml` 的保守默认路径。
- 不启用 P3-C tile A/B 结果作为默认策略。
- 不压缩 memory bank 作为默认提速路线。
- 不启用 backbone INT8。
- 不切换 YOLO、RT-DETR 或其他监督式检测器。

当前速度基线：

| 阶段 | candidate no-save | 固定 7 图候选 | 说明 |
| --- | ---: | ---: | --- |
| P2 | `347.598 ms/张` | `445 proposals` | TensorRT/ONNX 前置和 memory bank sweep，无结构性候选突破 |
| P3-A | `320.439 ms/张` | `445 proposals` | stage profiling 和低风险优化 |
| P3-B | `279.999 ms/张` | `446 proposals` | TensorRT FP16 feature backend，delta `+1` |
| P3-D | `209.324 ms/张` | `446 proposals` | FP16 stream top-1 KNN + GPU fused anomaly map |
| P3-E | `120.459 ms/张` | `446 proposals` | torch aux/dark_blob + vectorized NMS，固定集一致 |

P4 目标：

```text
P4-A: fast profile 固化，复现 P3-E 120~140 ms/张
P4-B: fallback 和 backend actual 元数据可观测
P4-C: baseline vs fast profile 自动验证脚本
P4-D: 300~500 张 raw + normal/synthetic + 宽图扩样验证
P4-E: 在验证通过后，研究 safe risk intervals，把候选 no-save 挑战到 80~100 ms/张
```

## 2. 约束和非目标

必须遵守：

- 保留 PatchCore-style candidate generation + memory bank KNN + crop classifier。
- 优先保证候选召回，不用减少候选数换速度。
- 保持 `tiling.strategy=full_dual_scale` 作为 fast profile 默认策略。
- 保持原始 `5913` memory bank 作为 fast profile 默认。
- 保持 37 类分类模型：`ImageClassifier/maxvit_tiny_tf_224.pt` 和 `ImageClassifier/maxvit_tiny_tf_224_all_classes.json`。
- 每次优化必须写日志到 `docs/speed_optimization_logs/`。
- 每个新 backend 必须保留 fallback 和可回滚配置。

非目标：

- 不切换 YOLO、RT-DETR 或其他监督式检测器。
- 不重做监督检测主线。
- 不把 P3-C `only_512`、`only_768`、stride sweep 或 refine 策略作为默认上线策略。
- 不默认启用 compressed memory bank。
- 不默认启用 backbone INT8。
- 不把 classifier TensorRT 纯 forward 成绩当作候选阶段优化成果。
- 不在未扩样验证前替换 `configs/default.yaml`。

## 3. 当前 fast path 应进入 profile 的内容

应进入 `fast_5070_candidate.yaml`：

| 模块 | fast 设置 | fallback | 判断 |
| --- | --- | --- | --- |
| runtime | `mode=online` | 无 | 部署候选 no-save |
| feature backend | `tensorrt` | `pytorch` | P3-B 已验证，固定 7 图 delta `+1` |
| tile strategy | `full_dual_scale` | 同策略 | 保留召回语义 |
| KNN | `fp16_gemm_stream_top1` | `normalized_gemm` | P3-D 输出一致，收益大 |
| anomaly map rebuild | `gpu_fused` | `cpu_scipy` | P3-D 输出一致，收益大 |
| aux map | `torch` | `cv2` | P3-E 输出一致 |
| dark_blob | `torch` + trigger | `cv2` | P3-E 输出一致，但需扩样 |
| outputs | 不保存 crops/masks/heatmaps/overlay | review profile 保存 | 避免部署 IO |
| classifier bridge | `in_memory` + batch `128` | file-crop fallback | P1/P3 验证一致 |

只保留实验，不进入默认 fast profile：

| 实验 | 结论 |
| --- | --- |
| P3-C only 512 | 有 missed candidate，拒绝 |
| P3-C only 768 | 有 missed candidate，拒绝 |
| P3-C stride sweep | 有 missed/classifier mismatch，拒绝 |
| P3-C 512 full + 768 refine | 固定 7 图无漏，但速度慢于 A0，暂不默认 |
| P3-C gray prefilter dual | 收益被预筛开销抵消，暂不默认 |
| memory bank 4096/2048/1024 | 速度收益有限，候选变化明显，不默认 |
| backbone INT8 | 必须重建 memory bank 并重标定，不进 P4 默认 |

## 4. P4-A：Fast Profile 固化

建议分支：

```text
speed-optimization-p4a-fast-profile
```

目标：

```text
把 P3-E 快路径从 CLI 长参数固化为 profile 和 wrapper。
默认配置仍保守，fast profile 显式启用。
```

新增文件：

```text
configs/profiles/fast_5070_candidate.yaml
configs/profiles/fast_5070_review.yaml
scripts/benchmark_fast_candidate.ps1
scripts/demo_fast_candidate.ps1
docs/speed_optimization_logs/YYYYMMDD_p4a_fast_profile.md
```

`fast_5070_candidate.yaml` 必须启用：

```yaml
runtime:
  mode: "online"
  profile_timing: false
  feature_backend: "tensorrt"
  trt_512_engine: "artifacts/trt/steelad_embed_512_fp16.engine"
  trt_768_engine: "artifacts/trt/steelad_embed_768_fp16.engine"
  trt_fallback_on_error: true
  compare_trt_pytorch: false
  aux_map_backend: "torch"
  aux_map_fallback_on_error: true

tiling:
  strategy: "full_dual_scale"

patchcore:
  knn:
    backend: "fp16_gemm_stream_top1"
    fallback_backend: "normalized_gemm"
    fallback_on_error: true
    memory_dtype: "fp16"
    chunk_query: 8192
    chunk_memory: 2048
  anomaly_map:
    rebuild_backend: "gpu_fused"
    fallback_on_error: true

postprocess:
  dark_blob:
    backend: "torch"
    backend_fallback_on_error: true
    trigger:
      enabled: true
      downsample_max_side: 512
  outputs:
    save_crops: false
    save_masks: false
    save_heatmaps: false
    save_overlay: false

classifier_bridge:
  input_mode: "in_memory"
  batch_size: 128
```

`fast_5070_review.yaml` 与 candidate profile 保持同样 fast backend，但设置：

```yaml
postprocess:
  outputs:
    save_crops: true
    save_masks: true
    save_heatmaps: true
    save_overlay: true
```

Wrapper 要求：

- `scripts/benchmark_fast_candidate.ps1` 默认输出 `runs/fast_5070_candidate/benchmark_fps.json`。
- benchmark wrapper 默认强制 `-NoTrtFallback`，避免 TensorRT engine 缺失时误报 fast 速度。
- `scripts/demo_fast_candidate.ps1` 支持 `-ImageIds`、`-OutDir`、`-ReviewMode`、`-PythonExe`。
- demo wrapper 默认允许 fallback，但必须在 metadata 中记录 degraded。

验收：

```text
default.yaml 未改变保守默认路径
fast_5070_candidate.yaml 显式启用 P3-E fast path
fast_5070_review.yaml 能生成 overlay/crops 供抽查
benchmark_fast_candidate.ps1 可一条命令测速
demo_fast_candidate.ps1 可一条命令跑固定 7 图
candidate no-save 目标 120~140 ms/张
固定 7 图 proposals = 446
bbox min IoU = 1.0
classifier top-1/top-3/background = 100%
```

验证命令：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -ReviewMode
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

建议 tag：

```text
p4a-fast-profile-pass
```

## 5. P4-B：Fallback 可观测性

建议分支：

```text
speed-optimization-p4b-fallback-observability
```

目标：

```text
fast profile 可以 fallback，但 fallback 必须可见。
一旦 fallback，结果可以继续使用，但该次速度不能计入 fast path benchmark。
```

改造点：

```text
src/steelad/infer/engine.py
src/steelad/models/embedding_backend.py
src/steelad/patchcore/knn.py
src/steelad/patchcore/anomaly_map.py
src/steelad/postprocess/proposals.py
```

每次 run metadata 必须记录：

```json
{
  "feature_backend_requested": "tensorrt",
  "feature_backend_actual": "tensorrt",
  "knn_backend_requested": "fp16_gemm_stream_top1",
  "knn_backend_actual": "fp16_gemm_stream_top1",
  "map_rebuild_backend_requested": "gpu_fused",
  "map_rebuild_backend_actual": "gpu_fused",
  "aux_map_backend_requested": "torch",
  "aux_map_backend_actual": "torch",
  "dark_blob_backend_requested": "torch",
  "dark_blob_backend_actual": "torch",
  "fallback_count": 0,
  "fallback_reasons": [],
  "degraded_fast_path": false,
  "profile_invalid_for_speed": false
}
```

规则：

- `fallback_count == 0`：fast valid。
- `fallback_count > 0` 且推理完成：degraded valid。
- TensorRT engine 缺失、shape 不匹配、backend 初始化失败：run invalid 或显式 degraded。
- benchmark 模式下如果 fallback，应设置 `profile_invalid_for_speed=true`。
- demo/review 模式下允许 fallback，但必须写入日志和 metadata。

TensorRT engine metadata 建议记录：

```text
engine path
TensorRT version
expected scale
input shape profile
output shape
dtype
APC checkpoint hash
memory bank hash
build commit
```

验收：

```text
正常 TensorRT 路径 fallback_count = 0
手动给错 engine path 时能 fallback 或 fail-fast，且 metadata 有原因
benchmark fallback 时 profile_invalid_for_speed = true
pytest 不依赖真实 TensorRT engine
```

验证命令：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 -Trt512Engine artifacts/trt/missing.engine
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

日志：

```text
docs/speed_optimization_logs/YYYYMMDD_p4b_fallback_observability.md
```

建议 tag：

```text
p4b-fallback-observability-pass
```

## 6. P4-C：Baseline vs Fast 自动验证脚本

建议分支：

```text
speed-optimization-p4c-fast-validation-runner
```

目标：

```text
建立 baseline formal profile 与 fast profile 的自动对比入口。
固定 7 图、raw 扩样、normal/synthetic 都使用同一套 diff 口径。
```

新增文件：

```text
scripts/p4_validate_fast_profile.py
scripts/build_validation_lists.py
docs/speed_optimization_logs/YYYYMMDD_p4c_fast_validation_runner.md
```

`p4_validate_fast_profile.py` 输入：

```text
--baseline-profile configs/profiles/formal_5070_recall.yaml
--candidate-profile configs/profiles/fast_5070_candidate.yaml
--image-list <txt file>
--out-dir <run dir>
--keep-overlays
--classify
--python-exe <optional>
```

每张图输出指标：

```text
proposal_count
proposal_count_delta
empty/non-empty
bbox match IoU
bbox center distance
bbox area ratio
score mean/std/p50/p90/p99/max
top score relative delta
non-background missed count
extra non-background count
classifier background/non-background match
classifier top-1 match
classifier top-3 exact match
localization overlay changed_pixel_ratio
```

输出文件：

```text
runs/<stage>/validation_summary.json
runs/<stage>/per_image_metrics.csv
runs/<stage>/proposal_diff_vs_baseline.json
runs/<stage>/bbox_diff_vs_baseline.json
runs/<stage>/score_diff_vs_baseline.json
runs/<stage>/classifier_diff_vs_baseline.json
runs/<stage>/missed_candidate_report.jsonl
runs/<stage>/extra_candidate_report.jsonl
runs/<stage>/overlay_review/
```

`build_validation_lists.py` 生成：

```text
runs/validation_sets/key_set.txt
runs/validation_sets/raw_stratified_300.txt
runs/validation_sets/raw_stratified_500.txt
runs/validation_sets/normal_val.txt
runs/validation_sets/synthetic_val.txt
```

分层策略：

```text
baseline proposal count: 0, 1~5, 6~20, >20
top score p90/p99
dark_blob trigger
small_contrast 高响应
ROI width bucket
edge proximity
classifier 37 类输出类别
```

验收：

```text
固定 7 图复现 P3-E: 446 -> 446
bbox IoU = 1.0
classifier top-1/top-3/background = 100%
non-background missed = 0
overlay_review 按 missed/extra/high-score/random 分组
```

验证命令：

```powershell
python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/key_set.txt --out-dir runs/p4c_validate_key_set --keep-overlays --classify
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

建议 tag：

```text
p4c-fast-validation-runner-pass
```

## 7. P4-D：扩样验证与上线判定

建议分支：

```text
speed-optimization-p4d-fast-profile-validation
```

目标：

```text
证明 fast profile 在生产分布上没有明显召回退化。
本阶段以验证和报告为主，不做新的算法改动。
```

验证集分层：

1. 固定 key set：至少 30~50 张。
   - 包含历史问题图、深色大块缺陷、边部线性缺陷、小亮划伤、小暗点、黑边附近响应、长条缺陷、纹理漂移图。
2. raw_unlabeled 分层随机：300~500 张。
   - 按 baseline proposal count、top score、dark_blob trigger、ROI 宽度、边部比例分层。
3. 生产宽图/大图。
   - `2048`、`4096`、`8192`、更大宽图分别统计耗时与 tile 数。
4. normal_clean。
   - 观察误报是否系统性暴增。
5. synthetic_val。
   - 观察弱召回和 proposal 覆盖趋势。
6. classifier 37 类分层。
   - 按 `maxvit_tiny_tf_224.pt` 的 37 类输出抽样看 overlay。

接收标准：

```text
固定 key set: non-background missed = 0
raw 300/500: non-background missed = 0，或逐例人工确认是 baseline 伪阳性
主候选 bbox matched IoU >= 0.95
bbox center distance <= 2 px
classifier background/non-background 一致率 >= 99.5%
top-1 漂移需要解释，低置信漂移可接受
normal_clean 不出现 proposal_count 系统性暴增
synthetic_val hit trend 不下降
wide image latency 与 tile_count 线性可解释
fallback_count = 0 才计入 fast 性能
```

输出：

```text
docs/speed_optimization_logs/YYYYMMDD_p4d_fast_profile_validation.md
runs/p4d_fast_profile_validation/validation_summary.json
runs/p4d_fast_profile_validation/per_image_metrics.csv
runs/p4d_fast_profile_validation/overlay_review/
```

报告必须包含：

```text
测试图片数量和来源
baseline vs fast proposal 分布
non-background missed 明细
extra non-background 明细
score 分布漂移
bbox IoU 分布
classifier top-1/top-3/background 一致率
fast profile 耗时分布 p50/p90/p99
fallback_count 汇总
人工 overlay 抽查结论
是否建议上线 fast profile
```

建议 tag：

```text
p4d-fast-profile-validation-pass
p4d-fast-profile-validation-rejected
```

## 8. P4-E：80~100ms 挑战项

建议分支：

```text
speed-optimization-p4e-risk-interval-postprocess
```

目标：

```text
在 P4-D 验证通过后，再研究是否可以从 120ms/张 压到 80~100ms/张。
该阶段不作为第一版上线前置。
```

优先方向：

1. safe risk intervals 局部化后处理。
   - 用 fused_map、photometric、small_contrast、dark residual 合成 risk columns。
   - 对 risk intervals 扩张 `256~512 px`。
   - connected components 和 dark_blob 只在 interval 内运行。
   - interval 为空时 fallback full ROI。
   - bbox 映射回原图坐标。
2. small_contrast torch morphology kernel 优化。
   - 减少 Python offset loop。
   - 评估 unfold/max reduction 或自定义 CUDA。
   - 保持 cv2 baseline 对比。
3. CUDA graph 固定 shape 路径。
   - 512 scale。
   - 768 scale。
   - P3-D KNN/map path。
4. 更宽图 streaming tile batch。
   - 避免宽图时一次性堆太多 tile。
   - 保持 tile 集合语义不变。

不建议优先做：

```text
关闭 photometric/small_contrast/dark_blob
默认启用 tile refine
压缩 memory bank
backbone INT8
重写监督检测器
```

验收：

```text
candidate no-save 保守目标 100~120 ms/张
challenge 目标 80~100 ms/张
固定 key set non-background missed = 0
bbox IoU >= 0.95
classifier background/non-background 一致
若低于 80ms 需要明确记录召回语义变化或自定义 CUDA/C++ 成本
```

建议 tag：

```text
p4e-risk-interval-postprocess-pass
p4e-risk-interval-postprocess-rejected
```

## 9. 验证矩阵

每个 P4 阶段必须运行：

```powershell
python -m pytest -q
python -m ruff check src scripts tests
git diff --check
```

候选生成相关阶段必须额外运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fps.ps1
powershell -ExecutionPolicy Bypass -File scripts/demo_batch.ps1
```

fast profile 阶段必须运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -ReviewMode
```

对比指标：

```text
proposal_count
per-image proposal_count
empty/non-empty
bbox IoU
center distance
area ratio
score mean/std/p50/p90/p99/max
top score delta
classifier background/non-background
classifier top-1/top-3
localization overlay changed_pixel_ratio
boxed overlay 人工抽查
fallback_count
degraded_fast_path
```

## 10. 日志模板

每个阶段必须写：

```text
docs/speed_optimization_logs/YYYYMMDD_p4x_<topic>.md
```

模板：

```markdown
# P4-X <topic>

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
- classifier：

## After
- 分支/commit：
- benchmark 命令：
- candidate no-save：
- fixed 7 图候选：
- proposal_count：
- classifier：

## Output Consistency
- proposal_count diff：
- score diff：
- bbox diff：
- classifier diff：
- overlay 抽查：
- fallback_count：

## Validation
- pytest：
- ruff：
- git diff --check：
- benchmark：
- demo：

## Risks
- 召回风险：
- 误检风险：
- fallback 风险：
- 部署风险：

## Next
- 下一步：
- 阻塞项：
```

## 11. 分支与回滚

推荐分支顺序：

```text
speed-optimization-p4a-fast-profile
speed-optimization-p4b-fallback-observability
speed-optimization-p4c-fast-validation-runner
speed-optimization-p4d-fast-profile-validation
speed-optimization-p4e-risk-interval-postprocess
```

每阶段通过后打 tag：

```text
p4a-fast-profile-pass
p4b-fallback-observability-pass
p4c-fast-validation-runner-pass
p4d-fast-profile-validation-pass
p4e-risk-interval-postprocess-pass
```

失败也保留 rejected tag 和日志：

```text
p4d-fast-profile-validation-rejected
p4e-risk-interval-postprocess-rejected
```

回滚原则：

- `configs/default.yaml` 保持保守默认，可作为全局回滚路径。
- fast profile 出问题时回滚到 `formal_5070_recall.yaml` + PyTorch backend。
- TensorRT 出问题时 fallback 到 `PyTorchEmbeddingBackend`。
- KNN stream path 出问题时 fallback 到 `normalized_gemm`。
- GPU map rebuild 出问题时 fallback 到 `cpu_scipy`。
- torch aux/dark_blob 出问题时 fallback 到 cv2 backend。
- tile strategy 不变化，因此 P4-A 到 P4-D 不应引入 tile 召回回滚问题。

## 12. 下一步执行顺序

建议立即执行：

```text
1. 从 speed-optimization-p3e-postprocess-gpu 创建 speed-optimization-p4a-fast-profile。
2. 新增 fast_5070_candidate.yaml 和 fast_5070_review.yaml。
3. 新增 benchmark/demo wrapper。
4. 复跑固定 7 图和 single-image benchmark。
5. 写 P4-A 日志并打 tag。
```

P4-A 通过后再做：

```text
1. P4-B fallback metadata。
2. P4-C validation runner。
3. P4-D 扩样验证。
4. P4-D 通过后再评估 P4-E 的 80~100ms 挑战项。
```

当前不建议做：

```text
直接把 P3-E 写进 default.yaml
跳过扩样验证直接上线
默认启用 P3-C tile refine
默认压缩 memory bank
默认 backbone INT8
关闭召回辅助图
```
