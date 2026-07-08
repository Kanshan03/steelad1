# SteelAD fast profile deployment guide

## 结论

`configs/profiles/fast_5070_candidate.yaml` 是当前建议用于受控部署与在线演示的 fast profile；`configs/profiles/fast_5070_review.yaml` 只用于人工复核、展示图和 crop/overlay 落盘。`configs/default.yaml` 保持保守默认配置，不在本阶段修改。

fast profile 已通过 P4-D 扩样验证：fixed/raw300/raw500 non-background missed 为 `0`，candidate fallback_count 为 `0`。synthetic_val 存在 1 个低置信非主候选 missed，已记录为继续观察项，不作为当前部署阻塞。

## 三种速度口径

1. 候选 no-save benchmark

   使用 `scripts/benchmark_fast_candidate.ps1`，内部调用 `scripts/benchmark_single_image_fps.py`。该口径统计模型已加载后的单图候选检测估计值：读图、ROI、tiling、backbone、KNN、anomaly map fusion、候选后处理；计时不包含分类、结果 JSON 写入、图片落盘、画框、heatmap/mask/crop jpg 保存。

   当前实测：
   - P4-B candidate no-save：`121.450 ms/张`
   - P4-A candidate no-save：`129.137 ms/张`

2. 候选+分类在线算法链路

   使用 `scripts/demo_fast_candidate.ps1` 的 candidate 模式，内部调用 `scripts/demo_batch_images.py` 并加载 `configs/profiles/fast_5070_candidate.yaml`。该口径包含读图、ROI、候选、in-memory crop、分类、`proposals.jsonl` / `classified_proposals.jsonl` / summary JSON / metadata JSON。

   当前 P4-D raw_300/raw_500 实测：
   - 候选阶段约 `0.16s/张`
   - 候选+分类约 `0.31s/张`

3. 展示/画框/保存图片脚本链路

   使用 `scripts/demo_fast_candidate.ps1 -ReviewMode`，加载 `configs/profiles/fast_5070_review.yaml`。该口径会保存 review 产物，例如 crop jpg、mask、heatmap、overlay、boxed overlay、localization overlay，主要用于人工审阅和对外演示截图。该口径包含额外 IO 和画框开销，不能按在线算法速度或 candidate no-save 口径汇报。

## 输出内容

在线 fast candidate 链路包含：

- 读图与 ROI 检测
- fast profile 候选生成
- in-memory crop
- 分类模型推理
- `proposals.jsonl`
- `classified_proposals.jsonl`
- `batch_summary.json`
- `run_metadata.json`

在线 fast candidate 链路不包含：

- 画框输出
- heatmap 图片落盘
- mask 图片落盘
- crop jpg 落盘
- overlay/boxed overlay/localization overlay 落盘

需要上述图片产物时，使用 `-ReviewMode`。review 模式用于展示和复核，不用于汇报在线速度。

## 运行前提

- 在仓库根目录执行命令。
- 默认 Python 环境为 `C:\Users\kans\.conda\envs\steelad-trt\python.exe`。
- fast profile 依赖 TensorRT engine：
  - `artifacts/trt/steelad_embed_512_fp16.engine`
  - `artifacts/trt/steelad_embed_768_fp16.engine`
- 速度可汇报的 fast run 必须确认 `fallback_count=0`、`degraded_fast_path=false`、`profile_invalid_for_speed=false`。
- benchmark wrapper 默认 fail-fast；demo 命令建议加 `-NoTrtFallback`，避免 fallback 结果被误当 fast 速度。

## 常用命令

### 单图 fast candidate

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 `
  -ImageIds "1002" `
  -OutDir runs/fast_5070_candidate/single_1002 `
  -NoTrtFallback
```

也可以传入显式图片路径：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 `
  -ImagePaths "data/raw_unlabeled/1002.jpg" `
  -OutDir runs/fast_5070_candidate/single_path_1002 `
  -NoTrtFallback
```

### 批量 fast candidate

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 `
  -ImageIds "1016,1040,1042,1090,1139,1188,1209" `
  -OutDir runs/fast_5070_candidate/fixed7_demo `
  -NoTrtFallback
```

### review 模式保存 overlay/crop

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 `
  -ImageIds "1016,1040,1042,1090,1139,1188,1209" `
  -ReviewMode `
  -OutDir runs/fast_5070_review/fixed7_review `
  -NoTrtFallback
```

review 模式会使用 `configs/profiles/fast_5070_review.yaml`，保存用于人工复核的 crop、mask、heatmap、overlay 和 boxed/localization overlay。

### benchmark fast candidate

```powershell
powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 `
  -ImagePath data/raw_unlabeled/1002.jpg `
  -Output runs/fast_5070_candidate/benchmark_fps.json
```

默认 benchmark 不允许 TensorRT fallback；如果显式使用 `-AllowTrtFallback`，结果只能用于诊断，不能按 fast profile 速度口径汇报。

### fallback / 回滚到 formal_5070_recall.yaml

```powershell
$env:PYTHONPATH = "src"
C:\Users\kans\.conda\envs\steelad-trt\python.exe scripts/demo_batch_images.py `
  --config configs/default.yaml `
  --profile configs/profiles/formal_5070_recall.yaml `
  --checkpoint artifacts/checkpoints/apc_feature_adapter.pt `
  --memory-bank artifacts/memory_bank/memory_bank.pt `
  --classifier-config configs/classifier.yaml `
  --input-dir data/raw_unlabeled `
  --image-id 1002 `
  --out-dir runs/formal_5070_recall/single_1002 `
  --warmup 1 `
  --runtime-mode online `
  --hide-timing `
  --show-key-timing
```

回滚后使用的是 formal profile，不再属于 fast profile 速度口径；后续速度报告必须按 formal/fallback 口径单独标注。

## 风险与观察项

- synthetic_val 有 1 个低置信非主候选 missed；该样本分类置信度接近均匀分布，P4-D 结论为继续观察。
- fast profile 虽已通过 P4-D 扩样验证，仍需要生产现场继续观察，重点看低置信非主候选、边部缺陷和 dark_blob 触发样本。
- 任何 fallback 后的结果都不能按 fast profile 口径汇报速度；必须检查 `fallback_count`、`degraded_fast_path`、`profile_invalid_for_speed`。
- `configs/default.yaml` 未切换到 fast profile，正式回滚路径仍是 `configs/profiles/formal_5070_recall.yaml`。

## 验收检查

- 确认部署命令使用 `scripts/demo_fast_candidate.ps1`、benchmark 使用 `scripts/benchmark_fast_candidate.ps1`。
- 确认在线速度报告只使用 candidate no-save 或 candidate+classification online 口径。
- 确认 review/画框/保存图片脚本链路不混入在线速度统计。
- 确认 `configs/default.yaml` 未修改。
