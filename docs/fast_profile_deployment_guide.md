# P6-D 候选流水线部署指南

## 发布入口

P6-D 的显式部署入口是 `scripts/demo_pipeline_candidate.ps1`，默认加载
`configs/profiles/p6d_5070_candidate_stream.yaml`。入口支持 `ImageIds`、`ImagePaths`、
`InputDir`、`OutDir`、`PythonExe`、`NoTrtFallback`、`Classify` 和 `OpenResult`。

默认 online 模式不保存 heatmap、mask、crop JPG、overlay 或 boxed overlay。每次运行至少写出：

- `proposals.jsonl`
- `batch_summary.json`
- `run_metadata.json`
- `pipeline_timing_summary.json`
- `fallback_summary.json`

启用 `-Classify` 后会额外写 `classified_proposals.jsonl` 和
`classifier_run_metadata.json`。分类入口按 `crop_bbox_xyxy` 重新读取每张原图，在内存中构造
crop；不会为了分类保存全量 crop JPG，也不会启用 pyd TensorRT 分类。

以下命令均在仓库根目录执行。

### 单图 pipeline

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 `
  -ImageIds 1016 `
  -OutDir runs/p6d_deploy/single_1016 `
  -NoTrtFallback
```

### 固定 7 图

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 `
  -ImageIds 1016,1040,1042,1090,1139,1188,1209 `
  -OutDir runs/p6d_deploy/fixed7 `
  -NoTrtFallback
```

### 批量目录

不传 `-ImageIds` 和 `-ImagePaths` 时，入口按自然顺序处理 `InputDir` 中所有支持的图片。

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 `
  -InputDir D:\data\steel_images `
  -OutDir runs/p6d_deploy/batch `
  -NoTrtFallback
```

### pipeline 候选后继续分类

```powershell
powershell -ExecutionPolicy Bypass -File scripts/demo_pipeline_candidate.ps1 `
  -ImageIds 1016,1040,1042,1090,1139,1188,1209 `
  -OutDir runs/p6d_deploy/fixed7_classified `
  -NoTrtFallback `
  -Classify
```

分类在候选 pipeline 完成和计时停止之后运行；分类耗时不计入 candidate FPS。

## 正式 benchmark

正式速度使用 raw500、3 次预热、关闭 profile timing 和资源采样。下面的 FPS 只属于 candidate：

```powershell
C:\Users\kans\.conda\envs\steelad-trt\python.exe `
  scripts/p6d_benchmark_candidate_stream.py `
  --mode pipeline `
  --profile configs/profiles/p6d_5070_candidate_stream.yaml `
  --image-list runs/validation_sets/raw_stratified_500.txt `
  --out-dir runs/p6d_candidate_pipeline/formal_raw500 `
  --output-json runs/p6d_candidate_pipeline/throughput_summary.json `
  --per-image-csv runs/p6d_candidate_pipeline/per_image_latency.csv `
  --limit 500 `
  --warmup 3 `
  --queue-depth 1 `
  --reader-workers 1 `
  --cpu-finalize-workers 1
```

正式口径如下：

- P6-C sequential candidate：`6.757 FPS`。
- P6-D pipeline steady-state candidate：`10.120 FPS`。
- P6-D pipeline service latency p50/p90/p99：`150.051 / 179.331 / 240.123 ms`。
- pipeline end-to-end latency 单独报告；正式 raw500 p50/p90/p99 为
  `195.180 / 228.103 / 287.383 ms`，包含排队影响。
- 分类、review、画框和图片落盘均不包含在 `10.120 FPS` 内。
- 冷启动、预热和资源采样不包含在 steady-state FPS 内。
- 只要发生 fallback、`degraded_fast_path=true` 或
  `profile_invalid_for_speed=true`，结果就不得按 P6-D fast 速度汇报。

资源口径来自 RTX 5070、当前 `2048x512` 数据：GPU 利用率均值 `73.08%`、system CPU
均值 `73.98%`、peak RSS 约 `2069.58 MB`、torch peak VRAM 约 `409.61 MB`；1000 张
稳定性验证通过。资源采样 run 与正式 FPS run 相互独立。

## fallback 检查

```powershell
$fallback = Get-Content -Raw runs/p6d_deploy/fixed7/fallback_summary.json | ConvertFrom-Json
$fallback | Select-Object fallback_count,degraded_fast_path,profile_invalid_for_speed,speed_report_eligible
```

可按 P6-D fast 口径汇报的必要条件是：`fallback_count=0`、
`degraded_fast_path=false`、`profile_invalid_for_speed=false`、
`speed_report_eligible=true`。部署验收建议始终传 `-NoTrtFallback`，让缺失或失效的
TensorRT engine 直接失败。

## 回滚

回滚前先确认当前改动已提交或安全保存。以下命令使用 tag 进入 detached HEAD，不会移动、删除或
改写任何分支。

### 回滚到 P6-C sequential

```powershell
git switch --detach p6c-exact-kernel-fusion-pass
C:\Users\kans\.conda\envs\steelad-trt\python.exe `
  scripts/p6d_benchmark_candidate_stream.py `
  --mode sequential `
  --profile configs/profiles/p6c_5070_candidate.yaml `
  --image-list runs/validation_sets/raw_stratified_500.txt `
  --out-dir runs/p6c_rollback/sequential `
  --output-json runs/p6c_rollback/sequential.json `
  --limit 500 `
  --warmup 3
```

### 回滚到 P4-D stable

```powershell
git switch --detach p4d-fast-profile-validation-pass
powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 `
  -ImageIds 1016,1040,1042,1090,1139,1188,1209 `
  -OutDir runs/p4d_rollback/fixed7 `
  -NoTrtFallback
```

返回本阶段分支：

```powershell
git switch speed-optimization-p6-release-handoff
```

P6-B 的 `speed-optimization-p6b-trt-buffer-sync` 分支和
`p6b-trt-buffer-sync-rejected` tag 仅为 rejected 证据，未合入 P6-C、P6-D 或本发布分支。

## P6-E 状态

P6-E 保持 `deferred / not started`。本阶段没有执行宽图测试，也没有修改 P6-D 已验证配置或任何
候选算法语义。
