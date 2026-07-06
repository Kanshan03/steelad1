# P1 batch anomaly map interpolate

## Summary

- 做了什么：新增 `patch_scores_to_anomaly_maps()`，将同一 batch 内的 patch score 一次性 reshape/interpolate，再统一搬回 CPU；最终 gaussian 和 merge 仍沿用原 CPU 逻辑。
- 没做什么：未把 gaussian blur 和 merge 移到 GPU；未改变 anomaly map 输出尺寸和归一化逻辑。
- 影响范围：patch score 到 tile anomaly map 的转换路径。

## Code Changes

- 主要文件：`src/steelad/patchcore/anomaly_map.py`、`src/steelad/infer/engine.py`。
- 新增配置/CLI：无。
- 兼容/回退路径：原 `patch_scores_to_anomaly_map()` 单 tile 函数保留。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p1` / working tree before tile batch and batch interpolate。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_knn_gemm\benchmark_fps.json`
- 关键耗时：core anomaly map `326.581 ms/张`；candidate no-save `391.559 ms/张`；`tile_to_map_ms 71.166`。
- 7 图候选数：`445`。
- 分类耗时：`5.450s`。

### After

- 分支/commit：`speed-optimization-p1` / working tree。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_tile_batch_v2\benchmark_fps.json`
- 关键耗时：core anomaly map `297.905 ms/张`；candidate no-save `366.135 ms/张`；`tile_to_map_ms 75.716`。
- 7 图 demo 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult`
- 7 图候选数：`445`。
- 分类耗时：`4.472s`。

## Recall / Output Check

- proposal_count 变化：相对 KNN GEMM 阶段固定 7 图总数不变；每图 `1040 +1`、`1042 -1`。
- top score 分布：整体分布基本不变，详见 `runs/speed_p1_tile_batch_v2/compare_vs_knn_gemm.json`。
- 关键 overlay 抽查：`runs/show_batch_1016_7imgs_20260706_161647/boxed_overlays` 和 `localization_boxes_raw` 均生成。
- 分类 top-1/top-3 一致性：background/non-background `100%`；top-1/top-3 exact 受候选 ID 临界变化影响，后续 in-memory 分类会在同一候选集上做 file-crop 对照。

## Risks

- 召回风险：batch interpolate 本身不应改变语义；当前差异主要来自与 tile batch/FP16 同时启用后的临界候选。
- 误检风险：`tile_to_map_ms` 未单独下降，当前收益主要来自向量化 tensor preprocess 与 KNN。
- 工程风险：CPU gaussian 仍是同步点，后续若继续压缩需要再评估 GPU blur 或减少 CPU map 往返。

## Next

- 下一步：实现 in-memory crop 分类链路并做同一候选集 file-crop vs in-memory 对比。
- 阻塞项：无。
