# P1 tile batch by scale

## Summary

- 做了什么：每个尺度内将同形状 tile 组 batch，一次 backbone forward；同时把灰度 batch 预处理改为向量化堆叠，避免逐 tile 重复构造 tensor。
- 没做什么：未混合 `512x512` 与 `768x512` 两种 shape；未改变 ROI clipping、tile merge 和监督检测主线。
- 影响范围：`PatchCoreInferEngine.infer_image_array()` 的 tile 推理路径、`batch_gray_to_tensor()`。

## Code Changes

- 主要文件：`src/steelad/infer/engine.py`、`src/steelad/data/transforms.py`。
- 新增配置/CLI：可选读取 `tiling.max_batch_tiles_per_scale`，未配置时每个尺度一次 batch。
- 兼容/回退路径：不同尺度仍分开执行；设置 `tiling.max_batch_tiles_per_scale: 1` 可退回近似逐 tile forward。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p1` / working tree before tile batch。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_knn_gemm\benchmark_fps.json`
- 关键耗时：core anomaly map `326.581 ms/张`；candidate no-save `391.559 ms/张`；`tensor_preprocess_ms 37.637`；`backbone_ms 51.917`。
- 7 图候选数：`445`，每图 `1016=66, 1040=61, 1042=70, 1090=34, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`5.450s`。

### After

- 分支/commit：`speed-optimization-p1` / working tree。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_tile_batch_v2\benchmark_fps.json`
- 关键耗时：core anomaly map `297.905 ms/张`；candidate no-save `366.135 ms/张`；`tensor_preprocess_ms 12.652`；`backbone_ms 53.336`。
- 7 图 demo 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult`
- 7 图候选数：`445`，每图 `1016=66, 1040=62, 1042=69, 1090=34, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`4.472s`。

## Recall / Output Check

- proposal_count 变化：相对 KNN GEMM 阶段固定 7 图总数 `445 -> 445`；`1040 +1`、`1042 -1`。
- top score 分布：`min 0.818318 -> 0.818306`，`p50 0.982482 -> 0.982535`，`p90 1.458193 -> 1.458236`，`p99 2.173763 -> 2.173785`，`max` 不变。
- 关键 overlay 抽查：`runs/show_batch_1016_7imgs_20260706_161647/boxed_overlays` 和 `localization_boxes_raw` 均生成。
- 分类 top-1/top-3 一致性：按 `image_id/proposal_id` 粗比 top-1 `93.24%`、top-3 exact `84.68%`，background/non-background `100%`；候选 ID 受 `1040/1042` 临界候选变化影响，详见 `runs/speed_p1_tile_batch_v2/compare_vs_knn_gemm.json`。

## Risks

- 召回风险：总候选数未减少，两个图存在临界候选进出，需在最终 P1 汇总继续检查。
- 误检风险：tile batch 未改变阈值，但 FP16 分数小幅漂移可改变边缘连通域。
- 工程风险：大 batch 可能增加峰值显存，保留 `tiling.max_batch_tiles_per_scale` 作为切分阀。

## Next

- 下一步：记录 batch anomaly map interpolate 独立影响并推进 in-memory crop 分类。
- 阻塞项：无。
