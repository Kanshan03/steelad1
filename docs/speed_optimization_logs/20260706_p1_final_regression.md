# P1 final regression

## Summary

- 做了什么：完成 P1 的 FP16 normalized GEMM top-1 KNN、FP16 resident memory + `memory_t` cache、按尺度 tile batch、batch anomaly map interpolate、in-memory crop 分类链路。
- 没做什么：未切换 YOLO/RT-DETR；未做 TensorRT/ONNX/INT8；未改变监督检测主线。
- 影响范围：PatchCore 候选推理快路径、demo 分类链路、benchmark/一致性验证工具。

## Code Changes

- 主要文件：`src/steelad/infer/engine.py`、`src/steelad/patchcore/knn.py`、`src/steelad/patchcore/anomaly_map.py`、`src/steelad/infer/classify_adapter.py`、`src/steelad/data/transforms.py`、`scripts/demo_batch_images.py`、`scripts/demo_single_image.py`。
- 新增配置/CLI：`patchcore.knn.backend`、`patchcore.knn.memory_dtype`、`classifier_bridge.input_mode`、`in_memory_jpeg_compat`、`in_memory_jpeg_quality`；新增 `scripts/compare_p1_outputs.py`。
- 兼容/回退路径：KNN `cdist` fallback；`debug_knn_k9` profile；分类 `input_mode=file` fallback；review/demo 仍保存 crop/overlay。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p0` / `d395a7933a1cd0ada2637e8eb0341bc278e0845d`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p0_after\benchmark_fps.json`
- 关键耗时：core anomaly map `397.030 ms/张`；candidate no-save `462.267 ms/张`。
- 7 图候选数：`444`。
- 分类耗时：`4.675s`。

### After

- 分支/commit：`speed-optimization-p1` / working tree。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_in_memory_crop_v2\benchmark_fps.json`
- 关键耗时：core anomaly map `298.635 ms/张`；candidate no-save `362.455 ms/张`；候选数 `32`。
- 7 图 demo 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult`
- 7 图候选数：`445`，每图 `1016=66, 1040=62, 1042=69, 1090=34, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`4.317s`；`input_mode_used in_memory`。

## Recall / Output Check

- proposal_count 变化：P0 -> P1 固定 7 图 `444 -> 445`；单图 benchmark `31 -> 32`。
- top score 分布：P0 -> P1 `min 0.818289 -> 0.818306`，`p50 0.982575 -> 0.982535`，`p90 1.459217 -> 1.458236`，`p99 2.173994 -> 2.173785`，`max 3.342587 -> 3.342539`。
- 关键 overlay 抽查：最终 run `runs/show_batch_1016_7imgs_20260706_162259/boxed_overlays` 和 `localization_boxes_raw` 均生成。
- 分类 top-1/top-3 一致性：file-crop vs in-memory 同一候选集 top-1/top-3/background 均 `100%`；P0 vs P1 background/non-background `100%`，P0 vs P1 proposal ID 粗比详见 `runs/speed_p1_in_memory_crop_v2/compare_final_vs_p0.json`。
- 单元/静态验证：`python -m pytest -q` 通过 `42 passed`；变更文件 `ruff check` 通过。

## Risks

- 召回风险：固定 7 图候选总数未下降；但 `1040/1042/1090` 存在临界候选进出，需要人工抽查关键样例。
- 误检风险：FP16 GEMM 与 batch path 带来轻微分数漂移，最终多 1 个候选。
- 工程风险：batch by scale 提高峰值显存；已保留 `tiling.max_batch_tiles_per_scale` 切分阀。

## Next

- 下一步：如 P1 验收通过，按计划进入 P2 TensorRT/ONNX/INT8 前先人工抽查临界候选。
- 阻塞项：无。
