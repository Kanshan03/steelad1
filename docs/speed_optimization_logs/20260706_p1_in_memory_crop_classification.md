# P1 in-memory crop classification

## Summary

- 做了什么：候选生成时同步保留 proposal crop RGB arrays，分类阶段优先直接传 PIL/in-memory crop 给外部分类器；默认启用 JPEG quality=95 in-memory roundtrip，保证与已保存 crop 文件分类语义一致。
- 没做什么：未改变 `classified_proposals.jsonl` schema；未删除 file-crop fallback；review 模式仍保存 crop 文件。
- 影响范围：demo 单图/批量分类链路、分类 adapter、crop 生成路径。

## Code Changes

- 主要文件：`src/steelad/infer/engine.py`、`src/steelad/infer/classify_adapter.py`、`scripts/demo_batch_images.py`、`scripts/demo_single_image.py`、`configs/default.yaml`、`configs/classifier.yaml`。
- 新增配置/CLI：`classifier_bridge.input_mode: in_memory`，`in_memory_jpeg_compat: true`，`in_memory_jpeg_quality: 95`。
- 兼容/回退路径：`input_mode: file` 仍走旧 `crop_path`；in-memory predict 失败且 crop 文件完整时自动 fallback 到 file。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p1` / working tree before in-memory classification。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_tile_batch_v2\benchmark_fps.json`
- 关键耗时：core anomaly map `297.905 ms/张`；candidate no-save `366.135 ms/张`。
- 7 图候选数：`445`。
- 分类耗时：`4.472s`；`classifier_predict_ms 3285.598`；`classifier_preprocess_ms 491.843`。

### After

- 分支/commit：`speed-optimization-p1` / working tree。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p1_in_memory_crop_v2\benchmark_fps.json`
- 关键耗时：core anomaly map `298.635 ms/张`；candidate no-save `362.455 ms/张`。
- 7 图 demo 命令：`powershell -ExecutionPolicy Bypass -File scripts\demo_leader_batch.ps1 -NoOpenResult`
- 7 图候选数：`445`，每图 `1016=66, 1040=62, 1042=69, 1090=34, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`4.317s`；`classifier_predict_ms 3063.864`；`classifier_preprocess_ms 375.696`；`input_mode_used in_memory`；`fell_back_to_file false`。

## Recall / Output Check

- proposal_count 变化：相对 tile batch 阶段固定 7 图 `445 -> 445`，每图候选数不变。
- top score 分布：候选生成未变，file-crop 与 in-memory 对照 score 完全一致。
- 关键 overlay 抽查：`runs/show_batch_1016_7imgs_20260706_162259/boxed_overlays` 和 `localization_boxes_raw` 均生成。
- 分类 top-1/top-3 一致性：同一候选集 file-crop vs in-memory top-1 `100%`、top-3 exact `100%`、background/non-background `100%`；详见 `runs/speed_p1_in_memory_crop_v2/compare_file_vs_in_memory.json`。

## Risks

- 召回风险：分类链路不改变候选生成，召回风险低。
- 误检风险：JPEG compatibility roundtrip 保证与旧 file-crop 分类一致，但仍保留少量 CPU 编码开销。
- 工程风险：若外部分类器不接受 PIL Image，会自动回退 file-crop；online 模式不保存 crop 时无法 file fallback。

## Next

- 下一步：做最终 P1 全量回归和 diff 复核。
- 阻塞项：无。
