# P0 no-save, k=1, profiling

## Summary

- 做了什么：新增 online/no-save 输出模式，消除 `infer_one_image()` 到 `infer_image_map()` 的重复读图；默认 PatchCore KNN 改为 `k=1`；新增 stage profiling；完成分类 batch size sweep 并把默认 batch size 改为 128。
- 没做什么：未做 P1 的 FP16 normalized GEMM KNN、tile batch、batch interpolate、in-memory crop 分类；未做 P2 TensorRT/INT8。
- 影响范围：候选推理、demo/benchmark 汇总、分类适配器配置与部署 profile。

## Code Changes

- 主要文件：`src/steelad/infer/engine.py`、`src/steelad/infer/classify_adapter.py`、`src/steelad/utils/profiling.py`、`scripts/benchmark_single_image_fps.py`、`scripts/demo_batch_images.py`、`scripts/demo_single_image.py`、`scripts/classifier_batch_sweep.py`、`configs/default.yaml`、`configs/classifier.yaml`。
- 新增配置/CLI：`runtime.mode` 支持 `review|online`；`runtime.outputs` 可在 online 下按需打开保存；`configs/profiles/debug_knn_k9.yaml` 保留旧 `k=9` 对照；demo 脚本新增 `--runtime-mode`。
- 兼容/回退路径：保留 `infer_image_map(image_path)` 路径兼容入口；`infer_image_array(gray)` 是新增数组入口；review/demo 默认仍保存 heatmap/crop/mask/overlay；classifier file-crop 路径保留。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p0` / `23ed655adbbd140cd7115ecabb0ec195b4ebf282`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p0_before\benchmark_fps.json`
- 关键耗时：core anomaly map `417.041 ms/张`；candidate no-save `487.715 ms/张`；proposal postprocess `70.674 ms/张`。
- 7 图候选数：`444`，每图 `1016=66, 1040=61, 1042=70, 1090=33, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`5.568s`。

### After

- 分支/commit：`speed-optimization-p0` / working tree before final commit。
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts\benchmark_fps.ps1 -ImagePath data\raw_unlabeled\1002.jpg -Warmup 5 -Repeats 30 -Output runs\speed_p0_after\benchmark_fps.json`
- 关键耗时：core anomaly map `397.030 ms/张`；candidate no-save `462.267 ms/张`；proposal postprocess `65.238 ms/张`。
- stage timing：见 `runs/speed_p0_after/benchmark_fps.json`，主要项均已输出：`read_gray/roi/tile_extract/tensor_preprocess/backbone/embedding/knn/tile_to_map/merge/aux_* /proposal_cc/dark_blob/crop/classifier/draw`。
- 7 图候选数：`444`，每图 `1016=66, 1040=61, 1042=70, 1090=33, 1139=54, 1188=80, 1209=80`。
- 分类耗时：`4.675s`；默认 batch size 使用 sweep 最优值 `128`。

## Recall / Output Check

- proposal_count 变化：单图 benchmark `31 -> 31`；固定 7 图 `444 -> 444`，每图候选数完全一致。
- top score 分布：固定 7 图整体分位数完全一致，`min=0.818289, p50=0.982575, p90=1.459217, p99=2.173994, max=3.342587`。
- 关键 overlay 抽查：after run `runs/show_batch_1016_7imgs_20260706_153821/boxed_overlays` 和 `localization_boxes_raw` 的 7 张图均生成且文件非空。
- 分类 top-1/top-3 一致性：before/after 共 `444` 个 proposal，top-1 一致率 `100%`，top-3 exact 一致率 `100%`。
- online/no-save smoke：`runs/speed_p0_online_smoke_3` 只生成 `proposals.jsonl`、`run_metadata.json`、`timing_summary.json`，无 heatmap/mask/crop/overlay 输出。

## Classifier Batch Sweep

- 命令：`python scripts\classifier_batch_sweep.py --config configs/default.yaml --classifier-config configs/classifier.yaml --manifest runs\show_batch_1016_7imgs_20260706_153644\proposals.jsonl --out-dir runs\speed_p0_classifier_sweep --batch-sizes 32,64,128`
- `32`：`6.019s`，peak `726.8 MB`，OOM `false`。
- `64`：`4.653s`，peak `1384.9 MB`，OOM `false`。
- `128`：`3.022s`，peak `2701.1 MB`，OOM `false`，选为默认值。

## Risks

- 召回风险：`k=1` 只改变 top-k 计算量，当前分数本来只使用 top-1；固定 7 图 proposal/top score 完全一致，低风险。
- 误检风险：候选数和 score 分布未变化，未观察到新增误检迹象。
- 工程风险：stage profiling 中 GPU stage 精确拆分依赖同步，benchmark 的 stage profile 与主 FPS 计时分开；demo summary 的 per-image stage timing 用低开销模式，适合趋势观察。

## Next

- 下一步：P0 验收后再创建/切换到 P1，推进 FP16 GEMM KNN、tile batch 和 in-memory 分类。
- 阻塞项：无。
