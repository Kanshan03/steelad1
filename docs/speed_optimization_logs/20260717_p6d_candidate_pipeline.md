# P6-D Candidate 连续流流水线

## 结论

- 决策：`pass`。
- base/tag：`p6c-exact-kernel-fusion-pass`；branch：`speed-optimization-p6d-candidate-pipeline`。
- 正式 P6-C sequential raw500：`6.757 FPS`；正式 P6-D pipeline：`10.120 FPS`，提升 `49.76%`。
- sequential 单图 p99：`214.895 ms`；pipeline 服务 latency p50/p90/p99：`150.051 / 179.331 / 240.123 ms`，p99 变化 `11.74%`。
- 端到端含队列 p99：`287.383 ms`；queue wait 独立记录于 `queue_metrics.json`。

## 实现与所有权

- reader 线程负责读取、解码和 ROI；两个 pinned slot 按输入序号仲裁，避免未来图片占满 slot。
- TensorRT engine/context 只由 GPU 主线程调用；每个 pinned slot 复用一个 CUDA Event，Event 完成前不复用。
- exact dark-blob GPU residual 留在 GPU owner；主 anomaly map 的 connected components/NMS/finalize 在线程池与下一图 GPU core 重叠。
- writer 独立线程按输入 index 重排并写入；队列有界。writer commit 后立即释放 proposal rows，不缓存原图/anomaly map/proposals。
- 任一 stage 异常设置 stop、传播根因并 join producer/reader/finalize/writer。

## Sweep 与正式配置

- 完整 raw500 sweep：queue depth `1/2/4` × reader workers `1/2/4`，CPU finalize workers 固定 `1`；FPS 范围 `9.587–9.981`。
- 正式配置选 `queue_depth=1`、`reader_workers=1`，优先控制尾延迟；`cpu_finalize_workers=1` 未增加。
- `microbatch_images=2` 未进入正式实验：单图流水线已满足吞吐和尾延迟门槛，避免无必要增加显存与 p99 风险。

## 一致性与分类回归

- key/raw300/raw500 proposals：`446 / 18405 / 30879`，逐行与 P6-C sequential exact。
- bbox min IoU `1.0`；score max abs delta `0.0`。
- non-background missed `0`；分类只在 candidate 正式计时结束后用于回归。
- fallback_count `0`；degraded_fast_path `false`；profile_invalid_for_speed `false`。

## 资源与稳定性

- raw500 资源采样：GPU util mean `73.08%`，system CPU mean `73.98%`，process CPU（多核总和）mean `855.64%`。
- peak RSS `2069.58 MB`；torch peak VRAM `409.61 MB`；GPU total memory peak `10386.00 MB`。
- 1000 张：completed `1000`、failed `0`、missing `0`、duplicate `0`、顺序 `true`、线程残留 `0`。
- 1000 张最后 1/4：RSS delta `1.86 MB`、GPU memory delta `-1.00 MB`、handles delta `-1`、threads delta `-4`，无持续增长。

## 正式性能口径

- 分类不进入计时；review/overlay/crop 不落盘；预热不计入 steady-state FPS。
- sequential 与 pipeline 使用相同 raw500 图片列表和环境。
- 正式 FPS run 不启用 profile timing 或资源采样；资源 run 单独执行。
- pipeline 单图服务 latency 为 reader/GPU/finalize/writer 服务时间之和；所有 queue wait 与含队列端到端 latency 另行报告。

## 主要验证命令

- `python scripts/p6c_compare_kernel_fusion.py --profile configs/profiles/p6c_5070_candidate.yaml --image-list runs/validation_sets/raw_stratified_500.txt --limit 500 --warmup 3 --only c1_combined`
- `python scripts/p6d_benchmark_candidate_stream.py --mode sequential --profile configs/profiles/p6c_5070_candidate.yaml --image-list runs/validation_sets/raw_stratified_500.txt ...`
- `python scripts/p6d_benchmark_candidate_stream.py --mode pipeline --image-list runs/validation_sets/raw_stratified_500.txt --queue-depth 1 --reader-workers 1 ...`
- full raw500 sweep：queue depth `1/2/4` × reader workers `1/2/4`。
- key/raw300/raw500 pipeline 与 P6-C manifest compare。
- 1000 张资源稳定性 run。
- `python -m pytest -q --basetemp runs/pytest_tmp`
- `python -m ruff check src scripts tests`
- `git diff --check`

最终结果：pytest `90 passed`；ruff `All checks passed`；`git diff --check` 通过；`configs/default.yaml`、`configs/profiles/fast_5070_candidate.yaml`、`configs/profiles/p6c_5070_candidate.yaml` 相对 base tag 均未修改。P6-D profile 去除 `runtime.pipeline` 后与 P6-C profile 的有效配置完全一致。

## 并发与资源缺陷修复记录

- 首轮 `q1/r2` full raw500 暴露 pinned slot 等待环：未来序号图片可能占满两个 slot，期望图片无法获得 slot。线程栈确认后改为按输入序号获取 slot；修复后 full raw500 与 reader `1/2/4` sweep 均完成。
- 初版每图保留一个 Future 和完整 proposal rows，资源 run 显示句柄/RSS 随图片数增长。改为每 slot 复用 CUDA Event、及时回收已完成 Future、writer commit 后释放 rows；最终 1000 张后 1/4 资源无持续增长。

## 产物

- `runs/p6d_candidate_pipeline/sequential_baseline.json`
- `runs/p6d_candidate_pipeline/throughput_summary.json`
- `runs/p6d_candidate_pipeline/per_image_latency.csv`
- `runs/p6d_candidate_pipeline/queue_metrics.json`
- `runs/p6d_candidate_pipeline/resource_metrics.json`
- `runs/p6d_candidate_pipeline/proposal_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/bbox_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/score_diff_vs_sequential.json`
- `runs/p6d_candidate_pipeline/fallback_summary.json`
- `runs/p6d_candidate_pipeline/stability_1000_summary.json`
