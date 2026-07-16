# P6-C exact kernel fusion

## 结论

- 决策：`pass`，停在 C1 Shared Aux；未进入 C2/C3。
- base：`p6a-candidate-plan-ready` (`bb9c41d`)。
- branch：`speed-optimization-p6c-exact-kernel-fusion`。
- 正式 40 张多图新鲜 A/B 的 `candidate_online p50` 从 `157.476 ms` 降至 `137.452 ms`，改善 `20.024 ms`，超过 `8 ms` 停止门。
- 同一组 A/B 的 p90 从 `177.323 ms` 降至 `152.251 ms`，p99 从 `192.200 ms` 降至 `172.036 ms`。
- key/raw300/raw500 proposal 分别保持 `446 / 18405 / 30879`，bbox min IoU `1.0`，score max abs delta `0`，分类全一致，non-background missed `0`。
- `fallback_count=0`、`degraded_fast_path=false`、`profile_invalid_for_speed=false`。

## 范围与约束

- 只实现 C1：每图一次 shared gray ROI GPU tensor，photometric/small_contrast GPU 常驻融合，一次最终 fused map D2H，Gaussian/reflect/ellipse 缓存和 engine-local exact morphology workspace 复用。
- dark_blob 复用同一个 gray ROI GPU tensor；CPU trigger、阈值、形态学、connected components 与 proposal 规则不变。
- exact morphology 仍为 `morph_backend=torch_reference`；没有 approximate morphology。
- 未修改 tile、stride、overlap、memory bank、embedding、backbone、threshold、proposal limit、aux/dark_blob 召回规则或分类模块。
- `configs/default.yaml` 和 `configs/profiles/fast_5070_candidate.yaml` 相对 base 均未修改；P6-C 使用独立 profile `configs/profiles/p6c_5070_candidate.yaml`。
- 未继承或 cherry-pick P6-B 的 TensorRT buffer、binding、FP16 device buffer、copy stream 等 rejected 改动。

## C1 实现

1. `gray_roi_tensor()` 在 ROI 确定后只执行一次 H2D，并由 photometric、small_contrast、dark_blob 共享。
2. photometric 与 small_contrast 新增 tensor 输出路径；aux fuse 在完整 anomaly tensor 的 ROI view 上原位执行。
3. ROI 外清零后才进行 fused anomaly map 的一次 D2H。
4. Gaussian 1D kernel、SciPy reflect indices、OpenCV reflect101 indices 使用有界 LRU cache。
5. ellipse offsets 延续 exact OpenCV ellipse mask cache；morph reduction 改为原位 min/max。
6. `AuxiliaryGpuWorkspace` 由 engine 独占，按当前 shape/device/dtype 安全复用 padded/out tensor；shape 变化时替换，不跨 engine 共享。
7. GPU map rebuild 同样复用 Gaussian/reflect cache，清理了 aux/dark_blob 重复的 dtype、device、contiguous 与 H2D/D2H 转换。
8. profiling 新增 `aux_gray_h2d`、`aux_fusion`、`aux_d2h`，并计入 `candidate_gpu_core`。

## C1 ablation

性能列表固定为 `runs/validation_sets/raw_stratified_300.txt` 的前 40 张；P6-A baseline 在运行时代码修改前新鲜采集。各实验模型常驻、预热 3 张，逐图读取并启用相同 stage profiling，分类不进入计时。

| experiment | p50 / p90 / p99 ms | p50 gain vs P6-A | proposal rows exact | peak VRAM MB |
| --- | ---: | ---: | --- | ---: |
| P6-A fresh | 157.476 / 177.323 / 192.200 | - | yes | 374.641 |
| shared gray | 147.044 / 159.249 / 189.279 | 10.432 | yes | 377.948 |
| GPU aux fusion | 138.582 / 151.381 / 172.636 | 18.895 | yes | 378.545 |
| C1 combined | 137.452 / 152.251 / 172.036 | 20.024 | yes | 405.481 |

C1 combined 相对 P6-A 的代表性 stage p50：

| stage | P6-A ms | C1 ms | delta ms |
| --- | ---: | ---: | ---: |
| photometric | 13.858 | 9.733 | -4.125 |
| small_contrast | 28.025 | 19.547 | -8.478 |
| map_merge | 13.487 | 11.943 | -1.544 |
| KNN | 22.757 | 21.677 | -1.080 |
| dark_blob | 16.301 | 14.685 | -1.616 |

同图热缓存仅作为辅助证据：`1002.jpg` 30 次重复由 P6-A `122.114 ms` 降至 P6-C `113.588 ms`，改善 `8.527 ms`；阶段通过判定没有只依赖该结果。

## C2/C3 gate

- C1 已超过 `8 ms` 阶段目标，因此按计划停止，不强制进入 C2/C3。
- preflight 只记录正式环境清单和 gate：Windows、Python `3.10.20`、PyTorch `2.9.0+cu130`、CUDA `13.0`、RTX 5070。
- 当前环境未发现 Triton、`nvcc`、`cl` 或 `CUDA_HOME`；由于 C2 未触发，没有执行 compile probe，也没有安装依赖或修改 `steelad-trt` 环境。
- KNN 虽仍约 `21.68 ms`，但 C1 已满足明确停止门，因此未 sweep block、未改 workspace、未尝试 scatter-max 或 fused top-1。

## Map equivalence

- 随机图、边界图、7 张实际 ROI 均比较 photometric、small_contrast、dark_blob residual。
- 7 张 key 图另外比较最终 fused anomaly map。
- 全部 `mean abs delta=0`、`p99 abs delta=0`、`max delta=0`；max location 记录为首个零差异位置，解释为 bitwise exact。
- `map_equivalence.json` checks 全为 true，baseline/candidate fallback 均为 0。

## 完整候选与分类回归

P6-A baseline 与 P6-C candidate 使用相同图片列表、相同进程入口和相同正式环境；baseline profile 为未修改的 `fast_5070_candidate.yaml`，candidate 为独立 P6-C profile。分类 crop 在 candidate timing 关闭后 materialize。

| set | P6-A -> P6-C proposals | bbox min IoU | score max abs delta | classifier background/top1/top3 | non-background missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| key | 446 -> 446 | 1.0 | 0 | 1.0 / 1.0 / 1.0 | 0 |
| raw300 | 18405 -> 18405 | 1.0 | 0 | 1.0 / 1.0 / 1.0 | 0 |
| raw500 | 30879 -> 30879 | 1.0 | 0 | 1.0 / 1.0 / 1.0 | 0 |

完整集合的 candidate_online p50 gain 分别为 key `16.596 ms`、raw300 `4.678 ms`、raw500 `8.481 ms`。三组 p90 均未恶化；raw300 p99 单组波动约 `+9.684 ms`，key/raw500 p99 均改善，因此判定为非系统性恶化。正式阶段收益仍采用预先固定 40 图的新鲜 A/B `20.024 ms`。

## 产物

- `runs/p6c_exact_kernel_fusion/preflight.json`
- `runs/p6c_exact_kernel_fusion/ablation_summary.csv`
- `runs/p6c_exact_kernel_fusion/timing_summary.json`
- `runs/p6c_exact_kernel_fusion/map_equivalence.json`
- `runs/p6c_exact_kernel_fusion/proposal_diff_vs_p6a.json`
- `runs/p6c_exact_kernel_fusion/bbox_diff_vs_p6a.json`
- `runs/p6c_exact_kernel_fusion/score_diff_vs_p6a.json`
- `runs/p6c_exact_kernel_fusion/classifier_regression.json`
- `runs/p6c_exact_kernel_fusion/fallback_summary.json`
- `runs/p6c_exact_kernel_fusion/overlay_review/selection.json`
- `runs/p6c_exact_kernel_fusion/acceptance_summary.json`
- `runs/p6c_exact_kernel_fusion/benchmark_fps_p6a_fresh.json`
- `runs/p6c_exact_kernel_fusion/benchmark_fps.json`
- `runs/p6c_exact_kernel_fusion/validation/{key_set,raw300,raw500}/`

## 验证

- `python scripts/p6c_compare_kernel_fusion.py --only p6a_baseline`：修改前 P6-A 新鲜 40 图 baseline 完成，2274 proposals，fallback=0。
- `python scripts/p6c_compare_kernel_fusion.py --only c1_shared_gray c1_gpu_aux_fusion c1_combined`：完成，全部 proposal rows exact，C1 combined p50 gain `20.024 ms`。
- `python scripts/p6c_preflight_kernel_toolchain.py`：完成，C2/C3 均为 `skipped_by_c1_gate`，environment_modified=false。
- `python scripts/p6c_check_map_equivalence.py`：通过，max delta `0`。
- `python scripts/p4_validate_fast_profile.py ... --image-list runs/validation_sets/key_set.txt ... --classify --keep-overlays`：通过，`446 -> 446`。
- 同命令 raw300：通过，`18405 -> 18405`。
- 同命令 raw500：通过，`30879 -> 30879`。
- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1` 分别使用 P6-A/P6-C profile：通过，`122.114 -> 113.588 ms`。
- `python -m pytest -q --basetemp runs/pytest_tmp`：通过，`78 passed`。
- `python -m ruff check src scripts tests`：通过。
- `git diff --check`：通过。

完整 pytest 首轮发现两个测试桩向后兼容问题：旧 monkeypatch 私有函数签名未接收新关键字，以及 `object.__new__` 桩缺少新观测属性。修复为默认路径保留旧调用签名、观测字段使用安全默认值后，定向 `8 passed`，完整回归 `78 passed`。

## 最终判定

`runs/p6c_exact_kernel_fusion/acceptance_summary.json` 的所有 checks 为 true，decision=`pass`。目标 commit：

```text
perf(p6c): 融合等价辅助图与异常图内核
```

目标 tag：

```text
p6c-exact-kernel-fusion-pass
```
