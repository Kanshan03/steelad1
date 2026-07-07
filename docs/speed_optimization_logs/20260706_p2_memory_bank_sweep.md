# P2 memory bank compression sweep

## Summary

- 做了什么：新增 memory bank 压缩 sweep 脚本，完成 `5913 -> 4096 -> 2048 -> 1024` 四档实验。
- 没做什么：未默认启用任何压缩 bank；未改变原始 `artifacts/memory_bank/memory_bank.pt`；未做 backbone INT8。
- 影响范围：新增实验 bank 到 `artifacts/memory_bank/p2_sweep/`，新增 sweep run 到 `runs/p2_memory_bank_sweep/`。

## Code Changes

- 主要文件：`scripts/p2_memory_bank_sweep.py`、`scripts/benchmark_fps.ps1`、`scripts/demo_batch.ps1`、`scripts/demo_leader_batch.ps1`。
- 新增配置/CLI：PowerShell 入口新增可选 `-MemoryBank`，默认仍是原始 bank；sweep 支持 `--targets`、`--method`、`--warmup`、`--repeats`。
- 兼容/回退路径：默认 demo/benchmark 不传 `-MemoryBank` 时行为与 P1 完全一致。

## Benchmarks

### Before

- 分支/commit：`speed-optimization-p2` / 原始 `5913` memory bank
- benchmark 命令：`python scripts/p2_memory_bank_sweep.py --targets 5913,4096,2048,1024 --warmup 2 --repeats 10`
- 关键耗时：`5913` candidate no-save `350.804 ms/张`，单图候选 `32`。
- 7 图候选数：`445`。
- 分类耗时：sweep 不跑分类，固定 demo 单独验证。

### After

- 分支/commit：`speed-optimization-p2` / working tree
- sweep 摘要：`runs/p2_memory_bank_sweep/sweep_summary.json`
- `4096`：candidate no-save `330.028 ms/张`，单图候选 `33`，7 图候选 `405`。
- `2048`：candidate no-save `327.180 ms/张`，单图候选 `27`，7 图候选 `358`。
- `1024`：candidate no-save `324.965 ms/张`，单图候选 `28`，7 图候选 `392`。

## Recall / Output Check

- proposal_count 变化：`5913=445`、`4096=405`、`2048=358`、`1024=392`；压缩后候选数明显变化，不满足默认启用条件。
- top score 分布：
  - `5913`: `min 0.818306 / p50 0.982535 / p90 1.458236 / p99 2.173785 / max 3.342539`
  - `4096`: `min 0.881538 / p50 1.034845 / p90 1.497791 / p99 2.190383 / max 3.396323`
  - `2048`: `min 0.876285 / p50 1.069082 / p90 1.590615 / p99 2.195491 / max 3.397852`
  - `1024`: `min 0.868843 / p50 1.041235 / p90 1.547056 / p99 2.182826 / max 3.394342`
- 关键 overlay 抽查：相对 `5913` baseline，平均 overlay mean_abs 为 `4096=3.961`、`2048=5.208`、`1024=7.794`，changed_pixel_ratio 约 `0.703~0.744`。
- 分类 top-1/top-3 一致性：sweep 不跑分类；压缩 bank 改变候选集，不能用同一 proposal_id 直接声明分类一致。

## Risks

- 召回风险：压缩收益只有约 `6%~7%` candidate no-save，但 7 图候选数最多下降 `87`，召回风险高。
- 误检风险：score 分布整体抬高，阈值和候选数量都可能需要重新标定。
- 工程风险：当前使用 `seeded_random` 子集作为前置 sweep；若后续尝试 coreset 压缩，仍必须按同一口径重跑固定 7 图、normal_val、synthetic hit 和人工关键样例。
- Backbone INT8 风险：不能复用这些 bank 直接上线；INT8 backbone 改变 feature distribution，必须重建 memory bank 并重新标定阈值。

## Next

- 下一步：不建议直接启用 4096/2048/1024；若速度目标仍不足，先在有标签/人工关键样例集上评估 coreset 压缩，而不是随机子集。
- 阻塞项：缺 normal_val/synthetic hit 的标签化验收结果，当前只能作为固定 7 图实验基线。
