# P6-B TensorRT buffer / transfer / sync

## 结论

- 判定：rejected。
- base：`p6a-candidate-plan-ready` (`bb9c41d`)。
- branch：`speed-optimization-p6b-trt-buffer-sync`。
- proposal、bbox、score 和分类回归全部通过，fallback_count=`0`。
- 正式 40 张多图组合 A/B 的 candidate_online p50 仅改善 `1.777 ms / 1.16%`，低于 `5 ms / 5%` 验收线，也低于“收益小于 3% 且增加维护复杂度”的 rejected 线。
- 新鲜同图 fast benchmark 为 P6-A `123.135 ms`、P6-B `124.979 ms`，P6-B 慢 `1.50%`；没有用单张热缓存结果宣称收益。
- peak allocated VRAM 从 `374.641 MiB` 降至 `367.946 MiB`，变化 `-1.79%`，满足增长不超过 10%。

## 范围与实现

- `_TensorRTSession` 记录 input/output shape、binding pointer、分配次数和推理次数。
- output 按最大所需 shape 复用一块跨 512/768 session 的共享 storage；shape 变大时清理旧 view 并安全扩容。
- shape 未变化时跳过重复 `set_input_shape()` 和 output shape 查询。
- input/output pointer 未变化时跳过重复 `set_tensor_address()`；pointer 变化时重新 binding，不假设地址永久固定。
- tile CPU buffer 保持 FP32 归一化，device buffer 可直接使用 FP16，H2D 时完成转换，避免后续 FP32 -> FP16 D2D kernel。
- 清点并提供冗余 `.to(...).contiguous()` 跳过实验；该开关收益不可重复，正式 profile 保持关闭。
- non-blocking H2D 与 blocking H2D 单独 A/B；正式 profile保留 P6-A 已有 non-blocking 行为。
- copy stream 单独 A/B，并用 H2D-ready / input-consumed CUDA Event 保护 pinned CPU 和 device input buffer 生命周期；收益跨轮次反转，正式 profile 保持关闭。
- CUDA Graph 未启用。shape 和 pointer 已有计数证据，但 TensorRT workspace pointer 稳定性无法由当前 runtime 证明；CUDA Graph 不是 pass 必要条件。
- 未修改 tile 策略、memory bank、阈值、候选规则、photometric/small_contrast/dark_blob 语义、分类模块、`configs/default.yaml` 或稳定 fast profile。

## 独立 A/B

固定 raw300 前 40 张、多图真实读取、分类不进入计时。每个实验独立实例化 engine，并记录 candidate kernel/online/commit p50/p90/p99、peak allocated VRAM 和 fallback。binding 与冗余输入操作因 pointer/dtype 前置条件采用显式依赖基线，收益来源仍可归因。

| experiment | reference | online p50 / p90 / p99 ms | p50 gain | peak VRAM MiB | fallback |
| --- | --- | ---: | ---: | ---: | ---: |
| P6-A baseline | - | 153.193 / 172.019 / 186.988 | - | 374.641 | 0 |
| output buffer reuse | P6-A | 160.733 / 177.001 / 200.082 | -7.540 ms | 366.696 | 0 |
| shape cache | P6-A | 146.819 / 161.622 / 180.018 | +6.374 ms | 374.516 | 0 |
| binding reuse | output reuse | 151.268 / 170.552 / 198.778 | +9.465 ms | 366.696 | 0 |
| tile device FP16 | P6-A | 152.078 / 164.828 / 191.915 | +1.115 ms | 387.766 | 0 |
| skip redundant input ops | tile FP16 | 155.639 / 166.215 / 189.942 | -3.561 ms | 387.766 | 0 |
| async H2D off | async H2D on | 149.818 / 172.163 / 194.553 | +3.252 ms（off 相对 on） | 374.516 | 0 |
| async H2D on | async H2D off | 153.069 / 173.647 / 199.935 | -3.252 ms | 374.516 | 0 |
| copy stream | async H2D on | 147.844 / 167.518 / 183.517 | +5.225 ms | 374.516 | 0 |
| combined candidate | P6-A | 151.416 / 162.153 / 183.857 | +1.777 ms / 1.16% | 367.946 | 0 |

- 独立实验实际重复运行三轮。copy stream 的相对收益曾为 `+2.57%`、`-0.36%`、`+3.41%`，冗余输入调用也出现正负反转，因此两者不进入正式 profile。
- combined candidate 三轮均仅约 `1~2%`，没有可重复达到 3%，更未达到 `5 ms / 5%`。
- 最终保留在 profile 中的实验开关为 output reuse、shape cache、binding reuse、tile FP16；non-blocking H2D 延续 P6-A 行为。copy stream、冗余输入调用和 CUDA Graph 关闭。

## Shape / binding / pointer 证据

- raw300 每个 scale `301` 次 inference，两个 scale 均仅 `1` 次 set/get shape。
- raw500 每个 scale `501` 次 inference，两个 scale 均仅 `1` 次 set/get shape。
- output pointer 固定后 768 scale output 仅 binding `1` 次；512 scale因 warmup 时共享 storage 扩容重新 binding，共 `2` 次。
- raw500 的 768 input pointer 发生一次可观测变化，代码重新 binding，共 `2` 次；未出现旧 pointer 复用、TensorRT错误或 fallback。
- 跨 scale 共享 output storage 容量为 `28,311,552` 个 FP32 元素。

## 正式 timing

分类仅在每张 candidate timing 结束并生成 crop 后运行，不计入 candidate 数字。

| set | P6-A online p50 / p90 / p99 ms | P6-B online p50 / p90 / p99 ms | p50 delta |
| --- | ---: | ---: | ---: |
| key | 150.852 / 182.465 / 201.123 | 162.322 / 183.060 / 207.377 | +11.469 ms |
| raw300 | 158.452 / 185.356 / 220.911 | 151.772 / 181.243 / 212.366 | -6.680 ms |
| raw500 | 157.863 / 187.064 / 230.557 | 153.013 / 177.540 / 216.003 | -4.850 ms |

- raw300/raw500 p90/p99 改善，key 仅 7 张且恶化；没有系统性 p90/p99 恶化。
- full validation 的 raw300 p50 改善超过 5 ms，但 raw500 仅 `4.850 ms / 3.07%`，40 张独立组合 A/B 仅 `1.16%`，且 hot benchmark 变慢，因此总体不能通过。

## 输出一致性与 fallback

| set | P6-A -> P6-B proposals | bbox min IoU | score max abs delta | non-background missed | fallback |
| --- | ---: | ---: | ---: | ---: | ---: |
| key | 446 -> 446 | 1.0 | 0.0 | 0 | 0 |
| raw300 | 18405 -> 18405 | 1.0 | 0.0 | 0 | 0 |
| raw500 | 30879 -> 30879 | 1.0 | 0.0 | 0 | 0 |

- degraded_fast_path=`false`。
- profile_invalid_for_speed=`false`。
- background/top1/top3 match rate 三套均为 `1.0`。

## 产物

- `runs/p6b_trt_buffer_sync/ablation_summary.csv`
- `runs/p6b_trt_buffer_sync/timing_summary.json`
- `runs/p6b_trt_buffer_sync/proposal_diff_vs_p6a.json`
- `runs/p6b_trt_buffer_sync/bbox_diff_vs_p6a.json`
- `runs/p6b_trt_buffer_sync/score_diff_vs_p6a.json`
- `runs/p6b_trt_buffer_sync/fallback_summary.json`
- `runs/p6b_trt_buffer_sync/acceptance_summary.json`
- `runs/p6b_trt_buffer_sync/benchmark_fps.json`
- `runs/p6b_trt_buffer_sync/validation/{key_set,raw300,raw500}/`

## 验证

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1 -Profile configs/profiles/p6b_5070_candidate.yaml -Output runs/p6b_trt_buffer_sync/benchmark_fps.json`：通过，`124.979 ms`、31 proposals、fallback=0。
- 同命令使用 P6-A fast profile：通过，`123.135 ms`、31 proposals、fallback=0。
- `p4_validate_fast_profile.py` key + classify：通过，`446 -> 446`，bbox/score exact，non-background missed=0。
- `p4_validate_fast_profile.py` raw300 + classify：通过，`18405 -> 18405`，bbox/score exact，non-background missed=0。
- `p4_validate_fast_profile.py` raw500 + classify：通过，`30879 -> 30879`，bbox/score exact，non-background missed=0。
- `python scripts/p6b_finalize_results.py`：通过；一致性、fallback、显存检查为 true，性能检查为 false，decision=rejected。
- `python -m pytest -q --basetemp runs/pytest_tmp`：通过，`77 passed`。
- `python -m ruff check src scripts tests`：通过，`All checks passed!`。
- `git diff --check`：通过，无 whitespace error；仅 LF/CRLF 转换提示。

## 风险与回滚

- output reuse、binding cache 和 copy stream 涉及 pointer 生命周期；单测覆盖重复 shape/allocation/binding，真实 key/raw300/raw500 覆盖 pointer 变化时重新 binding，fallback 保持 0。
- 本阶段收益不达标，不应把 `p6b_5070_candidate.yaml` 替换为稳定 fast profile。
- 所有新开关关闭后回到 P6-A TensorRT backend；稳定部署继续使用 `configs/profiles/fast_5070_candidate.yaml` 或 tag `p6a-candidate-plan-ready`。

## Tag

- 验收结论：rejected。
- 目标 tag：`p6b-trt-buffer-sync-rejected`。
