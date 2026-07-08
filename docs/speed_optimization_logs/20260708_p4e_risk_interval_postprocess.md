# P4-E risk interval postprocess

## Summary

- 做了什么：新增显式实验 profile `configs/profiles/fast_5070_candidate_risk_interval.yaml`，在 postprocess 阶段启用 risk intervals，并保留 `fast_5070_candidate.yaml` 与 `configs/default.yaml` 不变。
- 做了什么：`connected_components` 和 `dark_blob` 支持按横向 risk interval 局部运行；interval 为空时支持 fallback full ROI；bbox 仍映射回原图坐标。
- 做了什么：risk columns 来自 fused map、photometric map、small_contrast map、dark residual column；为保证召回，额外把 final threshold columns 和 dark threshold columns 并入 interval。
- 没做什么：未关闭 photometric / small_contrast / dark_blob；未启用 P3-C tile refine；未压缩 memory bank；未启用 backbone INT8；未切换 YOLO/RT-DETR 或监督检测器。
- 判定：`rejected`。召回验证稳定，但 candidate no-save `125.560 ms/张`，未达到 P4-E 保守目标 `100~120 ms/张`。

## Baseline

- 分支/commit：`speed-optimization-p4d-fast-profile-validation` / `e801575` 前后稳定 fast profile 验证结果。
- baseline speed：P4 fast profile candidate no-save 约 `121 ms/张`。
- P4-D 扩样结论：key set `446 -> 446`，raw_300 `18405 -> 18405`，raw_500 `30879 -> 30879`，non-background missed 均为 `0`；synthetic watchlist 有 1 个低置信非主候选 missed，已人工确认。

## After

- 分支：`speed-optimization-p4e-risk-interval-postprocess`
- profile：`configs/profiles/fast_5070_candidate_risk_interval.yaml`
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`
- candidate no-save：`125.560 ms/张`，`7.964 FPS`
- core anomaly map：`97.852 ms/张`
- proposal postprocess：`27.708 ms/张`
- proposal_count：单图 benchmark `31`
- fallback：`fallback_count=0`，`profile_invalid_for_speed=false`

## Stage Profile

- `aux_photometric_ms`: `12.310`
- `aux_small_contrast_ms`: `26.064`
- `risk_interval_ms`: `5.568`
- `threshold_ms`: `6.821`
- `cc_ms`: `4.365`
- `dark_blob_ms`: `10.338`
- benchmark 图 risk intervals：`[[253, 675], [805, 1800]]`，coverage `91.6%`

## Output Consistency

| set | images | proposal baseline -> candidate | nb missed | bbox min IoU | main bbox min IoU | bg match | fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| key_set | 7 | 446 -> 446 | 0 | 1.000 | 1.000 | 100% | 0 |
| raw_300 | 300 | 18405 -> 18405 | 0 | 0.857 | 1.000 | 99.9946% | 0 |
| synthetic_watchlist | 2 | 160 -> 160 | 1 | 1.000 | 1.000 | 100% | 0 |

- synthetic watchlist：`Rolling_Mark_00364_p79` 仍为 P4-D 已记录的低置信非主候选 missed；未进一步增加。
- root summary：309 张汇总，proposal `19011 -> 19011`，delta `0`，candidate fallback `0`。

## Outputs

- `runs/p4e_risk_interval_postprocess/benchmark_fps.json`
- `runs/p4e_risk_interval_postprocess/stage_profile.json`
- `runs/p4e_risk_interval_postprocess/validation_summary.json`
- `runs/p4e_risk_interval_postprocess/proposal_diff_vs_baseline.json`
- `runs/p4e_risk_interval_postprocess/bbox_diff_vs_baseline.json`
- `runs/p4e_risk_interval_postprocess/score_diff_vs_baseline.json`
- `runs/p4e_risk_interval_postprocess/classifier_diff_vs_baseline.json`
- `runs/p4e_risk_interval_postprocess/overlay_review/`

## Validation

- `powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`：通过，`125.560 ms/张`，fallback `0`。
- `powershell -ExecutionPolicy Bypass -File scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209" -ReviewMode`：通过，固定 7 图 proposals `446`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/key_set.txt --out-dir runs/p4e_risk_interval_postprocess/key_set --keep-overlays --classify`：通过，`446 -> 446`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/raw_stratified_300.txt --out-dir runs/p4e_risk_interval_postprocess/raw_300 --keep-overlays --classify`：通过，`18405 -> 18405`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/p4e_risk_interval_postprocess/synthetic_low_conf_watchlist.txt --input-dir data/test_pasted_defects --out-dir runs/p4e_risk_interval_postprocess/synthetic_watchlist --keep-overlays --classify`：通过，watchlist 未进一步变差。
- `python -m pytest -q`：因系统 Temp 目录 `C:\Users\kans\AppData\Local\Temp\pytest-of-kans` 权限拒绝，出现 2 个 setup errors；同一环境使用 `python -m pytest -q --basetemp runs/pytest_tmp` 重跑通过，`73 passed in 5.01s`。
- `python -m ruff check src scripts tests`：通过，`All checks passed!`。
- `git diff --check`：通过。

## Decision

- 判定：`rejected`
- rejected 原因：速度收益不足。risk interval 保守化后能保持 key/raw_300 召回，但 no-save `125.560 ms/张` 慢于 P4-E `100~120 ms/张` 保守目标，且相对 P4-D 当前约 `121 ms/张` 没有正收益。
- tag：`p4e-risk-interval-postprocess-rejected`

## Risks

- 召回风险：key/raw_300 non-background missed 为 `0`；watchlist 未进一步变差。但该策略依赖 threshold columns 和 dark threshold columns 并入 interval，实际覆盖在单图上达到 `91.6%`，局部化空间有限。
- 速度风险：dark_blob 为保持 full residual 阈值语义需要预计算 dark residual，抵消 CC 局部化收益。
- 部署风险：实验 profile 显式启用，`configs/default.yaml` 和 `fast_5070_candidate.yaml` 未改变，可直接回滚到 P4-D fast profile。

## Next

- 不建议合入作为 fast 性能路径。
- 下一步若继续冲 80~100ms，应优先做 small_contrast torch morphology kernel 优化或 dark_blob 单次 batched interval kernel，而不是继续扩大 risk interval 规则。
- 若坚持 risk interval，需新增 dark_blob residual 的 batched GPU interval 实现，避免多个 torch/cv2 调用导致 overhead 超过 CC 节省。
