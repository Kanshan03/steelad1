# P4-D fast profile validation

## Summary

- 做了什么：从 `p4c-fast-validation-runner-pass` 创建 `speed-optimization-p4d-fast-profile-validation`，对 `configs/profiles/fast_5070_candidate.yaml` 做扩样 baseline vs fast 验证，并汇总根目录报告。
- 做了什么：小修 `scripts/build_validation_lists.py`，让本阶段固定 key set 可直接运行，并补充 `wide_large.txt`。
- 做了什么：新增 `scripts/p4d_collect_validation_report.py`，把各验证子集汇总到 `runs/p4d_fast_profile_validation/` 根目录。
- 没做什么：未修改 `configs/default.yaml`；未修改候选生成语义；未切换 YOLO/RT-DETR；未启用 compressed memory bank、P3-C tile strategy 或 backbone INT8。
- 影响范围：验证列表、验证报告和日志；推理主链路无算法改动。

## Environment

- Python 环境：`C:\Users\kans\.conda\envs\steelad-trt\python.exe`
- Python：`3.10.20`
- PyTorch：`2.9.0+cu130`
- TensorRT：`11.1.0.106`
- OpenCV：`4.13.0`
- 说明：base `python` 是 Python 3.13 且缺少 `cv2`，正式验证使用 `steelad-trt` 环境执行同一批 `python ...` 命令。

## Baseline

- 分支/commit：`speed-optimization-p4c-fast-validation-runner` / `e0992c1` (`p4c-fast-validation-runner-pass`)
- baseline profile：`configs/profiles/formal_5070_recall.yaml`
- candidate profile：`configs/profiles/fast_5070_candidate.yaml`
- classifier：`ImageClassifier/maxvit_tiny_tf_224.pt` + `ImageClassifier/maxvit_tiny_tf_224_all_classes.json`，37 类当前配置。
- 说明：沿用 P4-C 验证脚本默认口径，baseline 记录 formal profile，同时对齐 speed-neutral backend 覆盖项用于隔离 fast profile 后处理差异；未使用 `--strict-baseline-profile`。

## Validation Sets

- key_set：7 张，`1016,1040,1042,1090,1139,1188,1209`
- raw_stratified_300：300 张，从 raw_unlabeled 2415 张中按 proposal count、top score、dark_blob trigger、ROI width、edge proximity、classifier class 分层抽样。
- raw_stratified_500：500 张，同上。
- normal_val：27 张，来自已有 `runs/formal_data_index/normal_val.jsonl`。
- synthetic_val：1060 张，来自已有 `runs/formal_data_index/synthetic_val.jsonl`。
- wide_large：50 张，仓库中存在 2048px 宽图，按 width/height 选取。

## Output Consistency

| set | images | proposal baseline -> fast | delta | all bbox min IoU | main bbox min IoU | max center px | bg/top1/top3 | nb missed | extra nb | fallback |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| key_set | 7 | 446 -> 446 | 0 | 1.000 | 1.000 | 0.0 | 100% / 100% / 100% | 0 | 0 | 0 |
| raw_300 | 300 | 18405 -> 18405 | 0 | 0.857 | 1.000 | 1.0 | 99.9946% / 99.9946% / 99.9946% | 0 | 0 | 0 |
| raw_500 | 500 | 30879 -> 30879 | 0 | 0.857 | 1.000 | 1.0 | 99.9968% / 99.9968% / 99.9968% | 0 | 0 | 0 |
| normal_val | 27 | 2160 -> 2160 | 0 | 1.000 | 1.000 | 0.0 | 100% / 100% / 100% | 0 | 0 | 0 |
| synthetic_val | 1060 | 73792 -> 73792 | 0 | 0.500 | 1.000 | 4.5 | 100% / 100% / 100% | 1 | 1 | 0 |
| wide_large | 50 | 1152 -> 1152 | 0 | 1.000 | 1.000 | 0.0 | 100% / 100% / 100% | 0 | 0 | 0 |

- 汇总：1944 次验证样本计数，baseline/candidate proposal `126834 -> 126834`，delta `0`。
- 主候选 bbox：min IoU `1.0`，max center distance `0 px`。
- 全量 proposal bbox：min IoU `0.5`，来自 synthetic_val 的低置信微小框；主候选不受影响。
- score drift：top score relative delta mean `9.76e-08`，p99 `9.74e-06`，max `2.09e-05`。
- classifier：background/top-1/top-3 mean per image `99.9987%`。
- fallback：所有 candidate 子集 `fallback_count=0`，`degraded_fast_path=false`，`profile_invalid_for_speed=false`。
- normal_clean：proposal_count delta 全部为 `0`，无系统性暴增。
- synthetic_val：proposal 总数不下降，主候选 hit trend 不下降；存在 1 个低置信非主候选 missed，已人工抽查并列明。

## Synthetic Missed Review

- `Edge_Wire_00164_p54`：baseline bbox `[931,228,940,237]`，class `背景（线缝）`，confidence `0.0362`，candidate bbox `[928,228,940,244]`，属于 background missed/extra 微小框变化。
- `Rolling_Mark_00364_p79`：baseline bbox `[1253,7,1278,36]`，class `线性夹杂1`，confidence `0.0341`，nearest candidate bbox `[948,507,957,512]`，candidate 同图 extra non-background bbox `[948,507,957,512]`，class `起皮1`，confidence `0.0398`。
- 人工抽查：`Rolling_Mark_00364_p79` 是非主候选、分类置信度接近均匀分布，局部 crop 未见明确缺陷；baseline 判为低置信伪阳性，不作为 fast profile 阻塞。
- overlay 目录：`runs/p4d_fast_profile_validation/synthetic_val/overlay_review/missed/`
- 局部 crop：`runs/p4d_fast_profile_validation/Rolling_Mark_00364_missed_crop.png`

## Fast Timing

| set | candidate p50 ms | p90 ms | p99 ms |
| --- | ---: | ---: | ---: |
| key_set | 167.535 | 173.268 | 173.268 |
| raw_300 | 160.282 | 185.232 | 215.947 |
| raw_500 | 161.498 | 184.879 | 228.117 |
| normal_val | 193.131 | 210.295 | 220.865 |
| synthetic_val | 186.847 | 214.683 | 247.805 |
| wide_large | 142.233 | 158.213 | 164.473 |

仅 `fallback_count=0` 的 candidate run 计入上述 fast timing。

## Outputs

- `runs/p4d_fast_profile_validation/validation_summary.json`
- `runs/p4d_fast_profile_validation/per_image_metrics.csv`
- `runs/p4d_fast_profile_validation/proposal_diff_vs_baseline.json`
- `runs/p4d_fast_profile_validation/bbox_diff_vs_baseline.json`
- `runs/p4d_fast_profile_validation/score_diff_vs_baseline.json`
- `runs/p4d_fast_profile_validation/classifier_diff_vs_baseline.json`
- `runs/p4d_fast_profile_validation/missed_candidate_report.jsonl`
- `runs/p4d_fast_profile_validation/extra_candidate_report.jsonl`
- `runs/p4d_fast_profile_validation/overlay_review/`

## Validation

- `python scripts/build_validation_lists.py`：通过，生成 key/raw300/raw500/normal/synthetic/wide_large 列表。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/key_set.txt --out-dir runs/p4d_fast_profile_validation/key_set --keep-overlays --classify`：通过，`446 -> 446`，bbox min IoU `1.0`，classifier `100%`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/raw_stratified_300.txt --out-dir runs/p4d_fast_profile_validation/raw_300 --keep-overlays --classify`：通过，`18405 -> 18405`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/raw_stratified_500.txt --out-dir runs/p4d_fast_profile_validation/raw_500 --keep-overlays --classify`：通过，`30879 -> 30879`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/normal_val.txt --out-dir runs/p4d_fast_profile_validation/normal_val --keep-overlays --classify`：通过，`2160 -> 2160`，non-background missed `0`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/synthetic_val.txt --out-dir runs/p4d_fast_profile_validation/synthetic_val --keep-overlays --classify`：完成，`73792 -> 73792`，主候选 hit trend 不下降；1 个低置信非主候选 missed 已人工确认。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/wide_large.txt --out-dir runs/p4d_fast_profile_validation/wide_large --keep-overlays --classify`：通过，`1152 -> 1152`，non-background missed `0`。
- `python scripts/p4d_collect_validation_report.py --root-dir runs/p4d_fast_profile_validation`：通过，生成根目录汇总报告。
- `python -m pytest -q`：首次因系统 Temp 目录 `C:\Users\kans\AppData\Local\Temp\pytest-of-kans` 权限拒绝失败；使用同一环境重跑 `python -m pytest -q --basetemp runs/pytest_tmp` 通过，`70 passed in 4.86s`。
- `python -m ruff check src scripts tests`：通过，`All checks passed!`。
- `git diff --check`：通过，仅提示 CRLF 工作区转换 warning，无 whitespace error。

## Decision

- 判定：P4-D 通过。
- 上线建议：可将 `fast_5070_candidate.yaml` 作为显式 fast profile 进入下一阶段受控使用；仍不修改 `configs/default.yaml`。
- tag：`p4d-fast-profile-validation-pass`

## Risks

- 召回风险：raw 300/500 和 fixed key set non-background missed 均为 `0`；synthetic_val 存在 1 个低置信非主候选 baseline 伪阳性，已记录 overlay 与 crop。
- 误检风险：normal_val proposal_count delta 为 `0`，未见系统性暴增。
- fallback 风险：candidate 全部 `fallback_count=0`；本次速度未混入 fallback 后结果。
- 部署风险：默认配置未改，回滚仍可使用 `configs/profiles/formal_5070_recall.yaml`。

## Next

- 下一步：进入 P4-E 前，建议把 synthetic low-confidence missed 加入后续 watchlist；如后续扩大 synthetic 分层发现同类非主候选规律性迁移，再单独评估是否需要调整验证匹配口径或候选稳定性。
- 阻塞项：无。
