# P4-C fast validation runner

## Summary

- 做了什么：新增 `scripts/p4_validate_fast_profile.py`，建立 baseline profile 与 fast profile 的自动对比入口，输出 summary、per-image CSV、proposal/bbox/score/classifier diff、missed/extra jsonl 和 `overlay_review/` 分组。
- 做了什么：新增 `scripts/build_validation_lists.py`，生成 key/raw stratified/normal/synthetic 验证列表，并在 raw 分层中纳入 baseline proposal count、top score p90/p99、dark_blob trigger、ROI width、edge proximity、classifier class。
- 没做什么：未修改 `configs/default.yaml`；未修改候选生成阈值；未切换 YOLO/RT-DETR；未启用 compressed memory bank、P3-C tile strategy 或 backbone INT8。
- 影响范围：新增验证脚本和验证日志；候选生成主链路无代码改动。

## Baseline

- 分支/commit：`speed-optimization-p4b-fallback-observability` / `851274f` (`p4b-fallback-observability-pass`)
- benchmark 命令：`powershell -ExecutionPolicy Bypass -File scripts/benchmark_fast_candidate.ps1`
- candidate no-save：`121.450 ms/张`
- fixed 7 图候选：`446 proposals`
- fallback_count：`0`
- classifier：top-1/top-3/background `100%`

## After

- 分支/commit：`speed-optimization-p4c-fast-validation-runner` / working tree
- 新增脚本：
  - `scripts/build_validation_lists.py`
  - `scripts/p4_validate_fast_profile.py`
- 验证列表输出：
  - `runs/validation_sets/key_set.txt`
  - `runs/validation_sets/raw_stratified_300.txt`
  - `runs/validation_sets/raw_stratified_500.txt`
  - `runs/validation_sets/normal_val.txt`
  - `runs/validation_sets/synthetic_val.txt`
- fixed 7 输出目录：`runs/p4c_validate_key_set`
- baseline profile：`configs/profiles/formal_5070_recall.yaml`
- candidate profile：`configs/profiles/fast_5070_candidate.yaml`
- baseline 对齐 P3-E/P4 验收口径：默认只对 baseline 复制 candidate 的 speed-neutral backend 设置（TensorRT/KNN/map rebuild/tile strategy），保留 baseline 的 cv2 aux/dark_blob 语义；如需纯 profile，可用 `--strict-baseline-profile`。

## Output Consistency

- proposal_count diff：fixed 7 `446 -> 446`，delta `0`。
- per-image proposal：`66, 62, 69, 34, 55, 80, 80` 两侧一致。
- bbox diff：matched `446`，min/mean/p50/p90/p99 IoU 均 `1.0`，center distance max `0 px`，area ratio `1.0`。
- score diff：matched score abs delta max `8.1539e-06`，relative error max `7.8303e-06`，top score relative delta max `2.4693e-06`。
- classifier diff：background/top-1/top-3 exact match 均 `446/446 = 100%`。
- missed/extra：`missed_candidate_report.jsonl` 和 `extra_candidate_report.jsonl` 均为空；non-background missed `0`。
- overlay 抽查：`overlay_review/` 已按 `missed`、`extra`、`high-score`、`random` 分组；fixed 7 localization overlay changed_pixel_ratio 均为 `0.0`。
- fallback_count：baseline `0`，candidate `0`。

## Validation

- `python scripts/build_validation_lists.py --key-ids "1016,1040,1042,1090,1139,1188,1209"`：通过，生成 5 个 validation set txt 和 `selection_summary.json`。
- `python scripts/p4_validate_fast_profile.py --image-list runs/validation_sets/key_set.txt --out-dir runs/p4c_validate_key_set --keep-overlays --classify`：通过，fixed 7 `446 -> 446`，bbox min IoU `1.0`，classifier background/top-1/top-3 `100%`，non-background missed `0`。
- `python -m pytest -q`：通过，`70 passed in 5.08s`。
- `python -m ruff check src scripts tests`：通过，`All checks passed!`。
- `git diff --check`：通过。

## Risks

- 召回风险：本阶段只新增验证入口，不修改候选生成实现；baseline 默认 backend 对齐用于复现 P3-E/P4 既定验收口径，纯 formal PyTorch 路径可用 `--strict-baseline-profile` 单独诊断。
- 误检风险：fixed 7 proposal、bbox、classifier 完全一致；raw 300/500、normal、synthetic 仍需 P4-D 扩样验证。
- fallback 风险：fixed 7 baseline/candidate `fallback_count=0`；fallback 元数据已进入 validation summary。
- 部署风险：未修改 `configs/default.yaml`，默认保守路径不变。

## Next

- 下一步：P4-D 对 `raw_stratified_300/500`、`normal_val`、`synthetic_val` 扩样跑同一验证脚本并形成人工 overlay 审查结论。
- 阻塞项：无。
