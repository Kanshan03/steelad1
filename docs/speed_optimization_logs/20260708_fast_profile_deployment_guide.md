# Fast profile deployment guide

## Summary

- 做了什么：新增 `docs/fast_profile_deployment_guide.md`，说明 SteelAD fast profile 的部署、演示、速度口径、输出内容、fallback/回滚和风险。
- 做了什么：区分 candidate no-save benchmark、候选+分类在线算法链路、展示/画框/保存图片脚本链路三种速度口径。
- 没做什么：未修改算法代码；未修改 `configs/default.yaml`；未修改 fast/formal profile。
- 影响范围：仅新增文档和本日志。

## Included Facts

- candidate no-save：P4-B `121.450 ms/张`，P4-A `129.137 ms/张`。
- P4-D raw_300/raw_500 候选阶段约 `0.16s/张`。
- P4-D raw_300/raw_500 候选+分类约 `0.31s/张`。
- fixed/raw300/raw500 non-background missed 为 `0`。
- candidate fallback_count 为 `0`。
- `configs/default.yaml` 保持未修改。

## Commands Documented

- 单图 fast candidate：`scripts/demo_fast_candidate.ps1 -ImageIds "1002"`。
- 批量 fast candidate：`scripts/demo_fast_candidate.ps1 -ImageIds "1016,1040,1042,1090,1139,1188,1209"`。
- review 模式保存 overlay/crop：`scripts/demo_fast_candidate.ps1 -ReviewMode`。
- benchmark fast candidate：`scripts/benchmark_fast_candidate.ps1`。
- fallback/回滚：`scripts/demo_batch_images.py --profile configs/profiles/formal_5070_recall.yaml`。

## Output Scope

- 在线算法链路包含读图、ROI、候选、in-memory crop、分类、JSON。
- 在线算法链路不包含画框、heatmap、mask、crop jpg 落盘。
- review 模式用于保存 crop、mask、heatmap、overlay 和 boxed/localization overlay。

## Risks

- synthetic_val 有 1 个低置信非主候选 missed，需要生产现场继续观察。
- fast profile 仍需在生产现场继续观察低置信非主候选、边部缺陷和 dark_blob 触发样本。
- fallback 后结果不能按 fast profile 速度口径汇报，必须单独标注 formal/fallback 口径。

## Validation

- `Test-Path docs/fast_profile_deployment_guide.md`：通过，返回 `True`。
- `Test-Path docs/speed_optimization_logs/20260708_fast_profile_deployment_guide.md`：通过，返回 `True`。
- `Test-Path scripts/demo_fast_candidate.ps1; Test-Path scripts/benchmark_fast_candidate.ps1; Test-Path scripts/demo_batch_images.py`：通过，全部返回 `True`。
- `git diff --check`：通过，仅有 Git 的 LF/CRLF 工作区转换 warning，无 whitespace error。

## Next

- 下一步：提交文档变更。
- 阻塞项：无。
