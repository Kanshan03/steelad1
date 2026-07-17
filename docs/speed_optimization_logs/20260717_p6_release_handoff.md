# P6 Candidate Pipeline Release Handoff

## 结论与 Git 定位

- 决策：`release ready`。
- base tag / base commit：`p6d-candidate-pipeline-pass` /
  `465e0f8d9407433365d8a7e52f549bf98e0f7870`。
- branch：`speed-optimization-p6-release-handoff`。
- release commit：本日志所在 branch tip；由 `p6-candidate-pipeline-release-ready^{commit}` 唯一解析。
- release tag：`p6-candidate-pipeline-release-ready`。
- P6-E：`deferred / not started`；未执行宽图测试。

P6-A、P6-C、P6-D 均为 P6-D 的祖先路径；P6-B rejected commit 不在 P6-D 祖先路径中。
`speed-optimization-p6b-trt-buffer-sync` 和 `p6b-trt-buffer-sync-rejected` 被保留为 rejected
证据，未合入稳定实现。

## 部署入口

- 新增 `scripts/demo_pipeline_candidate.ps1`，复用并扩展
  `scripts/demo_candidate_stream.py`。
- 支持 `ImageIds`、`ImagePaths`、`InputDir`、`OutDir`、`PythonExe`、
  `NoTrtFallback`、`Classify`、`OpenResult`。
- 默认 profile：`configs/profiles/p6d_5070_candidate_stream.yaml`。
- 默认只输出 proposals、batch summary、run metadata、pipeline timing summary 和 fallback
  summary；不输出 heatmap、mask、crop JPG、overlay 或 boxed overlay。
- 分类按 manifest 的 `crop_bbox_xyxy` 重读原图并构造内存 crop，复用现有 pyd/PyTorch
  适配路径；不启用 pyd TensorRT，不保存全量 crop JPG。

## 实际执行命令

```powershell
scripts/demo_pipeline_candidate.ps1 -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p6_release_handoff/fixed7_candidate -NoTrtFallback -Warmup 1
scripts/demo_pipeline_candidate.ps1 -ImageIds 1016,1040,1042,1090,1139,1188,1209 -OutDir runs/p6_release_handoff/fixed7_classified -NoTrtFallback -Classify -Warmup 1
$paths = Get-Content runs/validation_sets/raw_stratified_300.txt
scripts/demo_pipeline_candidate.ps1 -ImagePaths $paths -OutDir runs/p6_release_handoff/raw300_candidate -NoTrtFallback -Warmup 1
C:\Users\kans\.conda\envs\steelad-trt\python.exe -m pytest -q --basetemp runs/pytest_tmp
C:\Users\kans\.conda\envs\steelad-trt\python.exe -m ruff check src scripts tests
git diff --check
```

正式 benchmark 命令见 `docs/fast_profile_deployment_guide.md`；本 handoff 不重新定义或替换
P6-D 已通过的 raw500 正式结果。

## Candidate 与 classifier smoke

- 固定 7 图：`446` proposals；与 P6-C/P6-D reference manifest 逐行 exact。
- bbox exact、score exact、proposal 顺序 exact。
- `classified_proposals.jsonl` 字段集合与 reference exact，446 行均成功分类。
- classifier background、top1、top3：全部 exact。
- reference non-background proposals：`359`；non-background missed：`0`。
- classifier input mode：`in_memory`；file fallback：`false`；pyd TensorRT：`false`。
- crop JPG 与其他图片产物：`0`。
- raw300：`300` 图、`18405` proposals；逐行与 P6-C reference exact，顺序 exact。

验证产物：

- `runs/p6_release_handoff/fixed7_compatibility.json`
- `runs/p6_release_handoff/raw300_compatibility.json`
- `runs/p6_release_handoff/fixed7_candidate/`
- `runs/p6_release_handoff/fixed7_classified/`
- `runs/p6_release_handoff/raw300_candidate/`

## Fallback 与测试

- fixed7 candidate / fixed7 classified / raw300：`fallback_count=0`。
- `degraded_fast_path=false`。
- `profile_invalid_for_speed=false`。
- pytest：`90 passed in 6.52s`。
- ruff：`All checks passed!`。
- `git diff --check`：通过。
- `docs/0708gpt.md` 保持 untracked，未修改、未提交。

## 正式速度与资源口径

- P6-C sequential candidate：`6.757 FPS`。
- P6-D pipeline steady-state candidate：`10.120 FPS`。
- pipeline service latency p50/p90/p99：`150.051 / 179.331 / 240.123 ms`。
- pipeline end-to-end latency 单独报告；raw500 p50/p90/p99：
  `195.180 / 228.103 / 287.383 ms`。
- 分类、review、画框和图片落盘均不包含在 `10.120 FPS` 内。
- fallback 或 degraded 结果不得按 P6-D fast 速度汇报。
- RTX 5070、当前 `2048x512` 数据资源结果：GPU 利用率均值 `73.08%`、system CPU
  均值 `73.98%`、peak RSS 约 `2069.58 MB`、torch peak VRAM 约 `409.61 MB`。
- 1000 张稳定性：通过。

## 推送结果

- remote：`origin = https://github.com/Kanshan03/steelad1.git`。
- 非 force、非历史改写；推送 P6-A/B/C/D 分支、本 handoff 分支，以及要求的 6 个 tags。
- `git push --atomic`：成功。
- 推送后使用 `git ls-remote --heads --tags origin '*p6*'` 核对 branch/tag commit 指向：一致。

## 回滚

- P6-C sequential：`git switch --detach p6c-exact-kernel-fusion-pass`，使用
  `configs/profiles/p6c_5070_candidate.yaml` 和 benchmark 的 `--mode sequential`。
- P4-D stable：`git switch --detach p4d-fast-profile-validation-pass`，使用该 tag 中的
  `scripts/demo_fast_candidate.ps1`。
- 返回 release：`git switch speed-optimization-p6-release-handoff`。

完整命令和 fallback gate 见 `docs/fast_profile_deployment_guide.md`。
