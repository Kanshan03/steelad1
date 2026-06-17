# 可直接发给网页 GPT 的绘图/汇报提示

请根据下面材料，为一个工业带钢表面缺陷候选区域生成系统绘制技术图和结果汇总图。系统名称是 SteelAD。

## 1. 系统定位

SteelAD 是一个 Windows 原生、召回优先的带钢表面缺陷候选区域生成系统。

输入是 2048x512 灰度带钢 JPG 图像。系统不直接做最终缺陷类型判定，只负责输出可疑区域候选框、候选 crop、mask、heatmap、原图 overlay 和 manifest。后续由外部 `ImageClassifier` 对 crop 做缺陷/背景和缺陷类型分类。

核心原则：

- 宁可多出候选给分类器判断，也不能漏掉明显缺陷。
- 候选框仍要保持可解释，不能把视觉上分开的缺陷随便合并。
- 左右黑色背景必须通过 ROI 过滤，不应产生候选。

## 2. 请画图 1：整体算法架构图

请画一个从左到右的工业视觉算法架构图，包含这些节点和箭头：

1. 输入：2048x512 灰度钢带图像。
2. 灰度读取与有效钢带 ROI 检测，去掉左右黑边。
3. 横向多尺度切片：512x512、768x512。
4. WideResNet50-2 特征提取器。
5. CutPaste + APC 训练得到的特征适配权重。
6. Patch embedding。
7. normal-only PatchCore memory bank。
8. Chunked L2 KNN 距离。
9. Patch anomaly map。
10. 辅助灰度异常图：
    - photometric dark/bright map。
    - small local contrast map。
11. 融合 anomaly map。
12. 分位数阈值、连通域、保守膨胀、NMS。
13. 局部暗斑补框模块：
    - 灰度局部背景估计。
    - `max(background - gray, 0)` 暗残差。
    - 高分位/最小对比度阈值。
    - 小尺度形态学闭运算。
    - 连通域过滤。
    - 只替换被覆盖的碎片，不合并相邻独立响应。
14. 输出原图坐标 raw bbox。
15. 自适应 crop padding。
16. 输出 crops、masks、heatmaps、overlays、`proposals.jsonl`。
17. 外部 `ImageClassifier` 或 timm fallback 分类。
18. 输出 `classified_proposals.jsonl`、review reports、boxed overlays。

图风格要求：

- 工业质检/计算机视觉风格。
- 信息密度适中，适合放进技术方案或汇报 PPT。
- 使用清晰模块框和箭头。
- 不要做营销海报风。

## 3. 请画图 2：训练与数据流图

请画训练和数据隔离流程图，强调 memory bank 只使用人工确认正常图。

数据源：

- `normal_clean`：人工确认正常图。划分为 train/val。只有 normal train 进入 PatchCore memory bank。
- `raw_unlabeled`：未标注原始图。用于域预训练和正式推理，不进入 memory bank。
- `test_pasted_defects`：贴图/合成缺陷。用于 APC 异常训练和弱标定，不进入 memory bank。

训练流程：

1. 数据索引与 deterministic split。
2. CutPaste 钢带域预训练，输出 `backbone_cutpaste.pt`。
3. APC 特征适配训练，输出 `apc_feature_adapter.pt`。
4. PatchCore 使用 normal train 构建 `memory_bank.pt`。
5. raw unlabeled 批量推理生成候选。
6. 外部分类器分类 crop。
7. 生成 review 包和全图画框 overlay。

请在图上突出：

- 防数据泄露：memory bank 只来自 `normal_clean/train`。
- SteelAD 负责候选生成，ImageClassifier 负责类别判断。

## 4. 请画图 3：局部暗斑补框算法图

背景：在调试 `1018.jpg` 时，右侧有大块深色缺陷，普通热图候选只框到一部分。尝试全局大闭运算会导致框过大，尝试相邻候选合并会把左边独立响应合并进来。因此最终采用局部灰度/形态学暗斑补框。

请画局部暗斑补框流程图：

1. 输入有效 ROI 内灰度图。
2. Gaussian blur 估计局部背景。
3. 计算暗残差：`dark_residual = max(background - gray, 0)`。
4. 阈值：`max(contrast_quantile, min_contrast)`。
5. 小尺度 morphology close。
6. connected components。
7. 按 area、width、height、aspect ratio、fill ratio、mean/peak contrast 过滤。
8. 输出暗缺陷本体候选框。
9. 若原热图碎片大部分被该补框覆盖，则用补框替换碎片。
10. 若邻近响应没有被大比例覆盖，则保留为独立候选，不做合并。

核心说明：

- 目标是补完整深色缺陷本体。
- 不是全局合并候选。
- 不是把相邻响应硬合成一个大框。

## 5. 关键测试结果数据

### 环境

| 项目 | 值 |
|---|---|
| OS | Windows 原生 |
| Python | 3.10.20 |
| PyTorch | 2.9.0+cu130 |
| Torchvision | 0.24.0+cu130 |
| CUDA runtime | 13.0 |
| GPU | NVIDIA GeForce RTX 5070 |

### 数据索引

| Split | Count |
|---|---:|
| normal_train | 110 |
| normal_val | 27 |
| raw_unlabeled | 2415 |
| synthetic_train | 4240 |
| synthetic_val | 1060 |
| bad_images | 0 |

### 训练结果

CutPaste 预训练：

- 40 epochs。
- epoch 1 loss: 0.24562373124139653。
- epoch 40 loss: 0.028032949070419748。
- checkpoint: `artifacts/checkpoints/backbone_cutpaste.pt`。

APC 特征适配训练：

| Metric | Epoch 1 | Epoch 80 |
|---|---:|---:|
| loss_total | 0.5076621120204012 | 0.02076522076572731 |
| loss_cls | 0.4610974611556333 | 0.006992273613590272 |
| loss_seg | 0.031144624523860225 | 0.0024781658035251024 |
| loss_rec | 0.07710013322344741 | 0.0564739061529754 |

PatchCore memory bank：

- memory vectors: 5913。
- embedding dim: 1536。
- source: normal_train_only。
- normal train image count: 110。
- artifact: `artifacts/memory_bank/memory_bank.pt`。

### 标定结果

弱标定结果：

- global_quantile: 0.999。
- min_area_px: 96。
- min_peak_score: 0.55。
- normal_avg_proposals: 2.75。
- synthetic_avg_proposals: 2.54。
- synthetic_image_hit_rate: 1.0。

说明：由于贴图缺陷没有真实 mask/bbox，这里是弱标定，主要用候选数量和 synthetic image hit rate 判断。

### 正式 raw_unlabeled 推理 V2

Run: `runs/formal_raw_unlabeled_infer_v2`

| 指标 | 值 |
|---|---:|
| images | 2415 |
| manifest rows | 18003 |
| non-empty proposals | 17947 |
| empty records | 56 |
| avg proposals/image | 7.4315 |
| classifier background proposals | 971 |
| classifier non-background proposals | 16976 |
| failed classifier images | 0 |
| manifest validation | valid=True |

### 分类器输出 Top 类别

注意：这是召回优先候选经过分类器后的预测统计，不是人工最终真值。

| 类别 | 是否背景 | 候选数 | 图像数 | 平均置信度 |
|---|---:|---:|---:|---:|
| 线性夹杂2 | False | 6886 | 2018 | 0.6025 |
| 划伤亮 | False | 4999 | 1884 | 0.7027 |
| 线性夹杂3-气孔脱皮 | False | 2153 | 1421 | 0.7180 |
| 划伤暗 | False | 1547 | 982 | 0.6149 |
| 背景白斑 | True | 872 | 517 | 0.7714 |
| 线性夹杂边部 | False | 278 | 254 | 0.4955 |
| 三类脱皮 | False | 266 | 242 | 0.5756 |
| 刮伤-亮划伤 | False | 209 | 195 | 0.5308 |
| 卷曲痕 | False | 207 | 191 | 0.4841 |

### 局部暗斑补框 Debug 结果

Run: `runs/debug_recall_50_v5_dark_blob`

| 指标 | 值 |
|---|---:|
| images | 50 |
| proposal rows | 3020 |
| avg rows/image | 60.4 |
| min rows/image | 22 |
| max rows/image | 80 |

关键图 `1018.jpg`：

| Candidate | Raw bbox | Score | Padding | Expanded crop bbox |
|---|---|---:|---:|---|
| 1018_p00 | [1728, 81, 1772, 155] | 1.911767122480604 | 58 | [1670, 23, 1800, 213] |
| 1018_p02 | [1635, 96, 1733, 153] | 0.9854832053184508 | 80 | [1555, 16, 1800, 233] |

解释：

- `1018_p00` 是右侧深色缺陷本体的局部暗斑补框。
- `1018_p02` 是左侧独立热图响应，没有被合并进右侧缺陷框。
- 这说明当前方法解决的是“深色缺陷本体框不完整”，不是做全局候选合并。

## 6. 代码质量结果

最新验证：

```powershell
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m ruff check src tests
C:\Users\kans\.conda\envs\steelad-cu130\python.exe -m pytest -q
```

结果：

- Ruff: All checks passed。
- Pytest: 40 passed。

## 7. 希望最终输出

请基于以上内容输出：

1. 一张整体算法架构图。
2. 一张训练/数据流图。
3. 一张局部暗斑补框算法图。
4. 一张测试结果摘要图或表格图。
5. 如果适合，给出适合放 PPT 的中文标题和图注。
