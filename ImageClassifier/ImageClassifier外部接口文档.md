# ImageClassifier 外部接口文档

## 1 模块概述

| 项目 | 说明 |
|:--|:--|
| 模块名称 | `image_classifier` |
| 依赖库 | `torch`, `torchvision`, `Pillow` |
| 可选依赖 | `onnxruntime-gpu`（ONNX Runtime 推理）、`tensorrt`（TensorRT 推理） |
| Python 版本 | ≥ 3.8 |
| 用途 | 本地 PyTorch 图像分类推理 |
| 分发格式 | `.pyd` |

---

## 2 安装与引用

### 2.1 依赖安装

```bash
# 必需依赖
pip install torch torchvision Pillow

# 可选依赖（按需安装）
pip install onnxruntime-gpu        # ONNX Runtime 推理引擎
# TensorRT 需按 NVIDIA 官方指南安装
```

### 2.2 引用模块

```python
import sys
sys.path.insert(0, "<pyd所在目录>")  # 将 .pyd 文件所在路径加入搜索路径

from image_classifier import ImageClassifier
```

### 2.3 公共导出

```python
from image_classifier import (
    # 核心类
    ImageClassifier,
    # 数据结构
    ClassificationResult,
    BatchClassificationResult,
    # 便捷函数
    quick_predict,
    create_classifier_from_checkpoint,
    # 异常
    ClassifierError,
    ModelNotFoundError,
    InvalidArchitectureError,
    InvalidConfigError,
    ModelLoadError,
    MissingDependencyError,
    OptimizationError,
)
```

---

## 3 核心类：`ImageClassifier`

### 3.1 构造函数

```python
ImageClassifier(
    # ---- 基础参数 ----
    model_path: str,                            # 模型文件路径（.pth / .pt）
    class_names_path: Optional[str] = None,      # 类别名称 JSON 文件路径
    model_architecture: str = "resnet50",         # 模型架构名称
    num_classes: Optional[int] = None,           # 类别数量
    device: Optional[str] = None,                # 计算设备（cuda / cpu / mps）
    input_size: Tuple[int, int] = (224, 224),    # 输入图片尺寸
    mean: Tuple[float, ...] = (0.485, 0.456, 0.406),  # 归一化均值
    std: Tuple[float, ...] = (0.229, 0.224, 0.225),    # 归一化标准差
    top_k: int = 5,                              # 默认返回前 K 个结果
    use_custom_model: bool = False,              # 是否使用自定义模型
    model_class: Optional[type] = None,          # 自定义模型类
    use_full_model: bool = False,                # 是否直接加载完整模型
    # ---- 推理加速参数 ----
    half_precision: bool = False,                # FP16 半精度推理
    use_inference_mode: bool = True,             # 使用 torch.inference_mode()
    enable_cudnn_benchmark: bool = False,        # cuDNN 自动调优
    compile_model: bool = False,                 # torch.compile() JIT 编译
    compile_options: Optional[Dict] = None,      # torch.compile 选项
    enable_cuda_graphs: bool = False,             # CUDA Graph 录制回放
    inference_engine: Optional[str] = None,       # 推理引擎（"onnxruntime" / "tensorrt"）
    engine_options: Optional[Dict] = None,        # 引擎配置
)
```

### 3.2 基础参数说明

| 参数 | 类型 | 默认值 | 说明 |
|:--|:--|:--|:--|
| `model_path` | `str` | **必填** | 模型权重文件路径，支持 `.pth` / `.pt` 格式 |
| `class_names_path` | `Optional[str]` | `None` | 类别名称 JSON 文件路径，为 `None` 时使用合成名称 `class_0`, `class_1`, ... |
| `model_architecture` | `str` | `"resnet50"` | 模型架构名称，仅在 `use_full_model=False` 且 `use_custom_model=False` 时有效 |
| `num_classes` | `Optional[int]` | `None` | 类别数量。优先级：显式参数 > `class_names_path` 推断 > 从模型推断（`use_full_model` 时） |
| `device` | `Optional[str]` | `None` | 计算设备，为 `None` 时自动检测（cuda > mps > cpu） |
| `input_size` | `Tuple[int, int]` | `(224, 224)` | 输入图片尺寸 (H, W)，`inception_v3` 架构自动调整为 `(299, 299)` |
| `mean` | `Tuple[float, ...]` | ImageNet 均值 | 归一化均值 |
| `std` | `Tuple[float, ...]` | ImageNet 标准差 | 归一化标准差 |
| `top_k` | `int` | `5` | 默认返回前 K 个预测结果 |
| `use_custom_model` | `bool` | `False` | 是否使用自定义模型类，为 `True` 时须同时提供 `model_class` |
| `model_class` | `Optional[type]` | `None` | 自定义模型类，须为 `nn.Module` 子类并接受 `num_classes` 参数 |
| `use_full_model` | `bool` | `False` | 是否直接加载完整模型（含结构和权重）。为 `True` 时无需 `model_architecture`，内部不再构建模型结构 |

> **参数互斥关系：** `use_full_model=True` 与 `use_custom_model=True` 不可同时使用。

### 3.3 推理加速参数说明

| 参数 | 类型 | 默认值 | 说明 |
|:--|:--|:--|:--|
| `half_precision` | `bool` | `False` | 启用 FP16 半精度推理，仅 CUDA 设备有效，CPU 自动回退 FP32 并发出警告 |
| `use_inference_mode` | `bool` | `True` | 使用 `torch.inference_mode()` 替代 `torch.no_grad()`，性能更优（PyTorch 1.9+） |
| `enable_cudnn_benchmark` | `bool` | `False` | 启用 cuDNN 自动调优，输入尺寸固定时可加速卷积运算。注意：此选项影响全局进程状态 |
| `compile_model` | `bool` | `False` | 应用 `torch.compile()` JIT 图编译优化（需 PyTorch 2.0+），首次推理有编译开销 |
| `compile_options` | `Optional[Dict]` | `None` | `torch.compile` 选项字典，支持键：`backend`（默认 `"inductor"`）、`mode`（默认 `"default"`）、`fullgraph`（默认 `False`） |
| `enable_cuda_graphs` | `bool` | `False` | 启用 CUDA Graph 录制回放，消除 kernel launch 开销。仅 CUDA 设备、固定输入形状时有效 |
| `inference_engine` | `Optional[str]` | `None` | 外部推理引擎：`"onnxruntime"` 或 `"tensorrt"`。为 `None` 时使用 PyTorch 原生推理 |
| `engine_options` | `Optional[Dict]` | `None` | 推理引擎配置，详见 §8 |

> **优化互斥关系：** 设置 `inference_engine` 时，`compile_model` 和 `enable_cuda_graphs` 将被忽略（引擎内部自行管理优化），并发出 `UserWarning`。

### 3.4 加速优化组合建议

| 场景 | 推荐参数组合 | 说明 |
|:--|:--|:--|
| 通用 GPU 推理 | `half_precision=True` | 最简单的加速方式，2-3x 提速 |
| 固定输入尺寸 GPU | `half_precision=True` + `enable_cudnn_benchmark=True` | cuDNN 自动选择最快卷积算法 |
| 极致 PyTorch 性能 | `half_precision=True` + `compile_model=True` + `enable_cuda_graphs=True` | 全部 PyTorch 原生优化叠加 |
| 最高推理速度 | `inference_engine="tensorrt"` + `half_precision=True` | TensorRT 专用优化，速度最快 |
| CPU 部署 | `use_inference_mode=True`（默认） | CPU 上仅 inference_mode 有效 |

### 3.5 模型加载模式

模块支持三种模型加载模式，通过参数组合选择：

| 模式 | 参数组合 | 适用场景 |
|:--|:--|:--|
| **架构 + 权重** | `model_path` + `model_architecture` | 通过 `torch.save(model.state_dict(), ...)` 保存的权重文件，需指定架构名称由内部构建模型 |
| **自定义模型** | `model_path` + `use_custom_model=True` + `model_class` | 自定义网络结构，需提供模型类定义 |
| **完整模型** | `model_path` + `use_full_model=True` | 通过 `torch.save(model, ...)` 保存的完整模型文件，内部直接加载，无需指定架构 |

### 3.6 支持的模型架构

| 架构族 | 支持的变体 | 最终层属性 |
|:--|:--|:--|
| ResNet | `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152` | `fc` |
| VGG | `vgg11`, `vgg13`, `vgg16`, `vgg19` | `classifier[6]` |
| MobileNet | `mobilenet_v2`, `mobilenet_v3_small`, `mobilenet_v3_large` | `classifier[-1]` |
| EfficientNet | `efficientnet_b0`, `efficientnet_b1`, `efficientnet_b2`, `efficientnet_b3`, `efficientnet_b4` | `classifier[-1]` |
| DenseNet | `densenet121`, `densenet169`, `densenet201` | `classifier` |
| Inception | `inception_v3` | `fc` |

### 3.7 方法列表

| 方法 | 功能 | 返回类型 |
|:--|:--|:--|
| `predict(image, return_top_k)` | 单张图片预测 | `ClassificationResult` |
| `predict_batch(images, batch_size, return_top_k)` | 批量图片预测（异步预加载） | `BatchClassificationResult` |
| `predict_with_heatmap(image, return_top_k, target_layer)` | 预测并生成 Grad-CAM 热力图 | `Tuple[ClassificationResult, Tensor]` |
| `get_model_info()` | 获取模型信息 | `Dict` |
| `export_to_onnx(output_path, opset_version, dynamic_batch, **kwargs)` | 导出 ONNX 模型 | `None` |

### 3.8 方法详细说明

#### `predict(image, return_top_k=None)`

单张图片分类预测。

**参数：**

| 参数 | 类型 | 说明 |
|:--|:--|:--|
| `image` | `Union[str, Path, PIL.Image.Image]` | 图片文件路径或 PIL Image 对象（RGB） |
| `return_top_k` | `Optional[int]` | 返回前 K 个结果，为 `None` 时使用构造函数中的 `top_k` 值 |

**返回：** `ClassificationResult`

> 启用 `enable_cuda_graphs` 时，首次调用会自动录制 CUDA Graph（含 3 次 warmup），后续调用回放预录制图。

#### `predict_batch(images, batch_size=32, return_top_k=None)`

批量图片分类预测。内部使用后台线程异步预加载图片，实现 CPU I/O 与 GPU 推理重叠。单张图片加载失败不会阻断整批处理，失败的路径记录在 `BatchClassificationResult.failed_images` 中。

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|:--|:--|:--|:--|
| `images` | `List[Union[str, Path, PIL.Image.Image]]` | **必填** | 图片路径或 PIL Image 列表 |
| `batch_size` | `int` | `32` | 每批推理的图片数量 |
| `return_top_k` | `Optional[int]` | `None` | 返回前 K 个结果 |

**返回：** `BatchClassificationResult`

#### `predict_with_heatmap(image, return_top_k=None, target_layer=None)`

预测并生成 Grad-CAM 热力图，用于模型可解释性分析。内部仅对图片做一次预处理，分类与热力图生成共享预处理结果。

**参数：**

| 参数 | 类型 | 说明 |
|:--|:--|:--|
| `image` | `Union[str, Path, PIL.Image.Image]` | 图片文件路径或 PIL Image 对象 |
| `return_top_k` | `Optional[int]` | 返回前 K 个结果 |
| `target_layer` | `Optional[nn.Module]` | Grad-CAM 目标层，为 `None` 时使用架构默认的最后一个卷积层 |

**返回：** `Tuple[ClassificationResult, torch.Tensor]`，其中热力图张量形状为 `(H, W)`，值域 `[0, 1]`。

#### `get_model_info()`

获取模型配置、参数量与优化状态信息。

**返回：**

```python
{
    # 基础信息
    "architecture": str,            # 架构名称
    "num_classes": int,             # 类别数量
    "device": str,                  # 计算设备
    "input_size": Tuple,            # 输入尺寸
    "mean": Tuple,                  # 归一化均值
    "std": Tuple,                   # 归一化标准差
    "top_k": int,                   # Top-K 值
    "model_path": str,              # 模型路径
    "class_names_path": str,        # 类别名路径
    "use_full_model": bool,         # 是否为完整模型模式
    "total_params": int,            # 总参数量
    "trainable_params": int,        # 可训练参数量
    # 优化状态
    "half_precision": bool,         # 是否启用 FP16
    "use_inference_mode": bool,     # 是否使用 inference_mode
    "cudnn_benchmark_enabled": bool, # cuDNN benchmark 是否启用
    "compiled": bool,               # 是否经过 torch.compile
    "cuda_graphs_enabled": bool,    # CUDA Graph 是否启用
    "inference_engine": Optional[Dict],  # 推理引擎信息，None 为 PyTorch 原生
}
```

#### `export_to_onnx(output_path, opset_version=12, dynamic_batch=False, **kwargs)`

导出模型为 ONNX 格式。启用 `half_precision` 时自动使用 FP16 dummy input。

| 参数 | 类型 | 默认值 | 说明 |
|:--|:--|:--|:--|
| `output_path` | `str` | **必填** | 输出文件路径 |
| `opset_version` | `int` | `12` | ONNX 算子集版本 |
| `dynamic_batch` | `bool` | `False` | 是否启用动态 batch 维度 |
| `**kwargs` | - | - | 传递给 `torch.onnx.export` 的额外参数 |

---

## 4 结果数据结构

### 4.1 `ClassificationResult`

```python
@dataclass
class ClassificationResult:
    class_id: int              # 预测类别索引
    class_name: str            # 预测类别名称
    confidence: float          # 最高类别的置信度 (0-1)
    top_k_results: List[Dict] # 前 K 个预测结果
    inference_time_ms: float   # 推理耗时（毫秒）
```

`top_k_results` 列表中每个元素的结构：

```python
{
    "class_id": int,       # 类别索引
    "class_name": str,     # 类别名称
    "confidence": float,   # 置信度 (0-1)
}
```

### 4.2 `BatchClassificationResult`

```python
@dataclass
class BatchClassificationResult:
    results: List[ClassificationResult]  # 每张图片的预测结果（按原始顺序）
    total_images: int                    # 总图片数
    failed_images: List[str]             # 处理失败的图片路径
    total_time_ms: float                  # 总耗时（毫秒）
```

---

## 5 便捷函数

### 5.1 `quick_predict`

快速单次预测，无需手动实例化。每次调用创建新的分类器实例，适用于偶尔的推理需求；频繁调用时建议直接使用 `ImageClassifier` 类。

```python
def quick_predict(
    model_path: str,
    image_path: str,
    class_names_path: Optional[str] = None,
    model_architecture: str = "resnet50",
    num_classes: Optional[int] = None,
    device: Optional[str] = None,
    top_k: int = 5,
    input_size: Tuple[int, int] = (224, 224),
) -> ClassificationResult
```

### 5.2 `create_classifier_from_checkpoint`

从检查点文件自动加载创建分类器。自动检测检查点中的 `architecture`、`num_classes`、`class_names` 等元数据，也可通过 `kwargs` 覆盖。

```python
def create_classifier_from_checkpoint(
    checkpoint_path: str,
    class_names_path: Optional[str] = None,
    device: Optional[str] = None,
    **kwargs,
) -> ImageClassifier
```

---

## 6 使用示例

### 6.1 基础单张预测（架构 + 权重）

```python
from image_classifier import ImageClassifier

classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    class_names_path="models/classes.json",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda"
)

result = classifier.predict("test_image.jpg")

print(f"预测类别: {result.class_name}")
print(f"置信度: {result.confidence:.4f}")
print(f"推理耗时: {result.inference_time_ms:.2f}ms")

for item in result.top_k_results:
    print(f"  {item['class_name']}: {item['confidence']:.4f}")
```

### 6.2 加载完整模型

适用于通过 `torch.save(model, ...)` 保存的带结构和权重的模型文件，无需指定架构名称。

```python
classifier = ImageClassifier(
    model_path="models/full_model.pth",
    use_full_model=True,
    class_names_path="models/classes.json",
    device="cuda"
)

result = classifier.predict("test_image.jpg")
```

> 当 `use_full_model=True` 时，若未提供 `num_classes` 或 `class_names_path`，模块将自动从模型最后一个 Linear 层推断类别数量。

### 6.3 FP16 半精度推理

```python
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    half_precision=True,              # 启用 FP16
)

result = classifier.predict("test_image.jpg")
# 推理速度提升 2-3x，显存占用减半
```

### 6.4 torch.compile + CUDA Graph 极致优化

```python
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    half_precision=True,
    compile_model=True,               # torch.compile JIT 编译
    compile_options={"mode": "reduce-overhead"},
    enable_cuda_graphs=True,           # CUDA Graph 录制回放
    enable_cudnn_benchmark=True,       # cuDNN 自动调优
)

# 首次调用包含编译 + warmup 开销，后续调用极速
result = classifier.predict("test_image.jpg")
```

> CUDA Graph 仅在输入形状固定时生效。`predict_batch()` 因 batch 大小变化，CUDA Graph 不适用，自动回退常规推理。

### 6.5 ONNX Runtime 推理引擎

```python
# 方式一：自动导出 ONNX（无需手动调用 export_to_onnx）
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    inference_engine="onnxruntime",
)

# 方式二：指定已有 ONNX 文件
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    inference_engine="onnxruntime",
    engine_options={
        "onnx_model_path": "models/resnet50.onnx",
        "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    },
)

result = classifier.predict("test_image.jpg")
```

### 6.6 TensorRT 推理引擎

```python
# 从 ONNX 自动构建 TensorRT engine
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    half_precision=True,
    inference_engine="tensorrt",
    engine_options={
        "max_batch_size": 32,
        "workspace_size": 1 << 30,  # 1GB
    },
)

# 加载预构建的 TensorRT engine 文件
classifier = ImageClassifier(
    model_path="models/resnet50.pth",
    model_architecture="resnet50",
    num_classes=10,
    device="cuda",
    inference_engine="tensorrt",
    engine_options={
        "engine_path": "models/resnet50.trt",
    },
)

result = classifier.predict("test_image.jpg")
```

### 6.7 批量预测

```python
image_paths = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg"]

batch_result = classifier.predict_batch(
    images=image_paths,
    batch_size=16,
    return_top_k=3
)

for i, r in enumerate(batch_result.results):
    print(f"[{i}] {r.class_name}: {r.confidence:.4f}")

if batch_result.failed_images:
    print(f"失败的图片: {batch_result.failed_images}")
```

> `predict_batch()` 内部使用异步预加载，CPU 图片加载与 GPU 推理并行执行。

### 6.8 Grad-CAM 热力图

```python
result, heatmap = classifier.predict_with_heatmap("image.jpg")

# heatmap 为 torch.Tensor，形状 (H, W)，值域 [0, 1]
# 可上采样叠加到原图上进行可视化
```

### 6.9 自定义模型

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.ReLU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.pool(self.backbone(x))
        return self.fc(x.flatten(1))

classifier = ImageClassifier(
    model_path="custom_model.pth",
    use_custom_model=True,
    model_class=MyModel,
    num_classes=10,
)
```

### 6.10 快速预测

```python
from image_classifier import quick_predict

result = quick_predict(
    model_path="model.pth",
    image_path="cat.jpg",
    class_names_path="classes.json",
    model_architecture="resnet50",
    top_k=5
)
print(result.class_name, result.confidence)
```

### 6.11 从检查点自动加载

```python
from image_classifier import create_classifier_from_checkpoint

classifier = create_classifier_from_checkpoint("checkpoint.pth", device="cuda")
result = classifier.predict("image.jpg")
```

### 6.12 导出 ONNX

```python
classifier.export_to_onnx(
    output_path="model.onnx",
    opset_version=14,
    dynamic_batch=True
)
```

---

## 7 类别名称文件格式

支持两种 JSON 格式：

**列表格式（推荐）：**

```json
["cat", "dog", "bird", "fish", "horse"]
```

**字典格式：**

```json
{
    "0": "cat",
    "1": "dog",
    "2": "bird",
    "3": "fish",
    "4": "horse"
}
```

> 字典格式按数值键排序后提取类别名称。

---

## 8 推理引擎配置

### 8.1 ONNX Runtime

| `engine_options` 键 | 类型 | 说明 |
|:--|:--|:--|
| `onnx_model_path` | `str` | ONNX 模型文件路径。为 `None` 时自动从 PyTorch 模型导出到临时文件 |
| `providers` | `List[str]` | 执行提供者列表，默认 CUDA 设备为 `["CUDAExecutionProvider", "CPUExecutionProvider"]`，CPU 为 `["CPUExecutionProvider"]` |
| `session_options` | `dict` | 会话选项，支持 `intra_op_num_threads`、`inter_op_num_threads` 键 |

### 8.2 TensorRT

| `engine_options` 键 | 类型 | 默认值 | 说明 |
|:--|:--|:--|:--|
| `onnx_model_path` | `str` | 自动导出 | ONNX 模型路径，用于构建 engine |
| `engine_path` | `str` | `None` | 预构建的 TensorRT engine 文件路径，提供时跳过 ONNX 构建 |
| `max_batch_size` | `int` | `32` | 最大 batch 大小，用于优化 profile |
| `workspace_size` | `int` | `1 << 30` | 工作空间大小（字节），默认 1GB |

> 优先使用预构建 engine（`engine_path`），可避免每次启动时的构建开销。

---

## 9 模型权重文件格式支持

模块自动识别并兼容以下保存格式：

| 保存方式 | 说明 | 加载模式 |
|:--|:--|:--|
| `torch.save(model.state_dict(), ...)` | 仅保存状态字典 | 架构 + 权重 / 自定义模型 |
| `torch.save({'model_state_dict': ...}, ...)` | 标准检查点格式 | 架构 + 权重 |
| `torch.save({'state_dict': ...}, ...)` | 替代键名格式 | 架构 + 权重 |
| `torch.save(model, ...)` | 保存完整模型（含结构） | 完整模型（`use_full_model=True`） |
| DataParallel 训练模型 | 自动移除 `module.` 前缀 | 全模式兼容 |

---

## 10 异常体系

所有自定义异常均继承自 `ClassifierError`，同时兼容对应的 Python 标准异常，便于按需捕获。

| 异常类型 | 继承关系 | 触发条件 | 建议处理 |
|:--|:--|:--|:--|
| `ClassifierError` | `Exception` | 基类异常 | 统一捕获所有模块异常 |
| `ModelNotFoundError` | `ClassifierError`, `FileNotFoundError` | 模型文件或图片文件不存在 | 检查文件路径 |
| `InvalidArchitectureError` | `ClassifierError`, `ValueError` | 不支持的架构名称 | 检查 `model_architecture` 参数 |
| `InvalidConfigError` | `ClassifierError`, `ValueError` | 参数配置错误 | 检查 `num_classes`、参数互斥等 |
| `ModelLoadError` | `ClassifierError`, `RuntimeError` | 权重与架构不匹配 | 检查权重文件与架构是否对应 |
| `MissingDependencyError` | `ClassifierError`, `ImportError` | 缺少可选依赖（onnxruntime / tensorrt） | 安装对应包 |
| `OptimizationError` | `ClassifierError`, `RuntimeError` | 推理优化配置或运行时错误 | 检查加速参数配置 |

**捕获示例：**

```python
from image_classifier import ImageClassifier, ModelNotFoundError, InvalidConfigError, OptimizationError

try:
    classifier = ImageClassifier(
        model_path="model.pth",
        model_architecture="resnet50",
        half_precision=True,
    )
except ModelNotFoundError:
    print("模型文件不存在")
except InvalidConfigError as e:
    print(f"配置错误: {e}")
except OptimizationError as e:
    print(f"优化错误: {e}")
```

---

