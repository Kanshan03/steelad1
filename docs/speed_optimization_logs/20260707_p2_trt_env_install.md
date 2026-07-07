# P2 TensorRT / ONNX runtime environment install

## Summary

- 做了什么：从 `steelad-cu130` 克隆出独立实验环境 `steelad-trt`，安装 ONNX / ONNX Runtime GPU / TensorRT 11 / CUDA Python，并验证 classifier ONNX 导出、ORT CUDA EP、原生 TensorRT engine 构建与推理。
- 没做什么：未修改 `steelad-cu130` 主环境；未修改 PyTorch 主链路；未提交 P2 代码；未安装系统级 CUDA Toolkit / Visual Studio Build Tools / TensorRT Windows zip。
- 当前结论：P2 量化实验可以继续推进。原生 TensorRT Python 路径可用；`trtexec` 仍不可用；ORT TensorRT EP 与 TensorRT 11 不匹配。

## Environment

- conda env：`steelad-trt`
- Python：`3.10.20`
- PyTorch：`2.9.0+cu130`
- GPU：`NVIDIA GeForce RTX 5070`
- Driver：`610.47`

## Installed Packages

- `onnx==1.22.0`
- `onnxsim==0.6.5`
- `polygraphy==0.50.3`
- `onnxruntime-gpu==1.23.2`
- `tensorrt==11.1.0.106`
- `cuda-python==13.3.1`
- `onnxscript==0.7.1`
- `onnxconverter-common==1.16.0`
- `onnxruntime` CPU package 已卸载，避免和 `onnxruntime-gpu` 共存。

## Validation

### ONNX export

- 命令：`scripts/p2_export_onnx.py --what classifier --verify-onnxruntime --opset 18`
- 输出：`runs/p2_install_validation/onnx_opset18/classifier_maxvit_tiny_224.onnx`
- 结果：导出成功，CPU ORT 校验通过。
- 数值差异：`max_abs_diff ~= 0.00194`，`mean_abs_diff ~= 0.00075`。

### ONNX Runtime CUDA EP

- `ort.get_available_providers()` 返回：`TensorrtExecutionProvider`、`CUDAExecutionProvider`、`CPUExecutionProvider`。
- 初次 CUDA EP 失败原因：缺 CUDA 12 / cuDNN runtime DLL。
- 处理：安装 `onnxruntime-gpu[cuda,cudnn]` extras，并把 `site-packages/nvidia/**/bin` 加入运行时 `PATH`。
- 结果：`CUDAExecutionProvider` session 创建成功，并完成 classifier ONNX 推理。

### ONNX Runtime TensorRT EP

- 结果：不可用。
- 原因：`onnxruntime-gpu==1.23.2` 的 TensorRT EP 依赖 `nvinfer_10.dll`，当前 pip 安装的是 TensorRT 11，提供 `nvinfer_11.dll`。
- 结论：不走 ORT TensorRT EP；优先使用原生 TensorRT Python API。

### TensorRT Python

- TensorRT 版本：`11.1.0.106`
- `trtexec`：pip 包未提供，当前仍不可用。
- classifier FP32 engine：构建成功。
- classifier FP16 ONNX：通过 `onnxconverter-common` 转换成功。
- classifier FP16 engine：构建成功。
- engine 反序列化：成功。
- engine GPU 推理：成功。

### TensorRT pure engine benchmark

只测 classifier engine 纯模型执行，不含 crop、预处理、H2D/D2H 和 JSONL。

- FP32 engine：`179.35 ms / batch-128`，约 `1.40 ms/crop`。
- FP16 engine：`84.49 ms / batch-128`，约 `0.66 ms/crop`。
- benchmark 文件：`runs/p2_install_validation/trt_python/classifier_trt_benchmark.json`

## Known Issues

- `pycuda` 安装失败，原因是本机缺 Microsoft C++ Build Tools，且 `nvcc` 不在 PATH。
- TensorRT 11 移除了旧的 `BuilderFlag.FP16`，不能再用老式 `config.set_flag(trt.BuilderFlag.FP16)`；需要先把 ONNX 转为 FP16 / mixed precision，再构建 strongly typed engine。
- `scripts/p2_probe_tensorrt_env.py` 目前仍以 `pycuda` 判断 `can_run_tensorrt_python`，对 TensorRT 11 + `cuda-python` 路径不够准确。
- `trtexec` 仍不可用；如果后续必须用命令行构建 engine，需要安装 NVIDIA TensorRT Windows zip 并把 `bin` 加入 PATH。

## Next

- 增加 TensorRT 11 原生 engine builder 脚本，避免依赖 `trtexec`。
- 更新 P2 probe：识别 `cuda-python`、ORT CUDA EP 实际 session smoke、TensorRT 11 strongly typed API。
- 对 classifier TensorRT FP16 做真实 crop 集合 top-1/top-3 一致性验证。
- 暂不默认启用 TensorRT 分类，先作为实验 backend 对比 PyTorch。
