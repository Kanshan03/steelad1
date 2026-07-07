from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _module_status(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    version = getattr(module, "__version__", None)
    return {"available": True, "version": str(version) if version is not None else None}


def _run_command(args: list[str]) -> dict[str, Any]:
    executable = shutil.which(args[0])
    if executable is None:
        return {"available": False, "path": None}
    try:
        result = subprocess.run(
            [executable, *args[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except Exception as exc:
        return {"available": True, "path": executable, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "available": True,
        "path": executable,
        "returncode": result.returncode,
        "stdout": result.stdout.strip()[-4000:],
        "stderr": result.stderr.strip()[-4000:],
    }


def _torch_status() -> dict[str, Any]:
    status = _module_status("torch")
    if not status["available"]:
        return status
    import torch

    cuda_available = torch.cuda.is_available()
    devices = []
    if cuda_available:
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append(
                {
                    "index": index,
                    "name": torch.cuda.get_device_name(index),
                    "total_memory_gb": round(props.total_memory / (1024**3), 3),
                    "major": int(props.major),
                    "minor": int(props.minor),
                }
            )
    status.update(
        {
            "cuda_available": cuda_available,
            "torch_cuda": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device_count": len(devices),
            "devices": devices,
        }
    )
    return status


def _tensorrt_capabilities() -> dict[str, Any]:
    status = _module_status("tensorrt")
    if not status["available"]:
        return status
    try:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.ERROR)
        builder = trt.Builder(logger)
        status.update(
            {
                "platform_has_fast_fp16": bool(builder.platform_has_fast_fp16),
                "platform_has_fast_int8": bool(builder.platform_has_fast_int8),
            }
        )
    except Exception as exc:
        status["capability_error"] = f"{type(exc).__name__}: {exc}"
    return status


def collect_probe() -> dict[str, Any]:
    trtexec = _run_command(["trtexec", "--version"])
    return {
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "python_packages": {
            "torch": _torch_status(),
            "onnx": _module_status("onnx"),
            "onnxruntime": _module_status("onnxruntime"),
            "tensorrt": _tensorrt_capabilities(),
            "pycuda": _module_status("pycuda"),
        },
        "executables": {
            "trtexec": trtexec,
            "nvidia_smi": _run_command(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap",
                    "--format=csv,noheader",
                ]
            ),
            "nvcc": _run_command(["nvcc", "--version"]),
        },
        "p2_readiness": {
            "can_export_onnx": _module_status("onnx")["available"],
            "can_verify_onnxruntime": _module_status("onnxruntime")["available"],
            "can_build_tensorrt_engines": bool(
                trtexec.get("available") or _module_status("tensorrt")["available"]
            ),
            "can_run_tensorrt_python": bool(
                _module_status("tensorrt")["available"] and _module_status("pycuda")["available"]
            ),
            "notes": [
                "TensorRT engines are GPU, CUDA and TensorRT version specific.",
                "Backbone INT8 is experimental only: rebuild the memory bank and recalibrate thresholds before any online use.",
            ],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe ONNXRuntime and TensorRT readiness for P2.")
    parser.add_argument("--output", default="runs/p2_env_probe/tensorrt_onnx_env.json")
    args = parser.parse_args()

    payload = collect_probe()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"环境探测 JSON: {output}")


if __name__ == "__main__":
    main()
