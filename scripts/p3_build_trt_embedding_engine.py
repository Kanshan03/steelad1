from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

from steelad.utils.metadata import file_sha256


def _optional_module(name: str) -> dict[str, Any]:
    try:
        module = __import__(name)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "version": str(getattr(module, "__version__", None))}


def _convert_onnx_to_fp16(source: Path, target: Path) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        import onnx
        from onnxconverter_common.float16 import convert_float_to_float16

        model = onnx.load(str(source))
        model_fp16 = convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=["ReduceL2", "Clip", "Expand", "Div"],
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        onnx.save(model_fp16, str(target))
    except Exception as exc:
        return {
            "ok": False,
            "path": str(target),
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }
    return {
        "ok": True,
        "path": str(target),
        "bytes": target.stat().st_size,
        "sha256": file_sha256(target),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _build_engine(
    onnx_path: Path,
    engine_path: Path,
    min_shape: tuple[int, int, int, int],
    opt_shape: tuple[int, int, int, int],
    max_shape: tuple[int, int, int, int],
    workspace_gb: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        import tensorrt as trt

        logger = trt.Logger(trt.Logger.INFO)
        network_flags = 0
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
            network_flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        builder = trt.Builder(logger)
        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse(onnx_path.read_bytes()):
            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            return {
                "ok": False,
                "path": str(engine_path),
                "elapsed_seconds": time.perf_counter() - started,
                "error": "TensorRT ONNX parser failed",
                "parser_errors": errors,
            }
        config = builder.create_builder_config()
        workspace_bytes = int(float(workspace_gb) * (1024**3))
        if hasattr(config, "set_memory_pool_limit"):
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
        profile = builder.create_optimization_profile()
        input_name = network.get_input(0).name
        profile.set_shape(input_name, min_shape, opt_shape, max_shape)
        config.add_optimization_profile(profile)
        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            return {
                "ok": False,
                "path": str(engine_path),
                "elapsed_seconds": time.perf_counter() - started,
                "error": "builder.build_serialized_network returned None",
            }
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        engine_path.write_bytes(bytes(serialized))
    except Exception as exc:
        return {
            "ok": False,
            "path": str(engine_path),
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }
    return {
        "ok": True,
        "path": str(engine_path),
        "bytes": engine_path.stat().st_size,
        "sha256": file_sha256(engine_path),
        "elapsed_seconds": time.perf_counter() - started,
        "input_name": input_name,
        "profile": {
            "min": list(min_shape),
            "opt": list(opt_shape),
            "max": list(max_shape),
        },
    }


def _scale_specs(onnx_dir: Path, engine_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "scale": "512x512",
            "tag": "512",
            "fp32_onnx": onnx_dir / "steelad_embed_512_fp32.onnx",
            "fp16_onnx": onnx_dir / "steelad_embed_512_fp16.onnx",
            "engine": engine_dir / "steelad_embed_512_fp16.engine",
            "min": (1, 3, 512, 512),
            "opt": (5, 3, 512, 512),
            "max": (8, 3, 512, 512),
        },
        {
            "scale": "768x512",
            "tag": "768",
            "fp32_onnx": onnx_dir / "steelad_embed_768_fp32.onnx",
            "fp16_onnx": onnx_dir / "steelad_embed_768_fp16.onnx",
            "engine": engine_dir / "steelad_embed_768_fp16.engine",
            "min": (1, 3, 512, 768),
            "opt": (4, 3, 512, 768),
            "max": (8, 3, 512, 768),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build P3 TensorRT FP16 embedding engines.")
    parser.add_argument("--onnx-dir", default="artifacts/onnx")
    parser.add_argument("--engine-dir", default="artifacts/trt")
    parser.add_argument("--workspace-gb", type=float, default=4.0)
    parser.add_argument("--report", default="runs/p3b_trt_backbone_fp16/trt_engine_metadata.json")
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir)
    engine_dir = Path(args.engine_dir)
    builds: list[dict[str, Any]] = []
    for spec in _scale_specs(onnx_dir, engine_dir):
        fp32_path = spec["fp32_onnx"]
        if not fp32_path.exists():
            builds.append(
                {
                    "scale": spec["scale"],
                    "ok": False,
                    "error": f"Missing ONNX: {fp32_path}",
                }
            )
            continue
        convert = _convert_onnx_to_fp16(fp32_path, spec["fp16_onnx"])
        engine = (
            _build_engine(
                spec["fp16_onnx"],
                spec["engine"],
                min_shape=spec["min"],
                opt_shape=spec["opt"],
                max_shape=spec["max"],
                workspace_gb=args.workspace_gb,
            )
            if convert.get("ok")
            else {"ok": False, "skipped": True, "reason": "FP16 ONNX conversion failed"}
        )
        builds.append(
            {
                "scale": spec["scale"],
                "tag": spec["tag"],
                "fp32_onnx": {
                    "path": str(fp32_path),
                    "bytes": fp32_path.stat().st_size,
                    "sha256": file_sha256(fp32_path),
                },
                "fp16_onnx": convert,
                "engine": engine,
            }
        )

    report = {
        "stage": "p3b_trt_backbone_fp16",
        "precision": "fp16",
        "packages": {
            "onnx": _optional_module("onnx"),
            "onnxconverter_common": _optional_module("onnxconverter_common"),
            "tensorrt": _optional_module("tensorrt"),
        },
        "builds": builds,
        "notes": [
            "TensorRT 11 uses strongly typed networks; engines are built from FP16-converted ONNX graphs.",
            "Input/output and the final L2 normalization subgraph stay FP32 to keep PatchCore scores stable; convolutional feature extraction runs through FP16 tensors and weights.",
            "Engine files are hardware, CUDA, and TensorRT-version specific.",
        ],
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"TensorRT metadata: {report_path}")


if __name__ == "__main__":
    main()
