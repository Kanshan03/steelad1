from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from torch import nn

from steelad.config import load_config, load_yaml_dict
from steelad.infer.classify_adapter import _checkpoint_state_dict, _load_class_names
from steelad.models.backbone import build_backbone_from_config, load_backbone_checkpoint
from steelad.models.feature_pool import make_patch_embeddings
from steelad.utils.metadata import file_sha256


class BackboneEmbeddingWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, normalize: bool = True):
        super().__init__()
        self.backbone = backbone
        self.normalize = normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return make_patch_embeddings(features, normalize=self.normalize)


def _optional_module(name: str) -> dict[str, Any]:
    try:
        module = __import__(name)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "version": str(getattr(module, "__version__", None))}


def _export_onnx(model: nn.Module, dummy: torch.Tensor, output: Path, opset: int) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    try:
        torch.onnx.export(
            model,
            dummy,
            output,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
        )
    except Exception as exc:
        return {
            "ok": False,
            "path": str(output),
            "elapsed_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(limit=8),
        }
    return {
        "ok": True,
        "path": str(output),
        "bytes": output.stat().st_size,
        "sha256": file_sha256(output),
        "elapsed_seconds": time.perf_counter() - started,
    }


def _verify_with_onnxruntime(onnx_path: Path, dummy: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    ort_status = _optional_module("onnxruntime")
    if not ort_status["available"]:
        return {"ok": False, "skipped": True, "reason": ort_status.get("error")}
    try:
        import numpy as np
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        available = ort.get_available_providers()
        if "CUDAExecutionProvider" in available:
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        output = session.run(None, {"input": dummy.detach().cpu().numpy()})[0]
        expected_np = expected.detach().cpu().numpy()
        abs_diff = np.abs(output - expected_np)
        return {
            "ok": True,
            "providers": session.get_providers(),
            "max_abs_diff": float(abs_diff.max()) if abs_diff.size else 0.0,
            "mean_abs_diff": float(abs_diff.mean()) if abs_diff.size else 0.0,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _load_classifier_model(classifier_cfg: dict[str, Any]) -> tuple[nn.Module, int, tuple[int, int], dict[str, Any]]:
    import timm

    checkpoint_path = Path(classifier_cfg["model_path"])
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = _load_class_names(
        classifier_cfg.get("class_names_path"),
        payload if isinstance(payload, dict) else None,
    )
    if bool(classifier_cfg.get("use_full_model", False)):
        if not isinstance(payload, nn.Module):
            raise ValueError("use_full_model=True expects torch.load(model_path) to return an nn.Module")
        model = payload
        architecture = classifier_cfg.get("model_architecture") or model.__class__.__name__
        payload_input_size = None
    else:
        architecture = classifier_cfg.get("model_architecture") or payload.get("model_name")
        if not architecture:
            raise ValueError("Classifier checkpoint does not provide model architecture")
        model = timm.create_model(architecture, pretrained=False, num_classes=len(class_names))
        model.load_state_dict(_checkpoint_state_dict(payload), strict=True)
        payload_input_size = payload.get("input_size")
    input_size = classifier_cfg.get("input_size") or payload_input_size or [224, 224]
    if isinstance(input_size, int):
        input_size = [input_size, input_size]
    input_hw = (int(input_size[0]), int(input_size[1]))
    metadata = {
        "architecture": architecture,
        "num_classes": len(class_names),
        "use_full_model": bool(classifier_cfg.get("use_full_model", False)),
        "class_names_path": classifier_cfg.get("class_names_path"),
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_hash": file_sha256(checkpoint_path),
        "input_hw": list(input_hw),
        "preprocess": "RGB resize bilinear, float32 / 255, ImageNet mean/std normalize",
    }
    return model.eval(), len(class_names), input_hw, metadata


def _export_backbone(args: argparse.Namespace) -> list[dict[str, Any]]:
    cfg = load_config(Path(args.config), Path(args.profile))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    backbone = build_backbone_from_config(cfg)
    load_backbone_checkpoint(backbone, args.checkpoint, device="cpu")
    wrapper = BackboneEmbeddingWrapper(backbone, normalize=cfg.model.get("normalize_embedding", True)).to(device).eval()
    results = []
    for scale in cfg.tiling["scales"]:
        name = str(scale["name"]).replace("x", "_")
        tile_w, tile_h = [int(v) for v in scale["tile_wh"]]
        dummy = torch.randn(args.batch, 3, tile_h, tile_w, device=device)
        output_path = Path(args.output_dir) / f"backbone_embed_{name}.onnx"
        with torch.inference_mode():
            expected = wrapper(dummy)
        export_result = _export_onnx(wrapper, dummy, output_path, args.opset)
        verify = (
            _verify_with_onnxruntime(output_path, dummy, expected)
            if export_result["ok"] and args.verify_onnxruntime
            else {"skipped": True}
        )
        results.append(
            {
                "kind": "backbone_embedding",
                "scale": scale["name"],
                "input_nchw": [args.batch, 3, tile_h, tile_w],
                "output_shape": list(expected.shape),
                "export": export_result,
                "onnxruntime_check": verify,
                "trt_target": {
                    "precision": "fp16",
                    "dynamic_batch": True,
                    "engine_path": str(
                        (Path(args.trt_dir) / f"backbone_embed_{name}_fp16.engine").resolve()
                    ),
                },
            }
        )
    return results


def _export_classifier(args: argparse.Namespace) -> list[dict[str, Any]]:
    classifier_cfg = load_yaml_dict(Path(args.classifier_config))
    model, _num_classes, input_hw, metadata = _load_classifier_model(classifier_cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = model.to(device).eval()
    h, w = input_hw
    dummy = torch.randn(args.batch, 3, h, w, device=device)
    output_path = Path(args.output_dir) / "classifier_maxvit_tiny_224.onnx"
    with torch.inference_mode():
        expected = model(dummy)
    export_result = _export_onnx(model, dummy, output_path, args.opset)
    verify = (
        _verify_with_onnxruntime(output_path, dummy, expected)
        if export_result["ok"] and args.verify_onnxruntime
        else {"skipped": True}
    )
    return [
        {
            "kind": "classifier",
            "input_nchw": [args.batch, 3, h, w],
            "output_shape": list(expected.shape),
            "metadata": metadata,
            "export": export_result,
            "onnxruntime_check": verify,
            "trt_targets": [
                {
                    "precision": "fp16",
                    "engine_path": str((Path(args.trt_dir) / "classifier_maxvit_tiny_224_fp16.engine").resolve()),
                },
                {
                    "precision": "int8_ptq",
                    "engine_path": str((Path(args.trt_dir) / "classifier_maxvit_tiny_224_int8.engine").resolve()),
                    "requires_calibration": True,
                },
            ],
        }
    ]


def _write_trtexec_templates(report: dict[str, Any], trt_dir: Path) -> dict[str, str]:
    trt_dir.mkdir(parents=True, exist_ok=True)
    templates: dict[str, str] = {}
    trtexec_path = shutil.which("trtexec") or "trtexec"
    lines = [
        "$ErrorActionPreference = \"Stop\"",
        "$RepoRoot = Resolve-Path (Join-Path $PSScriptRoot \"..\\..\")",
        "Set-Location $RepoRoot",
        "",
    ]
    for item in report["exports"]:
        if item["kind"] == "backbone_embedding" and item["export"].get("ok"):
            onnx_path = item["export"]["path"]
            engine_path = item["trt_target"]["engine_path"]
            lines.append(f"& \"{trtexec_path}\" --onnx=\"{onnx_path}\" --saveEngine=\"{engine_path}\" --fp16")
        if item["kind"] == "classifier" and item["export"].get("ok"):
            onnx_path = item["export"]["path"]
            for target in item["trt_targets"]:
                if target["precision"] == "fp16":
                    lines.append(
                        f"& \"{trtexec_path}\" --onnx=\"{onnx_path}\" --saveEngine=\"{target['engine_path']}\" --fp16"
                    )
                else:
                    lines.append(
                        "# INT8 PTQ requires a calibration cache generated from "
                        "artifacts/calibration/classifier_int8_ptq_manifest.jsonl."
                    )
                    lines.append(
                        f"# & \"{trtexec_path}\" --onnx=\"{onnx_path}\" --saveEngine=\"{target['engine_path']}\" --int8 --calib=<calibration.cache>"
                    )
    script_path = trt_dir / "build_p2_trt_engines.ps1"
    script_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    templates["powershell"] = str(script_path.resolve())
    return templates


def main() -> None:
    parser = argparse.ArgumentParser(description="Export P2 backbone embedding and classifier ONNX models.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--output-dir", default="artifacts/onnx")
    parser.add_argument("--trt-dir", default="artifacts/trt")
    parser.add_argument("--what", choices=["all", "backbone", "classifier"], default="all")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--verify-onnxruntime", action="store_true")
    parser.add_argument("--report", default="runs/p2_onnx_export/export_report.json")
    args = parser.parse_args()

    onnx_status = _optional_module("onnx")
    ort_status = _optional_module("onnxruntime")
    exports: list[dict[str, Any]] = []
    if not onnx_status["available"]:
        if args.what in {"all", "backbone"}:
            exports.append(
                {
                    "kind": "backbone_embedding",
                    "export": {
                        "ok": False,
                        "skipped": True,
                        "error": onnx_status.get("error"),
                    },
                }
            )
        if args.what in {"all", "classifier"}:
            exports.append(
                {
                    "kind": "classifier",
                    "export": {
                        "ok": False,
                        "skipped": True,
                        "error": onnx_status.get("error"),
                    },
                }
            )
    else:
        if args.what in {"all", "backbone"}:
            try:
                exports.extend(_export_backbone(args))
            except Exception as exc:
                exports.append(
                    {
                        "kind": "backbone_embedding",
                        "export": {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=8),
                        },
                    }
                )
        if args.what in {"all", "classifier"}:
            try:
                exports.extend(_export_classifier(args))
            except Exception as exc:
                exports.append(
                    {
                        "kind": "classifier",
                        "export": {
                            "ok": False,
                            "error": f"{type(exc).__name__}: {exc}",
                            "traceback": traceback.format_exc(limit=8),
                        },
                    }
                )

    report = {
        "exports": exports,
        "packages": {
            "onnx": onnx_status,
            "onnxruntime": ort_status,
        },
        "notes": [
            "Backbone ONNX covers backbone plus patch embedding only; PatchCore KNN and postprocess stay in PyTorch for P2 preflight.",
            "Backbone INT8 is experimental only and requires rebuilding the memory bank plus threshold recalibration.",
        ],
    }
    report["trtexec_templates"] = _write_trtexec_templates(report, Path(args.trt_dir))

    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"ONNX export report: {report_path}")


if __name__ == "__main__":
    main()
