from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path
from typing import Any

import torch
from torch import nn

from steelad.config import load_config
from steelad.models.backbone import build_backbone_from_config, load_backbone_checkpoint
from steelad.models.feature_pool import make_patch_embeddings
from steelad.utils.metadata import file_sha256


class BackboneEmbeddingWrapper(nn.Module):
    def __init__(self, backbone: nn.Module, normalize: bool = True):
        super().__init__()
        self.backbone = backbone
        self.normalize = bool(normalize)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return make_patch_embeddings(features, normalize=self.normalize)


def _export_onnx(model: nn.Module, dummy: torch.Tensor, output: Path, opset: int) -> dict[str, Any]:
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    kwargs = {
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {"input": {0: "batch"}, "output": {0: "batch"}},
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        try:
            torch.onnx.export(model, dummy, output, dynamo=False, **kwargs)
        except TypeError:
            torch.onnx.export(model, dummy, output, **kwargs)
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


def _optional_module(name: str) -> dict[str, Any]:
    try:
        module = __import__(name)
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": True, "version": str(getattr(module, "__version__", None))}


def _verify_onnxruntime(onnx_path: Path, dummy: torch.Tensor, expected: torch.Tensor) -> dict[str, Any]:
    ort_status = _optional_module("onnxruntime")
    if not ort_status["available"]:
        return {"ok": False, "skipped": True, "reason": ort_status.get("error")}
    try:
        import numpy as np
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        session = ort.InferenceSession(str(onnx_path), providers=providers)
        got = session.run(None, {"input": dummy.detach().cpu().numpy()})[0]
        expected_np = expected.detach().cpu().numpy()
        diff = np.abs(got - expected_np)
        return {
            "ok": True,
            "providers": session.get_providers(),
            "mean_abs_error": float(diff.mean()) if diff.size else 0.0,
            "max_abs_error": float(diff.max()) if diff.size else 0.0,
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _scale_tag(scale: dict[str, Any]) -> str:
    tile_w, _tile_h = [int(v) for v in scale["tile_wh"]]
    return str(tile_w)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export P3 backbone+patch embedding ONNX models.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/apc_feature_adapter.pt")
    parser.add_argument("--output-dir", default="artifacts/onnx")
    parser.add_argument("--report", default="runs/p3b_trt_backbone_fp16/onnx_export_report.json")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--verify-onnxruntime", action="store_true")
    args = parser.parse_args()

    cfg = load_config(Path(args.config), Path(args.profile))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    backbone = build_backbone_from_config(cfg)
    load_backbone_checkpoint(backbone, args.checkpoint, device="cpu")
    model = BackboneEmbeddingWrapper(
        backbone,
        normalize=cfg.model.get("normalize_embedding", True),
    ).to(device)
    model.eval()

    exports: list[dict[str, Any]] = []
    with torch.inference_mode():
        for scale in cfg.tiling["scales"]:
            tile_w, tile_h = [int(v) for v in scale["tile_wh"]]
            tag = _scale_tag(scale)
            dummy = torch.randn(args.batch, 3, tile_h, tile_w, device=device)
            expected = model(dummy)
            output_path = Path(args.output_dir) / f"steelad_embed_{tag}_fp32.onnx"
            export = _export_onnx(model, dummy, output_path, args.opset)
            verify = (
                _verify_onnxruntime(output_path, dummy, expected)
                if export.get("ok") and args.verify_onnxruntime
                else {"skipped": True}
            )
            exports.append(
                {
                    "kind": "backbone_embedding",
                    "scale": scale["name"],
                    "scale_tag": tag,
                    "input_nchw": [args.batch, 3, tile_h, tile_w],
                    "output_shape": list(expected.shape),
                    "export": export,
                    "onnxruntime_check": verify,
                    "trt_target": {
                        "precision": "fp16",
                        "engine_path": str(
                            (Path("artifacts/trt") / f"steelad_embed_{tag}_fp16.engine").resolve()
                        ),
                    },
                }
            )

    report = {
        "stage": "p3b_trt_backbone_fp16",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "checkpoint": str(Path(args.checkpoint).resolve()) if args.checkpoint else None,
        "checkpoint_hash": file_sha256(args.checkpoint) if args.checkpoint else None,
        "exports": exports,
        "packages": {
            "onnx": _optional_module("onnx"),
            "onnxruntime": _optional_module("onnxruntime"),
            "torch": {"available": True, "version": torch.__version__},
        },
        "notes": [
            "The ONNX wrapper includes WideResNet50-2 feature extraction, layer2/layer3 alignment, concat, and L2 normalization.",
            "PatchCore KNN, anomaly map reconstruction, and postprocess remain in PyTorch.",
        ],
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"ONNX export report: {report_path}")


if __name__ == "__main__":
    main()
