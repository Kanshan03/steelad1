from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from steelad.config import load_yaml_dict
from steelad.infer.classify_adapter import _checkpoint_state_dict, _load_class_names
from steelad.utils.jsonl import read_jsonl


def _load_model(classifier_cfg: dict[str, Any]) -> tuple[torch.nn.Module, list[str], tuple[int, int], torch.Tensor, torch.Tensor]:
    import timm

    checkpoint_path = Path(classifier_cfg["model_path"])
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = _load_class_names(
        classifier_cfg.get("class_names_path"),
        payload if isinstance(payload, dict) else None,
    )
    if bool(classifier_cfg.get("use_full_model", False)):
        if not isinstance(payload, torch.nn.Module):
            raise ValueError("use_full_model=True expects torch.load(model_path) to return an nn.Module")
        model = payload
        payload_input_size = None
        mean_values = classifier_cfg.get("mean")
        std_values = classifier_cfg.get("std")
    else:
        architecture = classifier_cfg.get("model_architecture") or payload.get("model_name")
        if not architecture:
            raise ValueError("Classifier checkpoint does not provide model architecture")
        model = timm.create_model(architecture, pretrained=False, num_classes=len(class_names))
        model.load_state_dict(_checkpoint_state_dict(payload), strict=True)
        payload_input_size = payload.get("input_size")
        mean_values = payload.get("mean")
        std_values = payload.get("std")
    input_size = classifier_cfg.get("input_size") or payload_input_size or [224, 224]
    if isinstance(input_size, int):
        input_size = [input_size, input_size]
    input_hw = (int(input_size[0]), int(input_size[1]))
    mean = torch.tensor(mean_values or [0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std_values or [0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return model.eval(), class_names, input_hw, mean, std


def _collect_crops(manifest: Path, limit: int) -> list[Path]:
    crops = []
    for row in read_jsonl(manifest):
        crop_path = row.get("crop_path")
        if row.get("empty") or not crop_path:
            continue
        path = Path(crop_path)
        if path.exists():
            crops.append(path.resolve())
        if len(crops) >= limit:
            break
    return crops


def _preprocess(path: Path, input_hw: tuple[int, int], mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    h, w = input_hw
    img = Image.open(path).convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
    return (x - mean) / std


def _topk_from_logits(logits: torch.Tensor, k: int) -> list[tuple[int, ...]]:
    probs = torch.softmax(logits.float(), dim=1)
    _values, indices = torch.topk(probs, k=k, dim=1)
    return [tuple(int(v) for v in row.tolist()) for row in indices.cpu()]


def _predict_pytorch(
    model: torch.nn.Module,
    tensors: list[torch.Tensor],
    batch_size: int,
    top_k: int,
    device: torch.device,
) -> dict[str, Any]:
    model = model.to(device)
    started = time.perf_counter()
    topk: list[tuple[int, ...]] = []
    with torch.inference_mode():
        for start in range(0, len(tensors), batch_size):
            batch = torch.cat(tensors[start : start + batch_size], dim=0).to(device)
            logits = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            topk.extend(_topk_from_logits(logits, top_k))
    return {"topk": topk, "elapsed_seconds": time.perf_counter() - started}


def _predict_onnx(onnx_path: Path, tensors: list[torch.Tensor], batch_size: int, top_k: int) -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except Exception as exc:
        return {"available": False, "skipped": True, "reason": f"{type(exc).__name__}: {exc}"}
    if not onnx_path.exists():
        return {"available": False, "skipped": True, "reason": f"ONNX not found: {onnx_path}"}
    providers = ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        providers.insert(0, "CUDAExecutionProvider")
    session = ort.InferenceSession(str(onnx_path), providers=providers)
    started = time.perf_counter()
    topk = []
    for start in range(0, len(tensors), batch_size):
        batch = torch.cat(tensors[start : start + batch_size], dim=0).numpy()
        logits = session.run(None, {"input": batch})[0]
        topk.extend(_topk_from_logits(torch.from_numpy(logits), top_k))
    return {
        "available": True,
        "providers": session.get_providers(),
        "topk": topk,
        "elapsed_seconds": time.perf_counter() - started,
    }


def _consistency(reference: list[tuple[int, ...]], candidate: list[tuple[int, ...]]) -> dict[str, Any]:
    total = min(len(reference), len(candidate))
    if total == 0:
        return {"total": 0, "top1_match_rate": None, "top3_exact_match_rate": None}
    top1 = sum(1 for a, b in zip(reference, candidate, strict=False) if a[:1] == b[:1])
    top3 = sum(1 for a, b in zip(reference, candidate, strict=False) if a[:3] == b[:3])
    top3_set = sum(1 for a, b in zip(reference, candidate, strict=False) if set(a[:3]) == set(b[:3]))
    return {
        "total": total,
        "top1_matches": top1,
        "top1_match_rate": top1 / total,
        "top3_exact_matches": top3,
        "top3_exact_match_rate": top3 / total,
        "top3_set_matches": top3_set,
        "top3_set_match_rate": top3_set / total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classifier PyTorch vs ONNX/TensorRT top-k consistency.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--onnx", default="artifacts/onnx/classifier_maxvit_tiny_224.onnx")
    parser.add_argument("--trt-engine", default="")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--output", default="runs/p2_classifier_runtime_compare/compare.json")
    args = parser.parse_args()

    cfg = load_yaml_dict(Path(args.classifier_config))
    model, class_names, input_hw, mean, std = _load_model(cfg)
    crops = _collect_crops(Path(args.manifest), args.limit)
    tensors = [_preprocess(path, input_hw, mean, std) for path in crops]
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    pytorch = _predict_pytorch(model, tensors, args.batch_size, args.top_k, device)
    onnx = _predict_onnx(Path(args.onnx), tensors, args.batch_size, args.top_k)

    trt_engine = Path(args.trt_engine) if args.trt_engine else None
    trt = {
        "available": False,
        "skipped": True,
        "reason": "No TensorRT engine supplied; run environment probe and engine build first.",
    }
    if trt_engine is not None and trt_engine.exists():
        try:
            __import__("tensorrt")
            __import__("pycuda")
            trt["reason"] = "TensorRT Python inference adapter is not enabled in this preflight script."
            trt["engine"] = str(trt_engine.resolve())
        except Exception as exc:
            trt["reason"] = f"TensorRT Python runtime unavailable: {type(exc).__name__}: {exc}"

    result = {
        "manifest": str(Path(args.manifest).resolve()),
        "crop_count": len(crops),
        "class_count": len(class_names),
        "device": str(device),
        "pytorch": {
            "elapsed_seconds": pytorch["elapsed_seconds"],
        },
        "onnx": {
            key: value for key, value in onnx.items() if key != "topk"
        },
        "onnx_consistency": _consistency(pytorch["topk"], onnx.get("topk", []))
        if onnx.get("topk") is not None
        else {"skipped": True, "reason": onnx.get("reason")},
        "tensorrt": trt,
        "tensorrt_consistency": {"skipped": True, "reason": trt["reason"]},
        "notes": [
            "ONNX and TensorRT classifiers consume normalized NCHW tensors, matching the PyTorch model input after preprocessing.",
            "TensorRT INT8 comparison is required before enabling an INT8 classifier path.",
        ],
    }

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"Classifier consistency report: {output}")


if __name__ == "__main__":
    main()
