from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from steelad.config import load_config, load_yaml_dict
from steelad.infer.classify_adapter import classify_proposals_with_external_classifier


def _parse_batch_sizes(raw: str) -> list[int]:
    sizes = [int(part.strip()) for part in raw.split(",") if part.strip()]
    if not sizes:
        raise ValueError("At least one batch size is required")
    return sizes


def _cuda_peak_mb() -> float | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)


def _is_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text


def main() -> None:
    parser = argparse.ArgumentParser(description="Sweep external classifier batch size on a fixed proposal manifest.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--classifier-config", default="configs/classifier.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--batch-sizes", default="32,64,128")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_sizes = _parse_batch_sizes(args.batch_sizes)

    cfg = load_config(Path(args.config))
    base_classifier_cfg = dict(cfg.classifier_bridge)
    base_classifier_cfg.update(load_yaml_dict(Path(args.classifier_config)))

    results: list[dict[str, Any]] = []
    for batch_size in batch_sizes:
        classifier_cfg = dict(base_classifier_cfg)
        classifier_cfg["batch_size"] = batch_size
        output_path = out_dir / f"classified_bs{batch_size}.jsonl"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            stats = classify_proposals_with_external_classifier(manifest_path, output_path, classifier_cfg)
            elapsed_s = time.perf_counter() - started
            results.append(
                {
                    "batch_size": batch_size,
                    "status": "ok",
                    "oom": False,
                    "total_seconds": elapsed_s,
                    "peak_memory_mb": _cuda_peak_mb(),
                    "output": str(output_path),
                    "stats": stats,
                }
            )
        except RuntimeError as exc:
            elapsed_s = time.perf_counter() - started
            if not _is_oom(exc):
                raise
            results.append(
                {
                    "batch_size": batch_size,
                    "status": "oom",
                    "oom": True,
                    "total_seconds": elapsed_s,
                    "peak_memory_mb": _cuda_peak_mb(),
                    "output": None,
                    "error": str(exc),
                }
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    successful = [row for row in results if row["status"] == "ok"]
    best = min(successful, key=lambda row: row["total_seconds"]) if successful else None
    payload = {
        "manifest": str(manifest_path),
        "batch_sizes": batch_sizes,
        "results": results,
        "best_batch_size": best["batch_size"] if best else None,
        "best_total_seconds": best["total_seconds"] if best else None,
    }
    output_path = Path(args.output).resolve() if args.output else out_dir / "classifier_batch_sweep.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"结果 JSON: {output_path}")


if __name__ == "__main__":
    main()
