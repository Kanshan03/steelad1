from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from steelad.utils.jsonl import read_jsonl, write_jsonl
from steelad.utils.metadata import file_sha256


def _is_background(row: dict[str, Any]) -> bool | None:
    name = row.get("classifier_class_name")
    class_id = row.get("classifier_class_id")
    if name is None and class_id is None:
        return None
    normalized = str(name or "").lower()
    return "background" in normalized or "背景" in normalized


def _collect_rows(manifest: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = []
    for row in read_jsonl(manifest):
        crop_path = row.get("crop_path")
        if row.get("empty") or not crop_path:
            continue
        path = Path(crop_path)
        if not path.exists():
            continue
        rows.append(
            {
                "crop_path": str(path.resolve()),
                "crop_sha256": file_sha256(path),
                "proposal_id": row.get("proposal_id"),
                "image_id": row.get("image_id"),
                "bbox_xyxy": row.get("bbox_xyxy"),
                "crop_bbox_xyxy": row.get("crop_bbox_xyxy"),
                "score": row.get("score"),
                "classifier_class_id": row.get("classifier_class_id"),
                "classifier_class_name": row.get("classifier_class_name"),
                "is_background": _is_background(row),
            }
        )
        if limit is not None and len(rows) >= limit:
            break
    return rows


def _write_readme(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Classifier INT8 PTQ Calibration",
        "",
        "This is a P2 preflight calibration manifest, not a final production calibration set.",
        "",
        "## Current Data",
        "",
        f"- Crop count: `{summary['crop_count']}`",
        f"- Meets final 2000 minimum: `{summary['meets_recommended_min']}`",
        f"- Calibration manifest: `{summary['outputs']['manifest_jsonl']}`",
        f"- Crop list: `{summary['outputs']['crop_list_txt']}`",
        "",
        "## Export Flow",
        "",
        "1. Export classifier ONNX with `scripts/p2_export_onnx.py --what classifier`.",
        "2. Probe TensorRT readiness with `scripts/p2_probe_tensorrt_env.py`.",
        "3. Generate a TensorRT INT8 calibration cache using a Python calibrator that reads this manifest and applies the same RGB resize and ImageNet normalization as the PyTorch classifier.",
        "4. Build the INT8 engine from the exported ONNX and calibration cache.",
        "5. Compare PyTorch vs ONNX/TensorRT top-1/top-3 on held-out proposal crops before enabling any runtime switch.",
        "",
        "Final PTQ should use 2000 to 10000 historical proposal crops covering background, non-background, classes, brightness, defect sizes, padding and ROI positions.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare classifier INT8 PTQ crop manifest.")
    parser.add_argument("--manifest", required=True, help="classified_proposals.jsonl or proposals.jsonl with crop_path")
    parser.add_argument("--output-dir", default="artifacts/calibration/classifier_int8_ptq")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--recommended-min", type=int, default=2000)
    parser.add_argument("--recommended-max", type=int, default=10000)
    args = parser.parse_args()

    manifest = Path(args.manifest).resolve()
    rows = _collect_rows(manifest, args.limit)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_jsonl = output_dir / "classifier_int8_ptq_manifest.jsonl"
    crop_list_txt = output_dir / "classifier_int8_ptq_crops.txt"
    summary_json = output_dir / "classifier_int8_ptq_summary.json"
    readme_md = output_dir / "classifier_int8_ptq_readme.md"

    write_jsonl(manifest_jsonl, rows)
    crop_list_txt.write_text("\n".join(row["crop_path"] for row in rows) + ("\n" if rows else ""), encoding="utf-8")

    class_counts = Counter(str(row.get("classifier_class_name")) for row in rows if row.get("classifier_class_name"))
    bg_known = [row for row in rows if row.get("is_background") is not None]
    bg_count = sum(1 for row in bg_known if row.get("is_background"))
    summary = {
        "source_manifest": str(manifest),
        "source_manifest_sha256": file_sha256(manifest),
        "crop_count": len(rows),
        "recommended_range": [args.recommended_min, args.recommended_max],
        "meets_recommended_min": len(rows) >= args.recommended_min,
        "status": "sufficient_for_final_ptq" if len(rows) >= args.recommended_min else "smoke_only_insufficient_for_final_ptq",
        "background_count": bg_count,
        "non_background_count": len(bg_known) - bg_count,
        "unknown_background_count": len(rows) - len(bg_known),
        "class_counts": dict(class_counts),
        "outputs": {
            "manifest_jsonl": str(manifest_jsonl),
            "crop_list_txt": str(crop_list_txt),
            "readme_md": str(readme_md),
        },
        "preprocess_contract": {
            "input": "RGB crop",
            "resize": [224, 224],
            "resize_filter": "bilinear",
            "tensor": "float32 NCHW / 255",
            "normalize_mean": [0.485, 0.456, 0.406],
            "normalize_std": [0.229, 0.224, 0.225],
        },
        "notes": [
            "The current fixed 7-image demo does not provide enough crops for final INT8 PTQ.",
            "Use this manifest for smoke testing export and calibrator plumbing only.",
        ],
    }
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_readme(readme_md, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"PTQ calibration summary: {summary_json}")


if __name__ == "__main__":
    main()
