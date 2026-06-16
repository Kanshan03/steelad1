from pathlib import Path

import numpy as np
from PIL import Image

from steelad.eval.report import validate_manifest
from steelad.utils.jsonl import write_jsonl


def test_validate_manifest_accepts_nonempty_and_empty_rows():
    root = Path("runs/test_manifest_validation")
    root.mkdir(parents=True, exist_ok=True)
    image_path = root / "image.jpg"
    crop_path = root / "crop.jpg"
    mask_path = root / "mask.png"
    heatmap_path = root / "heatmap.png"
    Image.fromarray(np.full((32, 64), 80, dtype=np.uint8), mode="L").save(image_path)
    Image.fromarray(np.full((10, 12, 3), 120, dtype=np.uint8), mode="RGB").save(crop_path)
    Image.fromarray(np.full((10, 12), 255, dtype=np.uint8), mode="L").save(mask_path)
    Image.fromarray(np.full((32, 64, 3), 10, dtype=np.uint8), mode="RGB").save(heatmap_path)
    manifest = root / "proposals.jsonl"
    write_jsonl(
        manifest,
        [
            {
                "image_path": str(image_path),
                "image_id": "image",
                "valid_roi_xyxy": [0, 0, 64, 32],
                "proposal_id": "image_p00",
                "bbox_xyxy": [1, 2, 20, 22],
                "score": 0.9,
                "score_peak": 1.0,
                "score_mean": 0.8,
                "crop_path": str(crop_path),
                "mask_path": str(mask_path),
                "heatmap_path": str(heatmap_path),
                "empty": False,
            },
            {
                "image_path": str(image_path),
                "image_id": "image",
                "valid_roi_xyxy": [0, 0, 64, 32],
                "proposal_id": None,
                "bbox_xyxy": None,
                "score": 0.0,
                "score_peak": 0.0,
                "score_mean": 0.0,
                "crop_path": None,
                "mask_path": None,
                "heatmap_path": str(heatmap_path),
                "empty": True,
            },
        ],
    )

    result = validate_manifest(manifest)
    assert result["valid"] is True
    assert result["errors"] == []


def test_validate_manifest_rejects_bad_bbox():
    root = Path("runs/test_manifest_validation_bad")
    root.mkdir(parents=True, exist_ok=True)
    image_path = root / "image.jpg"
    crop_path = root / "crop.jpg"
    heatmap_path = root / "heatmap.png"
    Image.fromarray(np.full((32, 64), 80, dtype=np.uint8), mode="L").save(image_path)
    Image.fromarray(np.full((10, 12, 3), 120, dtype=np.uint8), mode="RGB").save(crop_path)
    Image.fromarray(np.full((32, 64, 3), 10, dtype=np.uint8), mode="RGB").save(heatmap_path)
    manifest = root / "proposals.jsonl"
    write_jsonl(
        manifest,
        [
            {
                "image_path": str(image_path),
                "valid_roi_xyxy": [0, 0, 64, 32],
                "bbox_xyxy": [1, 2, 200, 22],
                "crop_path": str(crop_path),
                "heatmap_path": str(heatmap_path),
                "empty": False,
            }
        ],
    )

    result = validate_manifest(manifest)
    assert result["valid"] is False
    assert any("bbox out of image bounds" in error for error in result["errors"])
