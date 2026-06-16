import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
from PIL import Image

from steelad.eval.report import (
    create_classifier_report,
    create_review_package,
    draw_manifest_boxes,
    export_run_manifest,
)
from steelad.utils.jsonl import write_jsonl


def _save_rgb(path: Path, wh: tuple[int, int] = (64, 32)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((wh[1], wh[0], 3), 120, dtype=np.uint8), mode="RGB").save(path)


def _make_run() -> Path:
    run_dir = Path("runs") / f"test_report_{uuid4().hex}"
    image_dir = run_dir / "normal_clean"
    image_path = image_dir / "image.jpg"
    crop_path = run_dir / "crops" / "image_p00.jpg"
    mask_path = run_dir / "masks" / "image_p00.png"
    heatmap_path = run_dir / "heatmaps" / "image.png"
    overlay_path = run_dir / "overlays" / "image.png"
    _save_rgb(image_path)
    _save_rgb(crop_path, (12, 10))
    _save_rgb(mask_path, (12, 10))
    _save_rgb(heatmap_path)
    _save_rgb(overlay_path)
    write_jsonl(
        run_dir / "classified_proposals.jsonl",
        [
            {
                "image_path": str(image_path),
                "image_id": "image",
                "label": 0,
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
                "classifier_class_name": "scratch",
                "classifier_confidence": 0.77,
                "classifier_top_k": [{"class_name": "scratch", "confidence": 0.77}],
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
    write_jsonl(run_dir / "proposals.jsonl", [])
    (run_dir / "run_metadata.json").write_text('{"stage": "unit"}', encoding="utf-8")
    return run_dir


def test_create_review_package_writes_expected_dirs_and_sheet():
    run_dir = _make_run()
    result = create_review_package(
        run_dir,
        manifest_path=run_dir / "classified_proposals.jsonl",
        top_k=1,
        random_normals=1,
        false_positive_k=1,
    )

    assert Path(result["review_sheet"]).exists()
    assert result["top_score_overlays"] == 1
    assert result["random_normal_overlays"] == 1
    assert result["false_positive_candidates"] == 1

    with Path(result["review_sheet"]).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {row["review_group"] for row in rows} == {
        "top_score_overlays",
        "random_normal_overlays",
        "false_positive_candidates",
    }
    assert any(row["classifier_class_name"] == "scratch" for row in rows)


def test_export_run_manifest_includes_summaries_and_hashes():
    run_dir = _make_run()
    create_review_package(run_dir, manifest_path=run_dir / "classified_proposals.jsonl", top_k=1)
    payload = export_run_manifest(run_dir, output=run_dir / "run_manifest.json", include_hashes=True)

    assert payload["run_id"] == run_dir.name
    assert payload["run_metadata"]["stage"] == "unit"
    assert payload["manifests"]["classified_proposals"]["summary"]["valid"] is True
    assert payload["review"]["top_score_overlays"] >= 1
    assert all("sha256" in record for record in payload["files"])

    written = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert written["run_dir"] == str(run_dir.resolve())


def test_create_classifier_report_groups_by_class():
    run_dir = _make_run()
    result = create_classifier_report(
        run_dir,
        manifest_path=run_dir / "classified_proposals.jsonl",
        top_per_class=1,
    )

    assert result["classes"] == 1
    assert result["candidate_rows"] == 1
    assert result["non_background_proposals"] == 1
    assert Path(result["summary_csv"]).exists()
    assert Path(result["candidates_csv"]).exists()

    with Path(result["summary_csv"]).open("r", encoding="utf-8-sig", newline="") as f:
        summary_rows = list(csv.DictReader(f))
    assert summary_rows[0]["classifier_class_name"] == "scratch"
    assert summary_rows[0]["proposal_count"] == "1"

    with Path(result["candidates_csv"]).open("r", encoding="utf-8-sig", newline="") as f:
        candidate_rows = list(csv.DictReader(f))
    assert candidate_rows[0]["copied_crop_path"]
    assert Path(candidate_rows[0]["copied_crop_path"]).exists()


def test_draw_manifest_boxes_writes_boxed_overlay():
    run_dir = _make_run()
    result = draw_manifest_boxes(
        run_dir / "classified_proposals.jsonl",
        run_dir / "boxed_overlays",
    )

    assert result["images"] == 1
    assert Path(result["index_csv"]).exists()
    assert (run_dir / "boxed_overlays" / "image.png").exists()
