from __future__ import annotations

import csv
import json
import random
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from steelad.utils.jsonl import read_jsonl
from steelad.utils.metadata import file_sha256, utc_now_iso


def summarize_manifest(manifest_path: str | Path) -> dict:
    rows = list(read_jsonl(manifest_path))
    nonempty = [row for row in rows if not row.get("empty")]
    images = {row.get("image_path") for row in rows}
    return {
        "rows": len(rows),
        "images": len(images),
        "nonempty_proposals": len(nonempty),
        "avg_proposals_per_image": len(nonempty) / max(len(images), 1),
    }


def validate_manifest(manifest_path: str | Path) -> dict:
    rows = list(read_jsonl(manifest_path))
    errors: list[str] = []
    image_seen: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        prefix = f"row {idx}"
        image_path = row.get("image_path")
        image_seen.add(str(image_path))
        if not image_path:
            errors.append(f"{prefix}: missing image_path")
            continue

        image_wh: tuple[int, int] | None = None
        if Path(image_path).exists():
            with Image.open(image_path) as image:
                image_wh = image.size

        roi = row.get("valid_roi_xyxy")
        if not isinstance(roi, list) or len(roi) != 4:
            errors.append(f"{prefix}: invalid valid_roi_xyxy")

        heatmap_path = row.get("heatmap_path")
        if heatmap_path and not Path(heatmap_path).exists():
            errors.append(f"{prefix}: missing heatmap_path {heatmap_path}")

        if row.get("empty"):
            if row.get("crop_path") is not None or row.get("bbox_xyxy") is not None:
                errors.append(f"{prefix}: empty row should not contain crop_path or bbox_xyxy")
            continue

        bbox = row.get("bbox_xyxy")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"{prefix}: invalid bbox_xyxy")
        elif image_wh is not None:
            x1, y1, x2, y2 = bbox
            w, h = image_wh
            if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                errors.append(f"{prefix}: bbox out of image bounds {bbox} for {image_wh}")

        crop_path = row.get("crop_path")
        if not crop_path:
            errors.append(f"{prefix}: non-empty row missing crop_path")
        elif not Path(crop_path).exists():
            errors.append(f"{prefix}: missing crop_path {crop_path}")
        else:
            with Image.open(crop_path) as crop:
                if crop.width <= 0 or crop.height <= 0:
                    errors.append(f"{prefix}: empty crop image {crop_path}")

        mask_path = row.get("mask_path")
        if mask_path and not Path(mask_path).exists():
            errors.append(f"{prefix}: missing mask_path {mask_path}")

    return {
        **summarize_manifest(manifest_path),
        "valid": not errors,
        "errors": errors,
        "image_records": len(image_seen),
    }


def _safe_name(value: Any) -> str:
    text = str(value or "none")
    text = re.sub(r"[^\w.-]+", "_", text, flags=re.UNICODE)
    return text.strip("._") or "none"


def _json_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _score(row: dict) -> float:
    try:
        return float(row.get("score") or row.get("proposal_score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _image_id(row: dict) -> str:
    if row.get("image_id"):
        return str(row["image_id"])
    image_path = row.get("image_path")
    if image_path:
        return Path(str(image_path)).stem
    proposal_id = row.get("proposal_id")
    return str(proposal_id or "unknown")


def _overlay_source(row: dict, run_dir: Path) -> Path | None:
    overlay_path = row.get("overlay_path")
    if overlay_path:
        path = Path(overlay_path)
        if path.exists():
            return path
    inferred = run_dir / "overlays" / f"{_image_id(row)}.png"
    if inferred.exists():
        return inferred
    heatmap_path = row.get("heatmap_path")
    if heatmap_path and Path(heatmap_path).exists():
        return Path(heatmap_path)
    return None


def _is_probable_normal_source(row: dict) -> bool:
    if row.get("label") == 0:
        return True
    split = str(row.get("split") or "").lower()
    if split in {"normal", "normal_train", "normal_val", "normal_clean"}:
        return True
    image_path = str(row.get("image_path") or "").replace("\\", "/").lower()
    return "/normal_clean/" in image_path or image_path.endswith("/normal_clean")


def _copy_review_overlay(row: dict, run_dir: Path, dst_dir: Path, rank: int) -> str | None:
    src = _overlay_source(row, run_dir)
    if src is None:
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    proposal_id = row.get("proposal_id") or _image_id(row)
    dst_name = f"{rank:04d}_score-{_score(row):.4f}_{_safe_name(proposal_id)}{src.suffix}"
    dst = dst_dir / dst_name
    shutil.copy2(src, dst)
    return str(dst.resolve())


def _review_sheet_row(row: dict, group: str, review_overlay_path: str | None) -> dict:
    return {
        "review_group": group,
        "image_id": _image_id(row),
        "proposal_id": row.get("proposal_id"),
        "image_path": row.get("image_path"),
        "bbox_xyxy": _json_cell(row.get("bbox_xyxy")),
        "score": _score(row),
        "score_peak": row.get("score_peak"),
        "score_mean": row.get("score_mean"),
        "crop_path": row.get("crop_path"),
        "mask_path": row.get("mask_path"),
        "heatmap_path": row.get("heatmap_path"),
        "review_overlay_path": review_overlay_path,
        "classifier_class_id": row.get("classifier_class_id"),
        "classifier_class_name": row.get("classifier_class_name"),
        "classifier_confidence": row.get("classifier_confidence"),
        "classifier_top_k": _json_cell(row.get("classifier_top_k")),
        "review_label": "",
        "review_notes": "",
    }


def create_review_package(
    run_dir: str | Path,
    manifest_path: str | Path | None = None,
    top_k: int = 50,
    random_normals: int = 50,
    false_positive_k: int = 50,
    seed: int = 42,
) -> dict:
    run_dir = Path(run_dir).resolve()
    manifest = Path(manifest_path).resolve() if manifest_path else run_dir / "proposals.jsonl"
    rows = list(read_jsonl(manifest))
    review_dir = run_dir / "review"
    top_dir = review_dir / "top_score_overlays"
    normal_dir = review_dir / "random_normal_overlays"
    fp_dir = review_dir / "false_positive_candidates"
    for directory in (top_dir, normal_dir, fp_dir):
        directory.mkdir(parents=True, exist_ok=True)

    sheet_rows: list[dict] = []
    nonempty = sorted((row for row in rows if not row.get("empty")), key=_score, reverse=True)
    for rank, row in enumerate(nonempty[: max(top_k, 0)], start=1):
        copied = _copy_review_overlay(row, run_dir, top_dir, rank)
        sheet_rows.append(_review_sheet_row(row, "top_score_overlays", copied))

    empty_rows = [row for row in rows if row.get("empty")]
    rng = random.Random(seed)
    rng.shuffle(empty_rows)
    for rank, row in enumerate(empty_rows[: max(random_normals, 0)], start=1):
        copied = _copy_review_overlay(row, run_dir, normal_dir, rank)
        sheet_rows.append(_review_sheet_row(row, "random_normal_overlays", copied))

    fp_rows = [row for row in nonempty if _is_probable_normal_source(row)]
    for rank, row in enumerate(fp_rows[: max(false_positive_k, 0)], start=1):
        copied = _copy_review_overlay(row, run_dir, fp_dir, rank)
        sheet_rows.append(_review_sheet_row(row, "false_positive_candidates", copied))

    sheet_path = review_dir / "review_sheet.csv"
    fieldnames = [
        "review_group",
        "image_id",
        "proposal_id",
        "image_path",
        "bbox_xyxy",
        "score",
        "score_peak",
        "score_mean",
        "crop_path",
        "mask_path",
        "heatmap_path",
        "review_overlay_path",
        "classifier_class_id",
        "classifier_class_name",
        "classifier_confidence",
        "classifier_top_k",
        "review_label",
        "review_notes",
    ]
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sheet_rows)

    return {
        "review_dir": str(review_dir),
        "review_sheet": str(sheet_path),
        "top_score_overlays": len(list(top_dir.glob("*"))),
        "random_normal_overlays": len(list(normal_dir.glob("*"))),
        "false_positive_candidates": len(list(fp_dir.glob("*"))),
        "sheet_rows": len(sheet_rows),
        "manifest": str(manifest),
    }


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _file_record(path: Path, run_dir: Path, include_hashes: bool) -> dict:
    stat = path.stat()
    record = {
        "relative_path": path.relative_to(run_dir).as_posix(),
        "size_bytes": stat.st_size,
        "last_write_time_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
    }
    if include_hashes:
        record["sha256"] = file_sha256(path)
    return record


def _manifest_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    result = validate_manifest(path)
    return {
        "path": str(path.resolve()),
        "summary": {key: value for key, value in result.items() if key != "errors"},
        "errors": result["errors"],
    }


def _review_summary(review_dir: Path) -> dict:
    sheet_path = review_dir / "review_sheet.csv"
    return {
        "exists": review_dir.exists(),
        "review_sheet": str(sheet_path.resolve()) if sheet_path.exists() else None,
        "classifier_summary": str((review_dir / "classifier_summary.csv").resolve())
        if (review_dir / "classifier_summary.csv").exists()
        else None,
        "classifier_candidates": str((review_dir / "classifier_candidates.csv").resolve())
        if (review_dir / "classifier_candidates.csv").exists()
        else None,
        "top_score_overlays": len(list((review_dir / "top_score_overlays").glob("*"))),
        "random_normal_overlays": len(list((review_dir / "random_normal_overlays").glob("*"))),
        "false_positive_candidates": len(list((review_dir / "false_positive_candidates").glob("*"))),
    }


def _boxed_overlay_summary(run_dir: Path) -> dict:
    full_dir = run_dir / "boxed_overlays"
    no_bg_dir = run_dir / "boxed_overlays_no_background"
    return {
        "boxed_overlays": {
            "dir": str(full_dir.resolve()) if full_dir.exists() else None,
            "index_csv": str((full_dir / "boxed_overlay_index.csv").resolve())
            if (full_dir / "boxed_overlay_index.csv").exists()
            else None,
            "images": len(list(full_dir.glob("*.png"))) if full_dir.exists() else 0,
        },
        "boxed_overlays_no_background": {
            "dir": str(no_bg_dir.resolve()) if no_bg_dir.exists() else None,
            "index_csv": str((no_bg_dir / "boxed_overlay_index.csv").resolve())
            if (no_bg_dir / "boxed_overlay_index.csv").exists()
            else None,
            "images": len(list(no_bg_dir.glob("*.png"))) if no_bg_dir.exists() else 0,
        },
    }


def export_run_manifest(
    run_dir: str | Path,
    output: str | Path | None = None,
    include_hashes: bool = True,
) -> dict:
    run_dir = Path(run_dir).resolve()
    output_path = Path(output).resolve() if output else run_dir / "run_manifest.json"
    files = [
        _file_record(path, run_dir, include_hashes)
        for path in sorted(run_dir.rglob("*"))
        if path.is_file() and path.resolve() != output_path
    ]
    payload = {
        "generated_at": utc_now_iso(),
        "run_dir": str(run_dir),
        "run_id": run_dir.name,
        "run_metadata": _read_json(run_dir / "run_metadata.json"),
        "classifier_run_metadata": _read_json(run_dir / "classifier_run_metadata.json"),
        "manifests": {
            "proposals": _manifest_report(run_dir / "proposals.jsonl"),
            "classified_proposals": _manifest_report(run_dir / "classified_proposals.jsonl"),
        },
        "review": _review_summary(run_dir / "review"),
        "boxed_overlays": _boxed_overlay_summary(run_dir),
        "files": files,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return payload


def _classifier_confidence(row: dict) -> float:
    try:
        return float(row.get("classifier_confidence") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _is_background_class(class_name: str, background_keywords: tuple[str, ...]) -> bool:
    return any(keyword and keyword in class_name for keyword in background_keywords)


def _load_box_font(size: int = 16) -> ImageFont.ImageFont:
    for path in (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _label_for_box(row: dict) -> str:
    class_name = row.get("classifier_class_name")
    confidence = row.get("classifier_confidence")
    if class_name:
        try:
            conf_text = f"{float(confidence):.2f}" if confidence is not None else ""
        except (TypeError, ValueError):
            conf_text = ""
        return f"{class_name} {conf_text}".strip()
    return f"{row.get('proposal_id') or ''} s={_score(row):.2f}".strip()


def _box_color(row: dict, background_keywords: tuple[str, ...]) -> tuple[int, int, int]:
    class_name = str(row.get("classifier_class_name") or "")
    if _is_background_class(class_name, background_keywords):
        return (0, 168, 255)
    if class_name:
        return (255, 204, 0)
    return (255, 80, 80)


def _draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    label: str,
    color: tuple[int, int, int],
    font: ImageFont.ImageFont,
    bounds_xyxy: list[int] | tuple[int, int, int, int] | None = None,
) -> None:
    if not label:
        return
    x, y = xy
    bx1, by1, bx2, by2 = bounds_xyxy if bounds_xyxy is not None else (0, 0, 10**9, 10**9)
    bbox = draw.textbbox((x, y), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = min(max(x, bx1), max(bx1, bx2 - text_w - 8))
    label_y = y - text_h - 6
    if label_y < by1:
        label_y = min(max(by1, y + 4), max(by1, by2 - text_h - 6))
    draw.rectangle([x, label_y, x + text_w + 8, label_y + text_h + 6], fill=color)
    draw.text((x + 4, label_y + 3), label, fill=(0, 0, 0), font=font)


def _display_bbox(
    row: dict,
    image_wh: tuple[int, int],
    use_expanded_bbox: bool,
    clip_to_roi: bool,
) -> list[int]:
    bbox = [int(value) for value in row["bbox_xyxy"]]
    clip_xyxy = row.get("valid_roi_xyxy") if clip_to_roi else None
    if not use_expanded_bbox:
        return bbox
    crop_bbox = row.get("crop_bbox_xyxy")
    if isinstance(crop_bbox, list) and len(crop_bbox) == 4:
        return [int(value) for value in crop_bbox]
    from steelad.postprocess.crops import expand_bbox

    return expand_bbox(
        bbox,
        int(row.get("padding") or 0),
        image_wh,
        clip_xyxy=clip_xyxy,
    )


def draw_manifest_boxes(
    manifest_path: str | Path,
    out_dir: str | Path,
    max_images: int | None = None,
    include_background: bool = True,
    use_expanded_bbox: bool = True,
    clip_to_roi: bool = True,
    draw_roi: bool = True,
    background_keywords: tuple[str, ...] = ("背景",),
) -> dict:
    manifest = Path(manifest_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in read_jsonl(manifest):
        image_path = row.get("image_path")
        if not image_path or row.get("empty") or not row.get("bbox_xyxy"):
            continue
        class_name = str(row.get("classifier_class_name") or "")
        if not include_background and _is_background_class(class_name, background_keywords):
            continue
        grouped[str(image_path)].append(row)

    font = _load_box_font()
    index_rows: list[dict[str, Any]] = []
    written = 0
    for image_path, rows in sorted(grouped.items(), key=lambda item: Path(item[0]).name):
        if max_images is not None and written >= max_images:
            break
        path = Path(image_path)
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        rows = sorted(rows, key=lambda row: (_score(row), _classifier_confidence(row)), reverse=True)
        roi_xyxy = rows[0].get("valid_roi_xyxy") if rows else None
        if draw_roi and isinstance(roi_xyxy, list) and len(roi_xyxy) == 4:
            rx1, ry1, rx2, ry2 = [int(value) for value in roi_xyxy]
            draw.line([(rx1, ry1), (rx1, ry2)], fill=(0, 255, 120), width=2)
            draw.line([(rx2, ry1), (rx2, ry2)], fill=(0, 255, 120), width=2)
        for row in rows:
            x1, y1, x2, y2 = _display_bbox(row, image.size, use_expanded_bbox, clip_to_roi)
            color = _box_color(row, background_keywords)
            for offset in range(3):
                draw.rectangle([x1 - offset, y1 - offset, x2 + offset, y2 + offset], outline=color)
            _draw_label(draw, (x1, y1), _label_for_box(row), color, font, bounds_xyxy=roi_xyxy)

        out_path = out_dir / f"{path.stem}.png"
        image.save(out_path)
        written += 1
        index_rows.append(
            {
                "image_id": path.stem,
                "image_path": str(path.resolve()),
                "boxed_overlay_path": str(out_path),
                "proposal_count": len(rows),
                "top_classes": _json_cell(
                    [
                        {
                            "class_name": row.get("classifier_class_name"),
                            "confidence": row.get("classifier_confidence"),
                            "bbox_xyxy": row.get("bbox_xyxy"),
                        }
                        for row in rows[:5]
                    ]
                ),
            }
        )

    index_path = out_dir / "boxed_overlay_index.csv"
    with index_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = ["image_id", "image_path", "boxed_overlay_path", "proposal_count", "top_classes"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(index_rows)

    return {
        "manifest": str(manifest),
        "out_dir": str(out_dir),
        "index_csv": str(index_path),
        "images": written,
        "include_background": include_background,
        "use_expanded_bbox": use_expanded_bbox,
        "clip_to_roi": clip_to_roi,
        "draw_roi": draw_roi,
    }


def _copy_candidate_file(
    src_path: str | None,
    dst_dir: Path,
    rank: int,
    row: dict,
    score: float,
) -> str | None:
    if not src_path:
        return None
    src = Path(src_path)
    if not src.exists():
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    proposal_id = _safe_name(row.get("proposal_id") or _image_id(row))
    dst = dst_dir / f"{rank:04d}_conf-{score:.4f}_{proposal_id}{src.suffix}"
    shutil.copy2(src, dst)
    return str(dst.resolve())


def create_classifier_report(
    run_dir: str | Path,
    manifest_path: str | Path | None = None,
    top_per_class: int = 50,
    background_keywords: tuple[str, ...] = ("背景",),
) -> dict:
    run_dir = Path(run_dir).resolve()
    manifest = Path(manifest_path).resolve() if manifest_path else run_dir / "classified_proposals.jsonl"
    rows = [row for row in read_jsonl(manifest) if not row.get("empty") and row.get("classifier_class_name")]

    review_dir = run_dir / "review"
    summary_path = review_dir / "classifier_summary.csv"
    candidates_path = review_dir / "classifier_candidates.csv"
    crop_root = review_dir / "classifier_top_crops"
    overlay_root = review_dir / "classifier_top_overlays"
    review_dir.mkdir(parents=True, exist_ok=True)

    by_class: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_class[str(row.get("classifier_class_name"))].append(row)

    summary_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    for class_name in sorted(by_class):
        class_rows = sorted(by_class[class_name], key=_classifier_confidence, reverse=True)
        confidences = [_classifier_confidence(row) for row in class_rows]
        proposal_scores = [_score(row) for row in class_rows]
        class_id = class_rows[0].get("classifier_class_id")
        summary_rows.append(
            {
                "classifier_class_id": class_id,
                "classifier_class_name": class_name,
                "is_background": _is_background_class(class_name, background_keywords),
                "proposal_count": len(class_rows),
                "image_count": len({row.get("image_path") for row in class_rows}),
                "mean_confidence": sum(confidences) / max(len(confidences), 1),
                "max_confidence": max(confidences) if confidences else 0.0,
                "mean_proposal_score": sum(proposal_scores) / max(len(proposal_scores), 1),
            }
        )

        safe_class = _safe_name(f"{class_id}_{class_name}")
        for rank, row in enumerate(class_rows[: max(top_per_class, 0)], start=1):
            copied_crop = _copy_candidate_file(
                row.get("crop_path"),
                crop_root / safe_class,
                rank,
                row,
                _classifier_confidence(row),
            )
            copied_overlay = _copy_candidate_file(
                str(_overlay_source(row, run_dir)) if _overlay_source(row, run_dir) else None,
                overlay_root / safe_class,
                rank,
                row,
                _classifier_confidence(row),
            )
            candidate_rows.append(
                {
                    "classifier_class_id": class_id,
                    "classifier_class_name": class_name,
                    "is_background": _is_background_class(class_name, background_keywords),
                    "rank_in_class": rank,
                    "classifier_confidence": _classifier_confidence(row),
                    "proposal_score": _score(row),
                    "image_id": _image_id(row),
                    "proposal_id": row.get("proposal_id"),
                    "image_path": row.get("image_path"),
                    "bbox_xyxy": _json_cell(row.get("bbox_xyxy")),
                    "crop_path": row.get("crop_path"),
                    "mask_path": row.get("mask_path"),
                    "heatmap_path": row.get("heatmap_path"),
                    "copied_crop_path": copied_crop,
                    "copied_overlay_path": copied_overlay,
                    "classifier_top_k": _json_cell(row.get("classifier_top_k")),
                    "review_label": "",
                    "review_notes": "",
                }
            )

    with summary_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "classifier_class_id",
            "classifier_class_name",
            "is_background",
            "proposal_count",
            "image_count",
            "mean_confidence",
            "max_confidence",
            "mean_proposal_score",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    with candidates_path.open("w", encoding="utf-8-sig", newline="") as f:
        fieldnames = [
            "classifier_class_id",
            "classifier_class_name",
            "is_background",
            "rank_in_class",
            "classifier_confidence",
            "proposal_score",
            "image_id",
            "proposal_id",
            "image_path",
            "bbox_xyxy",
            "crop_path",
            "mask_path",
            "heatmap_path",
            "copied_crop_path",
            "copied_overlay_path",
            "classifier_top_k",
            "review_label",
            "review_notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidate_rows)

    background_count = sum(
        row["proposal_count"] for row in summary_rows if row["is_background"]
    )
    return {
        "manifest": str(manifest),
        "summary_csv": str(summary_path),
        "candidates_csv": str(candidates_path),
        "classes": len(summary_rows),
        "candidate_rows": len(candidate_rows),
        "classified_proposals": len(rows),
        "background_proposals": background_count,
        "non_background_proposals": len(rows) - background_count,
        "top_per_class": top_per_class,
    }
