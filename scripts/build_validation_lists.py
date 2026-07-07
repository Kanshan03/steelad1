from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from steelad.config import load_config
from steelad.utils.jsonl import read_jsonl

BACKGROUND_KEYWORDS = ("背景",)
DEFAULT_KEY_IDS = "1016,1040,1042,1090,1139,1188,1209"


def _parse_key_ids(text: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        key = part.strip()
        if key and key not in seen:
            out.append(key)
            seen.add(key)
    return out


def _read_index(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return list(read_jsonl(path))


def _scan_images(root: Path, split: str, label: int | None) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.glob("*.jpg")):
        records.append(
            {
                "image_path": str(path.resolve()),
                "image_id": path.stem,
                "split": split,
                "label": label,
                "width": None,
                "height": None,
                "valid_roi_xyxy": None,
            }
        )
    return records


def _image_id_from_record(record: dict[str, Any]) -> str:
    if record.get("image_id"):
        return str(record["image_id"])
    return Path(str(record["image_path"])).stem


def _score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _is_background(row: dict[str, Any]) -> bool | None:
    class_name = row.get("classifier_class_name")
    if class_name is None:
        return None
    return any(keyword in str(class_name) for keyword in BACKGROUND_KEYWORDS)


def _baseline_rows_by_image(manifest: Path) -> dict[str, list[dict[str, Any]]]:
    if not manifest.exists():
        return {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(manifest):
        image_id = str(row.get("image_id") or Path(str(row.get("image_path") or "")).stem)
        if image_id:
            grouped[image_id].append(row)
    return grouped


def _proposal_bucket(count: int) -> str:
    if count <= 0:
        return "0"
    if count <= 5:
        return "1-5"
    if count <= 20:
        return "6-20"
    return "gt20"


def _roi_width(record: dict[str, Any]) -> int:
    roi = record.get("valid_roi_xyxy")
    if isinstance(roi, list) and len(roi) == 4:
        return max(0, int(roi[2]) - int(roi[0]))
    width = record.get("width")
    return int(width) if width else 0


def _quantile_bucket(value: float, p90: float, p99: float) -> str:
    if value <= 0:
        return "none"
    if value >= p99:
        return "p99"
    if value >= p90:
        return "p90"
    return "mid"


def _roi_width_bucket(width: int, q33: float, q66: float) -> str:
    if width <= 0:
        return "unknown"
    if width <= q33:
        return "narrow"
    if width <= q66:
        return "medium"
    return "wide"


def _edge_proximity(rows: list[dict[str, Any]], edge_px: int) -> bool:
    for row in rows:
        if row.get("empty") or not row.get("bbox_xyxy"):
            continue
        roi = row.get("valid_roi_xyxy")
        bbox = row.get("bbox_xyxy")
        if not isinstance(roi, list) or len(roi) != 4 or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(value) for value in bbox]
        rx1, ry1, rx2, ry2 = [int(value) for value in roi]
        if (
            abs(x1 - rx1) <= edge_px
            or abs(x2 - rx2) <= edge_px
            or abs(y1 - ry1) <= edge_px
            or abs(y2 - ry2) <= edge_px
        ):
            return True
    return False


def _dark_blob_trigger_passes(crop: np.ndarray, dcfg: dict[str, Any]) -> bool:
    trigger_cfg = dcfg.get("trigger", {})
    if not isinstance(trigger_cfg, dict):
        trigger_cfg = {}
    if not bool(trigger_cfg.get("enabled", dcfg.get("trigger_enabled", False))):
        return True
    if crop.size == 0:
        return False

    import cv2

    h, w = crop.shape
    max_side = max(16, int(trigger_cfg.get("downsample_max_side", 512)))
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        small = cv2.resize(
            crop,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = crop

    sigma = float(dcfg.get("background_sigma", 31.0)) * scale
    if sigma > 0:
        background = cv2.GaussianBlur(
            small,
            (0, 0),
            sigmaX=max(sigma, 0.1),
            sigmaY=max(sigma, 0.1),
            borderType=cv2.BORDER_REFLECT101,
        )
    else:
        background = small
    residual = np.maximum(background - small, 0.0).astype(np.float32)
    if residual.size == 0:
        return False

    min_contrast = float(dcfg.get("min_contrast", 18.0))
    peak_threshold = float(trigger_cfg.get("min_peak_contrast", min_contrast * 0.70))
    if float(residual.max()) >= peak_threshold:
        return True
    quantile = float(trigger_cfg.get("contrast_quantile", 0.995))
    quantile_threshold = float(trigger_cfg.get("min_quantile_contrast", min_contrast * 0.50))
    return float(np.quantile(residual, quantile)) >= quantile_threshold


def _top_classifier_class(rows: list[dict[str, Any]]) -> str:
    classified = [
        row
        for row in rows
        if not row.get("empty") and row.get("classifier_class_name") and _is_background(row) is False
    ]
    if not classified:
        classified = [row for row in rows if not row.get("empty") and row.get("classifier_class_name")]
    if not classified:
        return "unclassified"
    row = max(classified, key=lambda item: float(item.get("classifier_confidence") or 0.0))
    return str(row.get("classifier_class_name") or "unclassified")


def _dark_blob_bucket(record: dict[str, Any], dark_blob_cfg: dict[str, Any]) -> str:
    image_path = Path(str(record.get("image_path") or ""))
    roi = record.get("valid_roi_xyxy")
    if not image_path.exists() or not isinstance(roi, list) or len(roi) != 4:
        return "unknown"
    try:
        import cv2

        gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return "unknown"
        rx1, ry1, rx2, ry2 = [int(value) for value in roi]
        crop = gray[ry1:ry2, rx1:rx2].astype(np.float32)
        return "trigger" if _dark_blob_trigger_passes(crop, dark_blob_cfg) else "no_trigger"
    except Exception:
        return "unknown"


def _features_for_records(
    records: list[dict[str, Any]],
    baseline_rows: dict[str, list[dict[str, Any]]],
    dark_blob_cfg: dict[str, Any],
    edge_px: int,
) -> list[dict[str, Any]]:
    top_scores = []
    widths = []
    for record in records:
        image_id = _image_id_from_record(record)
        rows = [row for row in baseline_rows.get(image_id, []) if not row.get("empty")]
        top_scores.append(max((_score(row) for row in rows), default=0.0))
        widths.append(_roi_width(record))

    score_arr = np.asarray(top_scores, dtype=np.float32) if top_scores else np.asarray([0.0])
    width_arr = np.asarray([value for value in widths if value > 0], dtype=np.float32)
    p90 = float(np.quantile(score_arr, 0.90))
    p99 = float(np.quantile(score_arr, 0.99))
    q33 = float(np.quantile(width_arr, 0.33)) if width_arr.size else 0.0
    q66 = float(np.quantile(width_arr, 0.66)) if width_arr.size else 0.0

    features: list[dict[str, Any]] = []
    for record, top_score, width in zip(records, top_scores, widths, strict=True):
        image_id = _image_id_from_record(record)
        rows = [row for row in baseline_rows.get(image_id, []) if not row.get("empty")]
        proposal_count = len(rows)
        feature = {
            "image_id": image_id,
            "image_path": str(Path(str(record["image_path"])).resolve()),
            "proposal_count": proposal_count,
            "proposal_count_bucket": _proposal_bucket(proposal_count),
            "top_score": float(top_score),
            "top_score_bucket": _quantile_bucket(float(top_score), p90, p99),
            "dark_blob_bucket": _dark_blob_bucket(record, dark_blob_cfg),
            "roi_width": int(width),
            "roi_width_bucket": _roi_width_bucket(int(width), q33, q66),
            "edge_proximity": _edge_proximity(rows, edge_px),
            "classifier_class": _top_classifier_class(rows),
        }
        feature["stratum"] = "|".join(
            [
                feature["proposal_count_bucket"],
                feature["top_score_bucket"],
                feature["dark_blob_bucket"],
                feature["roi_width_bucket"],
                "edge" if feature["edge_proximity"] else "non_edge",
                feature["classifier_class"],
            ]
        )
        features.append(feature)
    return features


def _stratified_sample(features: list[dict[str, Any]], target: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for feature in features:
        groups[str(feature["stratum"])].append(feature)
    for group in groups.values():
        rng.shuffle(group)

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    keys = sorted(groups)
    while len(selected) < target:
        progressed = False
        for key in keys:
            group = groups[key]
            while group:
                item = group.pop()
                image_path = str(item["image_path"])
                if image_path in seen:
                    continue
                selected.append(item)
                seen.add(image_path)
                progressed = True
                break
            if len(selected) >= target:
                break
        if not progressed:
            break
    return selected


def _write_list(path: Path, records: list[dict[str, Any]] | list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for record in records:
        if isinstance(record, Path):
            lines.append(str(record.resolve()))
        else:
            lines.append(str(Path(str(record["image_path"])).resolve()))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _resolve_key_paths(key_ids: list[str], raw_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for image_id in key_ids:
        candidate = Path(image_id)
        path = candidate if candidate.exists() else raw_dir / f"{image_id}.jpg"
        if not path.exists():
            raise FileNotFoundError(f"Key image not found: {image_id} -> {path}")
        paths.append(path.resolve())
    return paths


def _summary_counts(features: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    keys = [
        "proposal_count_bucket",
        "top_score_bucket",
        "dark_blob_bucket",
        "roi_width_bucket",
        "classifier_class",
    ]
    summary: dict[str, dict[str, int]] = {}
    for key in keys:
        counts: dict[str, int] = defaultdict(int)
        for feature in features:
            counts[str(feature[key])] += 1
        summary[key] = dict(sorted(counts.items()))
    edge_counts: dict[str, int] = defaultdict(int)
    for feature in features:
        edge_counts["edge" if feature["edge_proximity"] else "non_edge"] += 1
    summary["edge_proximity"] = dict(sorted(edge_counts.items()))
    return summary


def _wide_large_records(
    records: list[dict[str, Any]],
    *,
    min_width: int,
    max_count: int,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for record in records:
        try:
            width = int(record.get("width") or 0)
        except (TypeError, ValueError):
            width = 0
        if width >= min_width:
            candidates.append(record)
            continue
        roi_width = _roi_width(record)
        if roi_width >= min_width:
            candidates.append(record)

    return sorted(
        candidates,
        key=lambda item: (
            int(item.get("width") or 0),
            int(item.get("height") or 0),
            _image_id_from_record(item),
        ),
        reverse=True,
    )[:max_count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build P4 validation image lists.")
    parser.add_argument("--key-ids", default=DEFAULT_KEY_IDS)
    parser.add_argument("--out-dir", default="runs/validation_sets")
    parser.add_argument("--raw-dir", default="data/raw_unlabeled")
    parser.add_argument("--raw-index", default="runs/formal_data_index/raw_unlabeled.jsonl")
    parser.add_argument("--normal-index", default="runs/formal_data_index/normal_val.jsonl")
    parser.add_argument("--synthetic-index", default="runs/formal_data_index/synthetic_val.jsonl")
    parser.add_argument(
        "--baseline-manifest",
        default="runs/formal_raw_unlabeled_infer_v2/classified_proposals.jsonl",
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--trigger-profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--raw-300-size", type=int, default=300)
    parser.add_argument("--raw-500-size", type=int, default=500)
    parser.add_argument("--wide-large-size", type=int, default=50)
    parser.add_argument("--wide-min-width", type=int, default=2048)
    parser.add_argument("--edge-px", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    raw_dir = Path(args.raw_dir).resolve()
    key_paths = _resolve_key_paths(_parse_key_ids(args.key_ids), raw_dir)

    raw_records = _read_index(Path(args.raw_index))
    if not raw_records:
        raw_records = _scan_images(raw_dir, "raw_unlabeled", None)
    normal_records = _read_index(Path(args.normal_index))
    if not normal_records:
        normal_records = _scan_images(Path("data/normal_clean"), "normal_val", 0)
    synthetic_records = _read_index(Path(args.synthetic_index))
    if not synthetic_records:
        synthetic_records = _scan_images(Path("data/test_pasted_defects"), "synthetic_val", 1)

    baseline_rows = _baseline_rows_by_image(Path(args.baseline_manifest))
    cfg = load_config(Path(args.config), Path(args.trigger_profile))
    dark_blob_cfg = dict(cfg.postprocess.get("dark_blob", {}))
    raw_features = _features_for_records(raw_records, baseline_rows, dark_blob_cfg, int(args.edge_px))

    raw500 = _stratified_sample(raw_features, min(int(args.raw_500_size), len(raw_features)), int(args.seed))
    raw300 = raw500[: min(int(args.raw_300_size), len(raw500))]
    wide_large = _wide_large_records(
        [*raw_records, *normal_records, *synthetic_records],
        min_width=int(args.wide_min_width),
        max_count=int(args.wide_large_size),
    )

    _write_list(out_dir / "key_set.txt", key_paths)
    _write_list(out_dir / "raw_stratified_300.txt", raw300)
    _write_list(out_dir / "raw_stratified_500.txt", raw500)
    _write_list(out_dir / "normal_val.txt", normal_records)
    _write_list(out_dir / "synthetic_val.txt", synthetic_records)
    _write_list(out_dir / "wide_large.txt", wide_large)

    summary = {
        "out_dir": str(out_dir),
        "key_ids": _parse_key_ids(args.key_ids),
        "key_set": len(key_paths),
        "raw_records": len(raw_records),
        "raw_stratified_300": len(raw300),
        "raw_stratified_500": len(raw500),
        "normal_val": len(normal_records),
        "synthetic_val": len(synthetic_records),
        "wide_large": len(wide_large),
        "wide_large_min_width": int(args.wide_min_width),
        "seed": int(args.seed),
        "stratification": {
            "considered_features": [
                "baseline proposal count: 0, 1-5, 6-20, >20",
                "top score p90/p99",
                "dark_blob trigger",
                "ROI width bucket",
                "edge proximity",
                "classifier top non-background class",
            ],
            "raw_all_counts": _summary_counts(raw_features),
            "raw_300_counts": _summary_counts(raw300),
            "raw_500_counts": _summary_counts(raw500),
        },
        "outputs": {
            "key_set": str(out_dir / "key_set.txt"),
            "raw_stratified_300": str(out_dir / "raw_stratified_300.txt"),
            "raw_stratified_500": str(out_dir / "raw_stratified_500.txt"),
            "normal_val": str(out_dir / "normal_val.txt"),
            "synthetic_val": str(out_dir / "synthetic_val.txt"),
            "wide_large": str(out_dir / "wide_large.txt"),
        },
    }
    (out_dir / "selection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary["outputs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
