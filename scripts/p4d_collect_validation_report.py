from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np

DIFF_FILES = {
    "proposal": "proposal_diff_vs_baseline.json",
    "bbox": "bbox_diff_vs_baseline.json",
    "score": "score_diff_vs_baseline.json",
    "classifier": "classifier_diff_vs_baseline.json",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _float(row: dict[str, Any], key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        return 0.0
    return float(value)


def _int(row: dict[str, Any], key: str) -> int:
    value = row.get(key)
    if value in (None, ""):
        return 0
    return int(float(value))


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "std": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p99": float(np.quantile(arr, 0.99)),
        "max": float(arr.max()),
    }


def _score(row: dict[str, Any]) -> float:
    try:
        return float(row.get("score") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = [int(value) for value in a]
    bx1, by1, bx2, by2 = [int(value) for value in b]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _center_distance(a: list[int], b: list[int]) -> float:
    acx = 0.5 * (float(a[0]) + float(a[2]))
    acy = 0.5 * (float(a[1]) + float(a[3]))
    bcx = 0.5 * (float(b[0]) + float(b[2]))
    bcy = 0.5 * (float(b[1]) + float(b[3]))
    return float(((acx - bcx) ** 2 + (acy - bcy) ** 2) ** 0.5)


def _rows_by_image(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("empty") or not row.get("bbox_xyxy"):
            continue
        image_id = str(row.get("image_id") or Path(str(row.get("image_path") or "")).stem)
        grouped.setdefault(image_id, []).append(row)
    return grouped


def _main_candidate_stats(dataset_dir: Path) -> dict[str, Any]:
    baseline = _rows_by_image(_read_jsonl(dataset_dir / "baseline" / "classified_proposals.jsonl"))
    candidate = _rows_by_image(_read_jsonl(dataset_dir / "candidate" / "classified_proposals.jsonl"))
    records: list[dict[str, Any]] = []
    for image_id, baseline_rows in baseline.items():
        if not baseline_rows:
            continue
        reference = max(baseline_rows, key=_score)
        ref_bbox = [int(value) for value in reference["bbox_xyxy"]]
        best_row: dict[str, Any] | None = None
        best_iou = -1.0
        for cand in candidate.get(image_id, []):
            cand_bbox = [int(value) for value in cand["bbox_xyxy"]]
            iou = _bbox_iou(ref_bbox, cand_bbox)
            if iou > best_iou:
                best_iou = iou
                best_row = cand
        cand_bbox = [int(value) for value in best_row["bbox_xyxy"]] if best_row else None
        records.append(
            {
                "image_id": image_id,
                "reference_proposal_id": reference.get("proposal_id"),
                "candidate_proposal_id": best_row.get("proposal_id") if best_row else None,
                "reference_bbox": ref_bbox,
                "candidate_bbox": cand_bbox,
                "iou": 0.0 if best_iou < 0.0 else float(best_iou),
                "center_distance_px": _center_distance(ref_bbox, cand_bbox) if cand_bbox else 0.0,
                "reference_score": _score(reference),
                "candidate_score": _score(best_row) if best_row else 0.0,
            }
        )
    ious = [float(row["iou"]) for row in records]
    centers = [float(row["center_distance_px"]) for row in records]
    return {
        "image_count": len(records),
        "min_iou": min(ious) if ious else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "max_center_distance_px": max(centers) if centers else 0.0,
        "worst": sorted(records, key=lambda item: float(item["iou"]))[:20],
    }


def _append_jsonl(src: Path, dst: Path, dataset: str) -> int:
    if not src.exists():
        return 0
    count = 0
    with src.open("r", encoding="utf-8") as f_in, dst.open("a", encoding="utf-8") as f_out:
        for line in f_in:
            if not line.strip():
                continue
            row = json.loads(line)
            row["dataset"] = dataset
            f_out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            count += 1
    return count


def _copy_overlay_review(src: Path, dst: Path, dataset: str) -> dict[str, Any]:
    out: dict[str, Any] = {"dataset": dataset, "source": str(src), "groups": {}}
    if not src.exists():
        out["available"] = False
        return out
    out["available"] = True
    for group_dir in sorted(path for path in src.iterdir() if path.is_dir()):
        target = dst / dataset / group_dir.name
        target.mkdir(parents=True, exist_ok=True)
        files = []
        for source_file in sorted(group_dir.glob("*.png")):
            dest_file = target / source_file.name
            shutil.copy2(source_file, dest_file)
            files.append(str(dest_file))
        out["groups"][group_dir.name] = {"count": len(files), "files": files}
    selection = src / "selection.json"
    if selection.exists():
        target_selection = dst / dataset / "selection.json"
        target_selection.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(selection, target_selection)
        out["selection"] = str(target_selection)
    return out


def _read_per_image(path: Path, dataset: str) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row = dict(row)
            row["dataset"] = dataset
            rows.append(row)
    return rows


def _write_per_image(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ["dataset"]
    seen = {"dataset"}
    for row in rows:
        for key in row:
            if key not in seen:
                fieldnames.append(key)
                seen.add(key)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _profile_flags(summary: dict[str, Any], key: str) -> dict[str, Any]:
    observability = summary.get(key, {}).get("backend_observability", {})
    return {
        "fallback_count": int(observability.get("fallback_count") or 0),
        "degraded_fast_path": bool(observability.get("degraded_fast_path")),
        "profile_invalid_for_speed": bool(observability.get("profile_invalid_for_speed")),
        "feature_backend_actual": observability.get("feature_backend_actual"),
        "knn_backend_actual": observability.get("knn_backend_actual"),
        "map_rebuild_backend_actual": observability.get("map_rebuild_backend_actual"),
        "aux_map_backend_actual": observability.get("aux_map_backend_actual"),
        "dark_blob_backend_actual": observability.get("dark_blob_backend_actual"),
    }


def _dataset_status(summary: dict[str, Any], rows: list[dict[str, Any]], dataset_dir: Path) -> dict[str, Any]:
    candidate_flags = _profile_flags(summary, "candidate")
    classifier = summary.get("classifier", {})
    bbox = summary.get("bbox", {})
    proposal = summary.get("proposal", {})
    max_delta = max((_int(row, "proposal_count_delta") for row in rows), default=0)
    min_delta = min((_int(row, "proposal_count_delta") for row in rows), default=0)
    return {
        "image_count": int(summary.get("image_count") or 0),
        "baseline_proposal_count": int(proposal.get("baseline_count") or 0),
        "candidate_proposal_count": int(proposal.get("candidate_count") or 0),
        "proposal_count_delta": int(proposal.get("delta") or 0),
        "proposal_count_delta_min": min_delta,
        "proposal_count_delta_max": max_delta,
        "bbox_min_iou": float(bbox.get("min_iou") or 0.0),
        "bbox_max_center_distance_px": float(bbox.get("max_center_distance_px") or 0.0),
        "main_candidate_bbox": _main_candidate_stats(dataset_dir),
        "classifier_background_match_rate": float(classifier.get("background_match_rate") or 0.0),
        "classifier_top1_match_rate": float(classifier.get("top1_match_rate") or 0.0),
        "classifier_top3_exact_match_rate": float(classifier.get("top3_exact_match_rate") or 0.0),
        "non_background_missed_count": int(classifier.get("non_background_missed_count") or 0),
        "extra_non_background_count": int(classifier.get("extra_non_background_count") or 0),
        "candidate": candidate_flags,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect P4-D validation slices into one report directory.")
    parser.add_argument("--root-dir", default="runs/p4d_fast_profile_validation")
    parser.add_argument("--stage", default="p4d_fast_profile_validation")
    parser.add_argument("--baseline-profile", default="configs/profiles/formal_5070_recall.yaml")
    parser.add_argument("--candidate-profile", default="configs/profiles/fast_5070_candidate.yaml")
    parser.add_argument("--datasets", nargs="+", default=["key_set", "raw_300", "raw_500", "normal_val", "synthetic_val", "wide_large"])
    args = parser.parse_args()

    root_dir = Path(args.root_dir).resolve()
    root_dir.mkdir(parents=True, exist_ok=True)
    overlay_root = root_dir / "overlay_review"
    if overlay_root.exists():
        shutil.rmtree(overlay_root)
    overlay_root.mkdir(parents=True, exist_ok=True)

    for report_name in ("missed_candidate_report.jsonl", "extra_candidate_report.jsonl"):
        target = root_dir / report_name
        if target.exists():
            target.unlink()

    dataset_reports: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    overlay_reports = []
    missed_total = 0
    extra_total = 0

    for dataset in args.datasets:
        dataset_dir = root_dir / dataset
        summary_path = dataset_dir / "validation_summary.json"
        if not summary_path.exists():
            dataset_reports[dataset] = {"available": False, "run_dir": str(dataset_dir)}
            continue

        summary = _read_json(summary_path)
        rows = _read_per_image(dataset_dir / "per_image_metrics.csv", dataset)
        all_rows.extend(rows)
        missed_count = _append_jsonl(dataset_dir / "missed_candidate_report.jsonl", root_dir / "missed_candidate_report.jsonl", dataset)
        extra_count = _append_jsonl(dataset_dir / "extra_candidate_report.jsonl", root_dir / "extra_candidate_report.jsonl", dataset)
        missed_total += missed_count
        extra_total += extra_count
        overlay_reports.append(_copy_overlay_review(dataset_dir / "overlay_review", overlay_root, dataset))

        dataset_reports[dataset] = {
            "available": True,
            "run_dir": str(dataset_dir),
            "summary": _dataset_status(summary, rows, dataset_dir),
            "outputs": {
                "validation_summary": str(summary_path),
                **{key: str(dataset_dir / file_name) for key, file_name in DIFF_FILES.items()},
                "per_image_metrics": str(dataset_dir / "per_image_metrics.csv"),
                "missed_report": str(dataset_dir / "missed_candidate_report.jsonl"),
                "extra_report": str(dataset_dir / "extra_candidate_report.jsonl"),
                "overlay_review": str(dataset_dir / "overlay_review"),
            },
        }

    _write_per_image(root_dir / "per_image_metrics.csv", all_rows)

    baseline_counts = [_int(row, "baseline_proposal_count") for row in all_rows]
    candidate_counts = [_int(row, "candidate_proposal_count") for row in all_rows]
    proposal_deltas = [_int(row, "proposal_count_delta") for row in all_rows]
    bbox_ious = [_float(row, "bbox_min_iou") for row in all_rows if _int(row, "matched_count") > 0]
    center_distances = [_float(row, "bbox_max_center_distance_px") for row in all_rows]
    area_ratios = [_float(row, "bbox_mean_area_ratio") for row in all_rows if _int(row, "matched_count") > 0]
    top_score_delta = [_float(row, "top_score_relative_delta") for row in all_rows]
    background_rates = [_float(row, "classifier_background_match_rate") for row in all_rows if _int(row, "matched_count") > 0]
    top1_rates = [_float(row, "classifier_top1_match_rate") for row in all_rows if _int(row, "matched_count") > 0]
    top3_rates = [_float(row, "classifier_top3_exact_match_rate") for row in all_rows if _int(row, "matched_count") > 0]

    proposal_diff = {
        "baseline_count": int(sum(baseline_counts)),
        "candidate_count": int(sum(candidate_counts)),
        "delta": int(sum(proposal_deltas)),
        "image_count": len(all_rows),
        "proposal_count_delta": _stats([float(value) for value in proposal_deltas]),
        "datasets": {key: value.get("summary", {}) for key, value in dataset_reports.items()},
    }
    bbox_diff = {
        "matched_image_count": len(bbox_ious),
        "min_iou": min(bbox_ious) if bbox_ious else 0.0,
        "mean_iou": float(np.mean(bbox_ious)) if bbox_ious else 0.0,
        "center_distance_px": _stats(center_distances),
        "area_ratio": _stats(area_ratios),
        "main_candidate": {
            "min_iou": min(
                (
                    float(value.get("summary", {}).get("main_candidate_bbox", {}).get("min_iou") or 0.0)
                    for value in dataset_reports.values()
                    if value.get("available")
                ),
                default=0.0,
            ),
            "max_center_distance_px": max(
                (
                    float(
                        value.get("summary", {})
                        .get("main_candidate_bbox", {})
                        .get("max_center_distance_px")
                        or 0.0
                    )
                    for value in dataset_reports.values()
                    if value.get("available")
                ),
                default=0.0,
            ),
        },
        "datasets": {
            key: {
                "bbox_min_iou": value.get("summary", {}).get("bbox_min_iou"),
                "bbox_max_center_distance_px": value.get("summary", {}).get("bbox_max_center_distance_px"),
                "main_candidate_bbox": value.get("summary", {}).get("main_candidate_bbox"),
            }
            for key, value in dataset_reports.items()
        },
    }
    score_diff = {
        "top_score_relative_delta": _stats(top_score_delta),
        "baseline_score_mean": _stats([_float(row, "baseline_score_mean") for row in all_rows]),
        "candidate_score_mean": _stats([_float(row, "candidate_score_mean") for row in all_rows]),
        "baseline_score_max": _stats([_float(row, "baseline_score_max") for row in all_rows]),
        "candidate_score_max": _stats([_float(row, "candidate_score_max") for row in all_rows]),
        "datasets": {
            key: {
                "proposal_count_delta": value.get("summary", {}).get("proposal_count_delta"),
                "non_background_missed_count": value.get("summary", {}).get("non_background_missed_count"),
            }
            for key, value in dataset_reports.items()
        },
    }
    classifier_diff = {
        "background_match_rate_mean_per_image": float(np.mean(background_rates)) if background_rates else 0.0,
        "top1_match_rate_mean_per_image": float(np.mean(top1_rates)) if top1_rates else 0.0,
        "top3_exact_match_rate_mean_per_image": float(np.mean(top3_rates)) if top3_rates else 0.0,
        "background_mismatch_count": int(sum(_int(row, "classifier_background_mismatch_count") for row in all_rows)),
        "top1_mismatch_count": int(sum(_int(row, "classifier_top1_mismatch_count") for row in all_rows)),
        "top3_mismatch_count": int(sum(_int(row, "classifier_top3_mismatch_count") for row in all_rows)),
        "non_background_missed_count": int(sum(_int(row, "non_background_missed_count") for row in all_rows)),
        "extra_non_background_count": int(sum(_int(row, "extra_non_background_count") for row in all_rows)),
        "missed_count": missed_total,
        "extra_count": extra_total,
        "datasets": {
            key: {
                "classifier_background_match_rate": value.get("summary", {}).get("classifier_background_match_rate"),
                "classifier_top1_match_rate": value.get("summary", {}).get("classifier_top1_match_rate"),
                "classifier_top3_exact_match_rate": value.get("summary", {}).get("classifier_top3_exact_match_rate"),
                "non_background_missed_count": value.get("summary", {}).get("non_background_missed_count"),
                "extra_non_background_count": value.get("summary", {}).get("extra_non_background_count"),
            }
            for key, value in dataset_reports.items()
        },
    }

    _write_json(root_dir / "proposal_diff_vs_baseline.json", proposal_diff)
    _write_json(root_dir / "bbox_diff_vs_baseline.json", bbox_diff)
    _write_json(root_dir / "score_diff_vs_baseline.json", score_diff)
    _write_json(root_dir / "classifier_diff_vs_baseline.json", classifier_diff)
    _write_json(overlay_root / "selection.json", {"datasets": overlay_reports})

    candidate_fallback_count = sum(
        int(value.get("summary", {}).get("candidate", {}).get("fallback_count") or 0)
        for value in dataset_reports.values()
        if value.get("available")
    )
    validation_summary = {
        "stage": args.stage,
        "root_dir": str(root_dir),
        "baseline_profile": args.baseline_profile,
        "candidate_profile": args.candidate_profile,
        "datasets": dataset_reports,
        "overall": {
            "image_count": len(all_rows),
            "baseline_proposal_count": proposal_diff["baseline_count"],
            "candidate_proposal_count": proposal_diff["candidate_count"],
            "proposal_count_delta": proposal_diff["delta"],
            "bbox_min_iou": bbox_diff["min_iou"],
            "bbox_center_distance_max_px": max(center_distances) if center_distances else 0.0,
            "main_candidate_bbox_min_iou": bbox_diff["main_candidate"]["min_iou"],
            "main_candidate_bbox_center_distance_max_px": bbox_diff["main_candidate"]["max_center_distance_px"],
            "classifier_background_match_rate_mean_per_image": classifier_diff["background_match_rate_mean_per_image"],
            "classifier_top1_match_rate_mean_per_image": classifier_diff["top1_match_rate_mean_per_image"],
            "classifier_top3_exact_match_rate_mean_per_image": classifier_diff["top3_exact_match_rate_mean_per_image"],
            "non_background_missed_count": classifier_diff["non_background_missed_count"],
            "extra_non_background_count": classifier_diff["extra_non_background_count"],
            "candidate_fallback_count": candidate_fallback_count,
        },
        "acceptance_status": {
            "fixed_key_non_background_missed_zero": dataset_reports.get("key_set", {}).get("summary", {}).get("non_background_missed_count") == 0,
            "raw_300_non_background_missed_zero": dataset_reports.get("raw_300", {}).get("summary", {}).get("non_background_missed_count") == 0,
            "raw_500_non_background_missed_zero": dataset_reports.get("raw_500", {}).get("summary", {}).get("non_background_missed_count") == 0,
            "main_candidate_bbox_min_iou_ge_0_95": bbox_diff["main_candidate"]["min_iou"] >= 0.95,
            "main_candidate_bbox_center_distance_le_2_px": bbox_diff["main_candidate"]["max_center_distance_px"] <= 2.0,
            "classifier_background_match_rate_ge_0_995": classifier_diff["background_match_rate_mean_per_image"] >= 0.995,
            "normal_clean_no_systemic_proposal_increase": (
                dataset_reports.get("normal_val", {}).get("summary", {}).get("proposal_count_delta", 0) <= 0
                and dataset_reports.get("normal_val", {}).get("summary", {}).get("proposal_count_delta_max", 0) <= 0
            ),
            "synthetic_hit_trend_not_declined": (
                dataset_reports.get("synthetic_val", {}).get("summary", {}).get("proposal_count_delta", 0) >= 0
                and dataset_reports.get("synthetic_val", {})
                .get("summary", {})
                .get("main_candidate_bbox", {})
                .get("min_iou", 0.0)
                >= 0.95
            ),
            "synthetic_non_background_missed_count": dataset_reports.get("synthetic_val", {})
            .get("summary", {})
            .get("non_background_missed_count"),
            "candidate_fallback_count_zero": candidate_fallback_count == 0,
        },
        "outputs": {
            "validation_summary": str(root_dir / "validation_summary.json"),
            "per_image_metrics": str(root_dir / "per_image_metrics.csv"),
            "proposal_diff": str(root_dir / "proposal_diff_vs_baseline.json"),
            "bbox_diff": str(root_dir / "bbox_diff_vs_baseline.json"),
            "score_diff": str(root_dir / "score_diff_vs_baseline.json"),
            "classifier_diff": str(root_dir / "classifier_diff_vs_baseline.json"),
            "missed_report": str(root_dir / "missed_candidate_report.jsonl"),
            "extra_report": str(root_dir / "extra_candidate_report.jsonl"),
            "overlay_review": str(root_dir / "overlay_review"),
        },
    }
    _write_json(root_dir / "validation_summary.json", validation_summary)
    print(json.dumps(validation_summary["overall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
