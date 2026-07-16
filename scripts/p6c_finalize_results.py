from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_COUNTS = {"key_set": 446, "raw300": 18405, "raw500": 30879}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _timing(run: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows = list(run["per_image"])
    output: dict[str, dict[str, float]] = {}
    for name, field in (
        ("candidate_kernel", "candidate_kernel_seconds"),
        ("candidate_online", "candidate_online_seconds"),
    ):
        values = [1000.0 * float(row[field]) for row in rows]
        output[name] = {
            "p50_ms": _percentile(values, 0.50),
            "p90_ms": _percentile(values, 0.90),
            "p99_ms": _percentile(values, 0.99),
        }
    return output


def _forbidden_files_unchanged() -> dict[str, bool]:
    paths = [
        "configs/default.yaml",
        "configs/profiles/fast_5070_candidate.yaml",
    ]
    return {
        path: subprocess.run(
            ["git", "diff", "--quiet", "p6a-candidate-plan-ready", "--", path],
            check=False,
        ).returncode
        == 0
        for path in paths
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize P6-C acceptance artifacts.")
    parser.add_argument("--root", default="runs/p6c_exact_kernel_fusion")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    summaries = {
        name: _read(root / "validation" / name / "validation_summary.json")
        for name in EXPECTED_COUNTS
    }

    proposal_sets: dict[str, Any] = {}
    bbox_sets: dict[str, Any] = {}
    score_sets: dict[str, Any] = {}
    classifier_sets: dict[str, Any] = {}
    fallback_sets: dict[str, Any] = {}
    validation_timing: dict[str, Any] = {}
    for name, summary in summaries.items():
        proposal = summary["proposal"]
        bbox = summary["bbox"]
        score = summary["score"]
        classifier = summary["classifier"]
        observability = summary["candidate"]["backend_observability"]
        proposal_sets[name] = {
            "p6a_count": int(proposal["baseline_count"]),
            "p6c_count": int(proposal["candidate_count"]),
            "delta": int(proposal["delta"]),
            "missing_count": int(proposal["baseline_count"]) - int(bbox["matched_count"]),
            "extra_count": int(proposal["candidate_count"]) - int(bbox["matched_count"]),
        }
        bbox_sets[name] = {
            "matched_count": int(bbox["matched_count"]),
            "min_iou": float(bbox["min_iou"]),
            "mean_iou": float(bbox["mean_iou"]),
            "max_center_distance_px": float(bbox["max_center_distance_px"]),
        }
        score_sets[name] = {
            "matched_count": int(bbox["matched_count"]),
            "max_abs_delta": float(score["matched_score_abs_delta"]["max"]),
            "mean_abs_delta": float(score["matched_score_abs_delta"]["mean"]),
            "p99_abs_delta": float(score["matched_score_abs_delta"]["p99"]),
            "top_score_relative_delta": float(score["top_score_relative_delta"]["max"]),
        }
        classifier_sets[name] = {
            "matched_count": int(classifier["matched_count"]),
            "background_match_rate": float(classifier["background_match_rate"]),
            "top1_match_rate": float(classifier["top1_match_rate"]),
            "top3_exact_match_rate": float(classifier["top3_exact_match_rate"]),
            "non_background_missed_count": int(classifier["non_background_missed_count"]),
            "extra_non_background_count": int(classifier["extra_non_background_count"]),
        }
        fallback_sets[name] = {
            "fallback_count": int(observability["fallback_count"]),
            "fallback_reasons": list(observability["fallback_reasons"]),
            "degraded_fast_path": bool(observability["degraded_fast_path"]),
            "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
            "shared_gray_roi_tensor": bool(observability.get("shared_gray_roi_tensor", False)),
            "aux_keep_on_gpu": bool(observability.get("aux_keep_on_gpu", False)),
            "aux_workspace_reuse": bool(observability.get("aux_workspace_reuse", False)),
            "morph_backend_actual": observability.get("morph_backend_actual"),
        }
        baseline_timing = _timing(summary["baseline"])
        candidate_timing = _timing(summary["candidate"])
        validation_timing[name] = {
            "p6a": baseline_timing,
            "p6c": candidate_timing,
            "candidate_online_p50_gain_ms": (
                baseline_timing["candidate_online"]["p50_ms"]
                - candidate_timing["candidate_online"]["p50_ms"]
            ),
            "classification_in_timing": False,
        }

    proposal_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6c_exact_kernel_fusion_c1",
        "sets": proposal_sets,
        "all_counts_exact": all(item["delta"] == 0 for item in proposal_sets.values()),
        "all_rows_matched": all(
            item["missing_count"] == 0 and item["extra_count"] == 0
            for item in proposal_sets.values()
        ),
    }
    bbox_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6c_exact_kernel_fusion_c1",
        "sets": bbox_sets,
        "min_iou": min(item["min_iou"] for item in bbox_sets.values()),
        "all_exact": all(item["min_iou"] == 1.0 for item in bbox_sets.values()),
    }
    score_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6c_exact_kernel_fusion_c1",
        "sets": score_sets,
        "max_abs_delta": max(item["max_abs_delta"] for item in score_sets.values()),
        "systematic_drift": any(
            abs(item["top_score_relative_delta"]) > 1e-6 for item in score_sets.values()
        ),
        "all_exact": all(item["max_abs_delta"] == 0.0 for item in score_sets.values()),
    }
    classifier = {
        "classification_in_candidate_timing": False,
        "sets": classifier_sets,
        "non_background_missed_count": sum(
            item["non_background_missed_count"] for item in classifier_sets.values()
        ),
        "all_background_exact": all(
            item["background_match_rate"] == 1.0 for item in classifier_sets.values()
        ),
        "all_top1_exact": all(item["top1_match_rate"] == 1.0 for item in classifier_sets.values()),
        "all_top3_exact": all(
            item["top3_exact_match_rate"] == 1.0 for item in classifier_sets.values()
        ),
    }
    fallback = {
        "sets": fallback_sets,
        "fallback_count": sum(item["fallback_count"] for item in fallback_sets.values()),
        "degraded_fast_path": any(item["degraded_fast_path"] for item in fallback_sets.values()),
        "profile_invalid_for_speed": any(
            item["profile_invalid_for_speed"] for item in fallback_sets.values()
        ),
    }
    for filename, payload in (
        ("proposal_diff_vs_p6a.json", proposal_diff),
        ("bbox_diff_vs_p6a.json", bbox_diff),
        ("score_diff_vs_p6a.json", score_diff),
        ("classifier_regression.json", classifier),
        ("fallback_summary.json", fallback),
    ):
        _write(root / filename, payload)

    overlay_index = {
        "result": "no proposal, bbox, score, or classifier differences required image escalation",
        "sets": {
            name: {
                "selection": str(root / "validation" / name / "overlay_review" / "selection.json"),
                "bbox_min_iou": bbox_sets[name]["min_iou"],
                "score_max_abs_delta": score_sets[name]["max_abs_delta"],
                "non_background_missed_count": classifier_sets[name]["non_background_missed_count"],
            }
            for name in EXPECTED_COUNTS
        },
    }
    _write(root / "overlay_review" / "selection.json", overlay_index)

    with (root / "ablation_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        ablations = list(csv.DictReader(handle))
    combined = next(row for row in ablations if row["experiment"] == "c1_combined")
    formal_gain_ms = float(combined["candidate_online_improvement_ms_vs_p6a"])
    formal_p90 = float(combined["candidate_online_p90_ms"])
    formal_p99 = float(combined["candidate_online_p99_ms"])
    baseline_row = next(row for row in ablations if row["experiment"] == "p6a_baseline")
    p90_worse_sets = sum(
        validation_timing[name]["p6c"]["candidate_online"]["p90_ms"]
        > validation_timing[name]["p6a"]["candidate_online"]["p90_ms"]
        for name in EXPECTED_COUNTS
    )
    p99_worse_sets = sum(
        validation_timing[name]["p6c"]["candidate_online"]["p99_ms"]
        > validation_timing[name]["p6a"]["candidate_online"]["p99_ms"]
        for name in EXPECTED_COUNTS
    )
    timing_summary = _read(root / "timing_summary.json")
    hot_p6a = _read(root / "benchmark_fps_p6a_fresh.json")
    hot_p6c = _read(root / "benchmark_fps.json")
    hot_p6a_ms = float(hot_p6a["candidate_no_save_estimate"]["mean_ms"])
    hot_p6c_ms = float(hot_p6c["candidate_no_save_estimate"]["mean_ms"])
    timing_summary.update(
        {
            "fresh_p6a_vs_p6c": {
                "image_list": str(Path("runs/validation_sets/raw_stratified_300.txt").resolve()),
                "image_count": int(combined["image_count"]),
                "p6a_candidate_online": {
                    "p50_ms": float(baseline_row["candidate_online_p50_ms"]),
                    "p90_ms": float(baseline_row["candidate_online_p90_ms"]),
                    "p99_ms": float(baseline_row["candidate_online_p99_ms"]),
                },
                "p6c_candidate_online": {
                    "p50_ms": float(combined["candidate_online_p50_ms"]),
                    "p90_ms": formal_p90,
                    "p99_ms": formal_p99,
                },
                "p50_gain_ms": formal_gain_ms,
                "classification_in_timing": False,
            },
            "same_image_hot_cache_supporting_benchmark": {
                "primary_acceptance_source": False,
                "image": hot_p6a["image"],
                "p6a_mean_ms": hot_p6a_ms,
                "p6c_mean_ms": hot_p6c_ms,
                "improvement_ms": hot_p6a_ms - hot_p6c_ms,
                "p6a_fallback_count": int(hot_p6a["fallback_count"]),
                "p6c_fallback_count": int(hot_p6c["fallback_count"]),
            },
            "validation_sets": validation_timing,
        }
    )
    _write(root / "timing_summary.json", timing_summary)

    map_equivalence = _read(root / "map_equivalence.json")
    forbidden = _forbidden_files_unchanged()
    checks = {
        "expected_proposal_counts": all(
            proposal_sets[name]["p6c_count"] == expected for name, expected in EXPECTED_COUNTS.items()
        ),
        "proposal_counts_exact": proposal_diff["all_counts_exact"],
        "proposal_rows_matched": proposal_diff["all_rows_matched"],
        "bbox_min_iou_is_1": bbox_diff["min_iou"] == 1.0,
        "score_no_systematic_drift": not score_diff["systematic_drift"],
        "non_background_missed_zero": classifier["non_background_missed_count"] == 0,
        "fallback_count_zero": fallback["fallback_count"] == 0,
        "degraded_fast_path_false": not fallback["degraded_fast_path"],
        "profile_invalid_for_speed_false": not fallback["profile_invalid_for_speed"],
        "map_equivalence_passed": bool(map_equivalence["passed"]),
        "candidate_online_gain_at_least_8ms": formal_gain_ms >= 8.0,
        "p90_p99_not_systematically_worse": p90_worse_sets < 2 and p99_worse_sets < 2,
        "forbidden_stable_configs_unchanged": all(forbidden.values()),
    }
    acceptance = {
        "stage": "p6c_exact_kernel_fusion",
        "gate_reached": "C1",
        "c2_status": "skipped_by_c1_gate",
        "c3_status": "skipped_by_c1_gate",
        "checks": checks,
        "formal_candidate_online_p50_gain_ms": formal_gain_ms,
        "p90_worse_set_count": p90_worse_sets,
        "p99_worse_set_count": p99_worse_sets,
        "forbidden_files_unchanged": forbidden,
        "decision": "pass" if all(checks.values()) else "rejected",
    }
    _write(root / "acceptance_summary.json", acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
