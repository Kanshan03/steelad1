from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _stats_ms(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    values = [1000.0 * float(row[field]) for row in rows]
    return {
        "p50_ms": _percentile(values, 0.50),
        "p90_ms": _percentile(values, 0.90),
        "p99_ms": _percentile(values, 0.99),
    }


def _timing_stats(run: dict[str, Any]) -> dict[str, dict[str, float]]:
    rows = list(run["per_image"])
    return {
        "candidate_kernel": _stats_ms(rows, "candidate_kernel_seconds"),
        "candidate_online": _stats_ms(rows, "candidate_online_seconds"),
        "candidate_commit": _stats_ms(rows, "candidate_online_seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize P6-B artifacts and acceptance decision.")
    parser.add_argument("--root", default="runs/p6b_trt_buffer_sync")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    set_names = ("key_set", "raw300", "raw500")
    summaries = {
        set_name: _read_json(root / "validation" / set_name / "validation_summary.json")
        for set_name in set_names
    }

    proposal_sets: dict[str, Any] = {}
    bbox_sets: dict[str, Any] = {}
    score_sets: dict[str, Any] = {}
    fallback_sets: dict[str, Any] = {}
    validation_timing: dict[str, Any] = {}
    for set_name, summary in summaries.items():
        proposal = summary["proposal"]
        bbox = summary["bbox"]
        score = summary["score"]
        classifier = summary["classifier"]
        observability = summary["candidate"]["backend_observability"]
        proposal_sets[set_name] = {
            "p6a_count": int(proposal["baseline_count"]),
            "p6b_count": int(proposal["candidate_count"]),
            "delta": int(proposal["delta"]),
            "non_background_missed_count": int(classifier["non_background_missed_count"]),
            "background_match_rate": float(classifier["background_match_rate"]),
            "top1_match_rate": float(classifier["top1_match_rate"]),
            "top3_exact_match_rate": float(classifier["top3_exact_match_rate"]),
        }
        bbox_sets[set_name] = {
            "matched_count": int(bbox["matched_count"]),
            "min_iou": float(bbox["min_iou"]),
            "mean_iou": float(bbox["mean_iou"]),
            "max_center_distance_px": float(bbox["max_center_distance_px"]),
        }
        score_sets[set_name] = {
            "matched_count": int(bbox["matched_count"]),
            "max_abs_delta": float(score["matched_score_abs_delta"]["max"]),
            "p99_abs_delta": float(score["matched_score_abs_delta"]["p99"]),
            "max_relative_error": float(score["matched_score_relative_error"]["max"]),
        }
        fallback_sets[set_name] = {
            "fallback_count": int(observability["fallback_count"]),
            "fallback_reasons": list(observability["fallback_reasons"]),
            "degraded_fast_path": bool(observability["degraded_fast_path"]),
            "profile_invalid_for_speed": bool(observability["profile_invalid_for_speed"]),
            "feature_backend_runtime": observability.get("feature_backend_runtime", {}),
        }
        validation_timing[set_name] = {
            "p6a": _timing_stats(summary["baseline"]),
            "p6b": _timing_stats(summary["candidate"]),
            "classification_in_timing": False,
        }

    proposal_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6b_trt_buffer_sync",
        "sets": proposal_sets,
        "all_counts_exact": all(item["delta"] == 0 for item in proposal_sets.values()),
        "non_background_missed_count": sum(
            item["non_background_missed_count"] for item in proposal_sets.values()
        ),
    }
    bbox_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6b_trt_buffer_sync",
        "sets": bbox_sets,
        "min_iou": min(item["min_iou"] for item in bbox_sets.values()),
        "all_exact": all(item["min_iou"] == 1.0 for item in bbox_sets.values()),
    }
    score_diff = {
        "baseline": "p6a-candidate-plan-ready",
        "candidate": "p6b_trt_buffer_sync",
        "sets": score_sets,
        "max_abs_delta": max(item["max_abs_delta"] for item in score_sets.values()),
        "all_exact": all(item["max_abs_delta"] == 0.0 for item in score_sets.values()),
    }
    fallback_summary = {
        "sets": fallback_sets,
        "fallback_count": sum(item["fallback_count"] for item in fallback_sets.values()),
        "degraded_fast_path": any(item["degraded_fast_path"] for item in fallback_sets.values()),
        "profile_invalid_for_speed": any(
            item["profile_invalid_for_speed"] for item in fallback_sets.values()
        ),
    }
    _write_json(root / "proposal_diff_vs_p6a.json", proposal_diff)
    _write_json(root / "bbox_diff_vs_p6a.json", bbox_diff)
    _write_json(root / "score_diff_vs_p6a.json", score_diff)
    _write_json(root / "fallback_summary.json", fallback_summary)

    with (root / "ablation_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        ablations = list(csv.DictReader(handle))
    combined = next(row for row in ablations if row["experiment"] == "combined_candidate")
    combined_gain_ms = float(combined["candidate_online_improvement_ms_vs_reference"])
    combined_gain_fraction = float(combined["candidate_online_improvement_fraction_vs_reference"])
    peak_vram_growth = float(combined["peak_vram_growth_fraction_vs_p6a"])
    p6b_benchmark = _read_json(root / "benchmark_fps.json")
    p6a_benchmark = _read_json(root / "benchmark_fps_p6a_fresh.json")
    p6b_hot_ms = float(p6b_benchmark["candidate_no_save_estimate"]["mean_ms"])
    p6a_hot_ms = float(p6a_benchmark["candidate_no_save_estimate"]["mean_ms"])
    hot_gain_ms = p6a_hot_ms - p6b_hot_ms
    hot_gain_fraction = hot_gain_ms / p6a_hot_ms

    timing_summary = _read_json(root / "timing_summary.json")
    timing_summary.update(
        {
            "validation_sets": validation_timing,
            "fast_candidate_benchmark": {
                "p6a_mean_ms": p6a_hot_ms,
                "p6b_mean_ms": p6b_hot_ms,
                "improvement_ms": hot_gain_ms,
                "improvement_fraction": hot_gain_fraction,
                "classification_in_timing": False,
            },
            "formal_combined_ablation": {
                "candidate_online_improvement_ms": combined_gain_ms,
                "candidate_online_improvement_fraction": combined_gain_fraction,
                "peak_vram_growth_fraction": peak_vram_growth,
            },
        }
    )
    _write_json(root / "timing_summary.json", timing_summary)

    expected_counts = {"key_set": 446, "raw300": 18405, "raw500": 30879}
    p90_worse_sets = sum(
        validation_timing[name]["p6b"]["candidate_online"]["p90_ms"]
        > validation_timing[name]["p6a"]["candidate_online"]["p90_ms"]
        for name in set_names
    )
    p99_worse_sets = sum(
        validation_timing[name]["p6b"]["candidate_online"]["p99_ms"]
        > validation_timing[name]["p6a"]["candidate_online"]["p99_ms"]
        for name in set_names
    )
    checks = {
        "expected_proposal_counts": all(
            proposal_sets[name]["p6b_count"] == expected_counts[name] for name in set_names
        ),
        "proposal_counts_exact": proposal_diff["all_counts_exact"],
        "bbox_min_iou_is_1": bbox_diff["min_iou"] == 1.0,
        "scores_exact": score_diff["all_exact"],
        "non_background_missed_zero": proposal_diff["non_background_missed_count"] == 0,
        "fallback_count_zero": fallback_summary["fallback_count"] == 0,
        "degraded_fast_path_false": not fallback_summary["degraded_fast_path"],
        "profile_invalid_for_speed_false": not fallback_summary["profile_invalid_for_speed"],
        "candidate_online_gain_at_least_5ms_or_5pct": (
            combined_gain_ms >= 5.0 or combined_gain_fraction >= 0.05
        ),
        "p90_p99_not_systematically_worse": p90_worse_sets < 2 and p99_worse_sets < 2,
        "peak_vram_growth_at_most_10pct": peak_vram_growth <= 0.10,
    }
    decision = "pass" if all(checks.values()) else "rejected"
    acceptance = {
        "stage": "p6b_trt_buffer_sync",
        "checks": checks,
        "p90_worse_set_count": p90_worse_sets,
        "p99_worse_set_count": p99_worse_sets,
        "decision": decision,
        "rejected_reasons": (
            [
                "40-image combined candidate_online p50 gain stayed below 3% across repeated ablation rounds.",
                "Fresh same-image fast benchmark did not reproduce a speed gain.",
                "Copy-stream and redundant-input-op gains changed sign across rounds and were excluded from the profile.",
            ]
            if decision == "rejected"
            else []
        ),
    }
    _write_json(root / "acceptance_summary.json", acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
