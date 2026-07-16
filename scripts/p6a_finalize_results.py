from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

EXPECTED_COUNTS = {"key_set": 446, "raw300": 18405, "raw500": 30879}


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize P6-A acceptance from timing and validation outputs.")
    parser.add_argument("--root", default="runs/p6a_unified_candidate_profile")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    proposal_diff = _read(root / "proposal_diff_vs_p4d.json")
    fallback = _read(root / "fallback_summary.json")
    gap = _read(root / "timing_gap_decomposition.json")
    validation: dict[str, Any] = {}
    validation_fallback_count = 0

    for set_name in EXPECTED_COUNTS:
        summary = _read(root / "validation" / set_name / "validation_summary.json")
        candidate_backend = summary["candidate"]["backend_observability"]
        validation_fallback_count += int(candidate_backend["fallback_count"])
        validation[set_name] = {
            "image_count": int(summary["image_count"]),
            "baseline_proposals": int(summary["proposal"]["baseline_count"]),
            "candidate_proposals": int(summary["proposal"]["candidate_count"]),
            "proposal_delta": int(summary["proposal"]["delta"]),
            "bbox_min_iou_vs_formal": float(summary["bbox"]["min_iou"]),
            "background_match_rate": float(summary["classifier"]["background_match_rate"]),
            "top1_match_rate": float(summary["classifier"]["top1_match_rate"]),
            "top3_exact_match_rate": float(summary["classifier"]["top3_exact_match_rate"]),
            "non_background_missed_count": int(
                summary["classifier"]["non_background_missed_count"]
            ),
            "fallback_count": int(candidate_backend["fallback_count"]),
            "degraded_fast_path": bool(candidate_backend["degraded_fast_path"]),
            "profile_invalid_for_speed": bool(candidate_backend["profile_invalid_for_speed"]),
        }

    proposal_diff["classification_regression"] = validation
    proposal_diff["non_background_missed_count"] = sum(
        item["non_background_missed_count"] for item in validation.values()
    )
    _write(root / "proposal_diff_vs_p4d.json", proposal_diff)

    fallback["validation_fallback_count"] = validation_fallback_count
    fallback["validation"] = {
        key: {
            "fallback_count": value["fallback_count"],
            "degraded_fast_path": value["degraded_fast_path"],
            "profile_invalid_for_speed": value["profile_invalid_for_speed"],
        }
        for key, value in validation.items()
    }
    fallback["fallback_count"] = max(int(fallback["fallback_count"]), validation_fallback_count)
    _write(root / "fallback_summary.json", fallback)

    checks = {
        "proposal_counts_exact": all(
            validation[key]["candidate_proposals"] == expected
            for key, expected in EXPECTED_COUNTS.items()
        ),
        "proposal_bbox_score_exact_vs_p4d": bool(proposal_diff["all_exact"]),
        "main_bbox_min_iou_is_1": all(
            proposal_diff["sets"][key]["bbox_min_iou"] == 1.0 for key in EXPECTED_COUNTS
        ),
        "non_background_missed_zero": proposal_diff["non_background_missed_count"] == 0,
        "fallback_zero": fallback["fallback_count"] == 0,
        "degraded_fast_path_false": not bool(fallback["degraded_fast_path"]),
        "profile_invalid_for_speed_false": not bool(fallback["profile_invalid_for_speed"]),
        "gap_explanation_at_least_90pct": float(gap["explanation_rate"]) >= 0.90,
        "unexplained_ms_present": "unexplained_ms" in gap,
        "profiling_false_regression_at_most_3pct": float(
            proposal_diff["profiling_false_max_regression_fraction"]
        )
        <= 0.03,
    }
    acceptance = {
        "stage": "p6a_unified_candidate_profile",
        "checks": checks,
        "passed": all(checks.values()),
        "decision": "pass" if all(checks.values()) else "rejected",
        "validation": validation,
        "gap": {
            "explanation_rate": gap["explanation_rate"],
            "unexplained_ms": gap["unexplained_ms"],
        },
        "profiling_false_max_regression_fraction": proposal_diff[
            "profiling_false_max_regression_fraction"
        ],
    }
    _write(root / "acceptance_summary.json", acceptance)
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
