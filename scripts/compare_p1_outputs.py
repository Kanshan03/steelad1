from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean
from typing import Any

from steelad.utils.jsonl import read_jsonl


def _non_empty(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not row.get("empty")]


def _counts_by_image(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("image_id")) for row in _non_empty(rows)))


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _score_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = [float(row.get("score") or 0.0) for row in _non_empty(rows)]
    return {
        "min": min(scores) if scores else 0.0,
        "p50": _quantile(scores, 0.50),
        "p90": _quantile(scores, 0.90),
        "p99": _quantile(scores, 0.99),
        "max": max(scores) if scores else 0.0,
    }


def _row_key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row.get("image_id")), str(row.get("proposal_id"))


def _bbox_delta(a: list[int] | None, b: list[int] | None) -> int | None:
    if not a or not b or len(a) != len(b):
        return None
    return max(abs(int(x) - int(y)) for x, y in zip(a, b, strict=True))


def _topk_ids(row: dict[str, Any], k: int) -> tuple[int, ...]:
    values = row.get("classifier_top_k") or []
    return tuple(int(item.get("class_id")) for item in values[:k] if item.get("class_id") is not None)


def _is_background(row: dict[str, Any]) -> bool | None:
    class_id = row.get("classifier_class_id")
    class_name = row.get("classifier_class_name")
    if class_id is None and class_name is None:
        return None
    name = str(class_name or "").lower()
    return "background" in name or "背景" in name


def compare_manifests(baseline_path: Path, current_path: Path) -> dict[str, Any]:
    baseline = list(read_jsonl(baseline_path))
    current = list(read_jsonl(current_path))
    baseline_non_empty = _non_empty(baseline)
    current_non_empty = _non_empty(current)
    current_by_key = {_row_key(row): row for row in current_non_empty}

    bbox_deltas: list[int] = []
    score_diffs: list[float] = []
    matched = 0
    for row in baseline_non_empty:
        other = current_by_key.get(_row_key(row))
        if other is None:
            continue
        matched += 1
        delta = _bbox_delta(row.get("bbox_xyxy"), other.get("bbox_xyxy"))
        if delta is not None:
            bbox_deltas.append(delta)
        score_diffs.append(abs(float(row.get("score") or 0.0) - float(other.get("score") or 0.0)))

    top1_total = 0
    top1_match = 0
    top3_match = 0
    bg_total = 0
    bg_match = 0
    for row in baseline_non_empty:
        other = current_by_key.get(_row_key(row))
        if other is None:
            continue
        if row.get("classifier_class_id") is not None and other.get("classifier_class_id") is not None:
            top1_total += 1
            if int(row["classifier_class_id"]) == int(other["classifier_class_id"]):
                top1_match += 1
            if _topk_ids(row, 3) == _topk_ids(other, 3):
                top3_match += 1
        bg_a = _is_background(row)
        bg_b = _is_background(other)
        if bg_a is not None and bg_b is not None:
            bg_total += 1
            if bg_a == bg_b:
                bg_match += 1

    return {
        "baseline": str(baseline_path.resolve()),
        "current": str(current_path.resolve()),
        "baseline_proposal_count": len(baseline_non_empty),
        "current_proposal_count": len(current_non_empty),
        "proposal_count_delta": len(current_non_empty) - len(baseline_non_empty),
        "baseline_counts_by_image": _counts_by_image(baseline),
        "current_counts_by_image": _counts_by_image(current),
        "baseline_score_summary": _score_summary(baseline),
        "current_score_summary": _score_summary(current),
        "matched_by_image_and_proposal_id": matched,
        "bbox_max_abs_delta_px": max(bbox_deltas) if bbox_deltas else None,
        "bbox_mean_abs_delta_px": fmean(bbox_deltas) if bbox_deltas else None,
        "score_max_abs_diff": max(score_diffs) if score_diffs else None,
        "score_mean_abs_diff": fmean(score_diffs) if score_diffs else None,
        "classifier_top1_total": top1_total,
        "classifier_top1_matches": top1_match,
        "classifier_top1_match_rate": top1_match / top1_total if top1_total else None,
        "classifier_top3_exact_matches": top3_match,
        "classifier_top3_exact_match_rate": top3_match / top1_total if top1_total else None,
        "classifier_background_total": bg_total,
        "classifier_background_matches": bg_match,
        "classifier_background_match_rate": bg_match / bg_total if bg_total else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare P1 candidate/classification manifests.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--current", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fail-on-proposal-count-delta", action="store_true")
    parser.add_argument("--fail-on-classifier-top1-delta", action="store_true")
    args = parser.parse_args()

    result = compare_manifests(Path(args.baseline), Path(args.current))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if args.fail_on_proposal_count_delta and result["proposal_count_delta"] != 0:
        raise SystemExit(2)
    if args.fail_on_classifier_top1_delta and result["classifier_top1_match_rate"] not in {None, 1.0}:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
