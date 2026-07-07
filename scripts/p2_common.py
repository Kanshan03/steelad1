from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def quantile(values: list[float], q: float) -> float:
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


def non_empty_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if not row.get("empty")]


def score_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    scores = [float(row.get("score") or 0.0) for row in non_empty_rows(rows)]
    return {
        "count": len(scores),
        "min": min(scores) if scores else 0.0,
        "p50": quantile(scores, 0.50),
        "p90": quantile(scores, 0.90),
        "p99": quantile(scores, 0.99),
        "max": max(scores) if scores else 0.0,
    }


def counts_by_image(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("image_id")) for row in non_empty_rows(rows)))


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    output = Path(path).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def topk_ids_from_row(row: dict[str, Any], k: int) -> tuple[int, ...]:
    values = row.get("classifier_top_k") or []
    return tuple(int(item["class_id"]) for item in values[:k] if item.get("class_id") is not None)


def background_flag(row: dict[str, Any]) -> bool | None:
    class_id = row.get("classifier_class_id")
    class_name = row.get("classifier_class_name")
    if class_id is None and class_name is None:
        return None
    name = str(class_name or "").lower()
    return "background" in name or "背景" in name
