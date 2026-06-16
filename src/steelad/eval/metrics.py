from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from steelad.config import Config
from steelad.data.datasets import deterministic_train_val_split, paths_from_dir
from steelad.data.image_io import load_gray
from steelad.data.roi import ValidROI
from steelad.infer.engine import PatchCoreInferEngine, _save_overlay
from steelad.patchcore.memory_bank import load_memory_bank
from steelad.postprocess.proposals import proposals_from_anomaly_map
from steelad.utils.metadata import file_sha256, stable_hash, utc_now_iso


def _apply_grid(postprocess: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    cfg = deepcopy(postprocess)
    cfg["threshold"]["global_quantile"] = row["global_quantile"]
    cfg["connected_components"]["min_area_px"] = row["min_area_px"]
    cfg["connected_components"]["min_peak_score"] = row["min_peak_score"]
    return cfg


def _select_best_grid(rows: list[dict[str, Any]], max_avg_normal: float) -> int | None:
    if not rows:
        return None
    eligible = [i for i, row in enumerate(rows) if row["normal_avg_proposals"] <= max_avg_normal]
    if eligible:
        return max(
            eligible,
            key=lambda i: (
                rows[i]["synthetic_avg_proposals"],
                rows[i]["synthetic_image_hit_rate"],
                -rows[i]["normal_avg_proposals"],
            ),
        )
    return min(range(len(rows)), key=lambda i: rows[i]["normal_avg_proposals"])


def _val_paths(cfg: Config) -> tuple[list[Path], list[Path]]:
    _normal_train, normal_val = deterministic_train_val_split(
        paths_from_dir(cfg.data.normal_clean_dir, cfg.data.image_glob),
        cfg.data.split.get("normal_train_ratio", 0.8),
        cfg.project.seed,
    )
    _synthetic_train, synthetic_val = deterministic_train_val_split(
        paths_from_dir(cfg.data.pasted_defects_dir, cfg.data.image_glob),
        cfg.data.split.get("synthetic_train_ratio", 0.8),
        cfg.project.seed + 17,
    )
    max_normal = cfg.calibration.get("max_normal_images")
    max_synthetic = cfg.calibration.get("max_synthetic_images")
    if max_normal:
        normal_val = normal_val[: int(max_normal)]
    if max_synthetic:
        synthetic_val = synthetic_val[: int(max_synthetic)]
    return normal_val, synthetic_val


def _grid_rows(cfg: Config) -> list[dict[str, Any]]:
    sweep = cfg.calibration.get("sweep", {})
    rows = []
    for global_quantile in sweep.get("global_quantile", [cfg.postprocess["threshold"]["global_quantile"]]):
        for min_area_px in sweep.get("min_area_px", [cfg.postprocess["connected_components"]["min_area_px"]]):
            for min_peak_score in sweep.get("min_peak_score", [cfg.postprocess["connected_components"]["min_peak_score"]]):
                rows.append(
                    {
                        "global_quantile": float(global_quantile),
                        "min_area_px": int(min_area_px),
                        "min_peak_score": float(min_peak_score),
                    }
                )
    return rows


def calibrate_thresholds(
    cfg: Config,
    checkpoint: str | Path | None = None,
    memory_bank: str | Path | None = None,
) -> Path:
    """Run weak threshold calibration over cached anomaly maps."""
    out_dir = Path("artifacts/calibration")
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / "postprocess_calibration.json"
    run_dir = Path(cfg.project.run_root) / "calibration"
    run_dir.mkdir(parents=True, exist_ok=True)
    grid_csv = run_dir / "grid_results.csv"

    base_payload = {
        "created_at": utc_now_iso(),
        "config_hash": stable_hash(cfg.model_dump()),
        "checkpoint_hash": file_sha256(checkpoint) if checkpoint else None,
        "memory_bank_hash": file_sha256(memory_bank) if memory_bank else None,
        "sweep": cfg.calibration.get("sweep", {}),
    }

    if checkpoint is None or memory_bank is None or not Path(memory_bank).exists():
        payload = {
            **base_payload,
            "selected_postprocess": cfg.postprocess,
            "note": "Calibration skipped because checkpoint or memory bank was not provided.",
        }
        output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return output

    memory, _meta = load_memory_bank(memory_bank)
    engine = PatchCoreInferEngine(cfg, checkpoint=checkpoint, memory=memory)
    normal_paths, synthetic_paths = _val_paths(cfg)

    image_maps: list[dict[str, Any]] = []
    for label, paths in (("normal", normal_paths), ("synthetic", synthetic_paths)):
        for path in paths:
            amap, roi_xyxy = engine.infer_image_map(path)
            image_maps.append({"label": label, "path": path, "amap": amap, "roi": ValidROI(*roi_xyxy)})

    rows: list[dict[str, Any]] = []
    for grid in _grid_rows(cfg):
        pp_cfg = _apply_grid(cfg.postprocess, grid)
        normal_counts: list[int] = []
        synthetic_counts: list[int] = []
        for item in image_maps:
            proposals = proposals_from_anomaly_map(item["amap"], item["roi"], pp_cfg)
            if item["label"] == "normal":
                normal_counts.append(len(proposals))
            else:
                synthetic_counts.append(len(proposals))
        normal_avg = sum(normal_counts) / max(len(normal_counts), 1)
        synthetic_avg = sum(synthetic_counts) / max(len(synthetic_counts), 1)
        synthetic_hit = sum(1 for count in synthetic_counts if count > 0) / max(len(synthetic_counts), 1)
        rows.append(
            {
                **grid,
                "normal_images": len(normal_counts),
                "synthetic_images": len(synthetic_counts),
                "normal_avg_proposals": normal_avg,
                "synthetic_avg_proposals": synthetic_avg,
                "synthetic_image_hit_rate": synthetic_hit,
                "selected": False,
            }
        )

    selected_index = _select_best_grid(rows, cfg.calibration.get("max_avg_proposals_per_normal_image", 1.0))
    selected_postprocess = cfg.postprocess
    if selected_index is not None:
        rows[selected_index]["selected"] = True
        selected_postprocess = _apply_grid(cfg.postprocess, rows[selected_index])

    fieldnames = [
        "global_quantile",
        "min_area_px",
        "min_peak_score",
        "normal_images",
        "synthetic_images",
        "normal_avg_proposals",
        "synthetic_avg_proposals",
        "synthetic_image_hit_rate",
        "selected",
    ]
    with grid_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    overlay_dir = run_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for item in image_maps[: int(cfg.calibration.get("save_overlay_examples", 20))]:
        proposals = proposals_from_anomaly_map(item["amap"], item["roi"], selected_postprocess)
        gray = load_gray(item["path"])
        out_name = f"{item['label']}_{Path(item['path']).stem}.png"
        _save_overlay(overlay_dir / out_name, gray, item["amap"], proposals)

    payload = {
        **base_payload,
        "selected_postprocess": selected_postprocess,
        "selected_grid": rows[selected_index] if selected_index is not None else None,
        "grid_results_csv": str(grid_csv),
        "overlay_dir": str(overlay_dir),
        "note": "Weak calibration uses proposal counts and synthetic image hit rate because no paste masks/bboxes are available.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return output
