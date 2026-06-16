from __future__ import annotations

import random
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from steelad.config import Config
from steelad.data.image_io import gray_to_rgb, load_gray
from steelad.data.roi import detect_valid_roi
from steelad.utils.jsonl import write_jsonl
from steelad.utils.metadata import write_run_metadata


def _scan_images(directory: Path, glob: str) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.glob(glob) if p.is_file())


def _split(paths: list[Path], ratio: float, seed: int) -> tuple[list[Path], list[Path]]:
    paths = list(paths)
    rng = random.Random(seed)
    rng.shuffle(paths)
    n_train = int(round(len(paths) * ratio))
    return sorted(paths[:n_train]), sorted(paths[n_train:])


def _mask_for_image(mask_dir: Path | None, image_path: Path) -> str | None:
    if mask_dir is None:
        return None
    for suffix in (".png", ".jpg", ".jpeg", ".bmp"):
        candidate = mask_dir / f"{image_path.stem}{suffix}"
        if candidate.exists():
            return str(candidate.resolve())
    return None


def _record_for_image(
    path: Path,
    split: str,
    label: int | None,
    cfg: Config,
    mask_path: str | None = None,
) -> tuple[dict | None, dict | None, np.ndarray | None]:
    try:
        gray = load_gray(path)
        h, w = gray.shape
        expected_w, expected_h = cfg.data.image_size_wh
        if (w, h) != (expected_w, expected_h):
            return None, {
                "image_path": str(path),
                "error": f"unexpected_size:{w}x{h}",
                "width": w,
                "height": h,
            }, gray
        roi = detect_valid_roi(gray, **cfg.roi)
        return {
            "image_path": str(path.resolve()),
            "image_id": path.stem,
            "split": split,
            "label": label,
            "mask_path": mask_path,
            "width": w,
            "height": h,
            "valid_roi_xyxy": roi.as_xyxy(),
        }, None, gray
    except Exception as exc:
        return None, {"image_path": str(path), "error": repr(exc)}, None


def _save_roi_preview(gray: np.ndarray, roi_xyxy: list[int], out_path: Path) -> None:
    rgb = gray_to_rgb(gray)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = roi_xyxy
    draw.rectangle([x1, y1, x2 - 1, y2 - 1], outline=(255, 0, 0), width=3)
    draw.line([(x1, 0), (x1, img.height)], fill=(255, 255, 0), width=2)
    draw.line([(x2 - 1, 0), (x2 - 1, img.height)], fill=(255, 255, 0), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, quality=90)


def _write_records(
    cfg: Config,
    paths: Iterable[Path],
    split: str,
    label: int | None,
    out_path: Path,
    bad_rows: list[dict],
    preview_dir: Path,
    preview_budget: int,
) -> int:
    rows: list[dict] = []
    for path in paths:
        mask_path = _mask_for_image(cfg.data.synthetic_mask_dir, path) if label == 1 else None
        row, bad, gray = _record_for_image(path, split, label, cfg, mask_path)
        if bad:
            bad_rows.append(bad)
            continue
        assert row is not None
        rows.append(row)
        if gray is not None and preview_budget > 0 and len(list(preview_dir.glob("*.jpg"))) < preview_budget:
            safe_name = f"{split}_{path.stem}.jpg"
            _save_roi_preview(gray, row["valid_roi_xyxy"], preview_dir / safe_name)
    write_jsonl(out_path, rows)
    return len(rows)


def build_data_index(cfg: Config, out_dir: str | Path | None = None) -> Path:
    out_dir = Path(out_dir) if out_dir is not None else Path(cfg.project.run_root) / "000_data_index"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "roi_preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    normal_paths = _scan_images(cfg.data.normal_clean_dir, cfg.data.image_glob)
    raw_paths = _scan_images(cfg.data.raw_unlabeled_dir, cfg.data.image_glob)
    synthetic_paths = _scan_images(cfg.data.pasted_defects_dir, cfg.data.image_glob)

    normal_train, normal_val = _split(
        normal_paths,
        cfg.data.split.get("normal_train_ratio", 0.8),
        cfg.project.seed,
    )
    synthetic_train, synthetic_val = _split(
        synthetic_paths,
        cfg.data.split.get("synthetic_train_ratio", 0.8),
        cfg.project.seed + 17,
    )

    bad_rows: list[dict] = []
    counts = {
        "normal_train": _write_records(
            cfg, normal_train, "normal_train", 0, out_dir / "normal_train.jsonl", bad_rows, preview_dir, 100
        ),
        "normal_val": _write_records(
            cfg, normal_val, "normal_val", 0, out_dir / "normal_val.jsonl", bad_rows, preview_dir, 100
        ),
        "raw_unlabeled": _write_records(
            cfg, raw_paths, "raw_unlabeled", None, out_dir / "raw_unlabeled.jsonl", bad_rows, preview_dir, 100
        ),
        "synthetic_train": _write_records(
            cfg, synthetic_train, "synthetic_train", 1, out_dir / "synthetic_train.jsonl", bad_rows, preview_dir, 100
        ),
        "synthetic_val": _write_records(
            cfg, synthetic_val, "synthetic_val", 1, out_dir / "synthetic_val.jsonl", bad_rows, preview_dir, 100
        ),
    }
    write_jsonl(out_dir / "bad_images.jsonl", bad_rows)
    write_jsonl(out_dir / "summary.jsonl", [{"counts": counts, "bad_images": len(bad_rows)}])
    write_run_metadata(
        out_dir / "run_metadata.json",
        cfg,
        extra={
            "stage": "data_index",
            "counts": counts,
            "bad_images": len(bad_rows),
            "out_dir": str(out_dir.resolve()),
        },
    )
    return out_dir
