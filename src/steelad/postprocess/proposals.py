from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np
import torch

from steelad.data.roi import ValidROI
from steelad.data.tiling import merge_x_intervals
from steelad.patchcore.anomaly_map import gaussian_blur2d_torch_reflect101
from steelad.postprocess.threshold import quantile_threshold
from steelad.utils.array_stats import linear_quantile

if TYPE_CHECKING:
    from steelad.utils.profiling import StageProfiler


@dataclass
class Proposal:
    bbox_xyxy: list[int]
    score: float
    score_peak: float
    score_mean: float
    area: int


def bbox_iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_smaller_overlap(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    smaller = min(area_a, area_b)
    return inter / smaller if smaller > 0 else 0.0


def nms(proposals: list[Proposal], iou_thr: float) -> list[Proposal]:
    if len(proposals) <= 1:
        return list(proposals)

    scores = np.asarray([proposal.score for proposal in proposals], dtype=np.float32)
    boxes = np.asarray([proposal.bbox_xyxy for proposal in proposals], dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    kept_indices: list[int] = []
    while order.size:
        current = int(order[0])
        kept_indices.append(current)
        rest = order[1:]
        if rest.size == 0:
            break

        current_box = boxes[current]
        rest_boxes = boxes[rest]
        ix1 = np.maximum(current_box[0], rest_boxes[:, 0])
        iy1 = np.maximum(current_box[1], rest_boxes[:, 1])
        ix2 = np.minimum(current_box[2], rest_boxes[:, 2])
        iy2 = np.minimum(current_box[3], rest_boxes[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        current_area = max(0.0, current_box[2] - current_box[0]) * max(0.0, current_box[3] - current_box[1])
        rest_area = np.maximum(0.0, rest_boxes[:, 2] - rest_boxes[:, 0]) * np.maximum(
            0.0,
            rest_boxes[:, 3] - rest_boxes[:, 1],
        )
        union = current_area + rest_area - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0.0)
        order = rest[iou < iou_thr]
    return [proposals[index] for index in kept_indices]


def _measure(profiler: StageProfiler | None, stage: str):
    if profiler is None:
        return nullcontext()
    return profiler.measure(stage)


def select_top_proposals(
    proposals: list[Proposal],
    cfg: dict,
    profiler: StageProfiler | None = None,
) -> list[Proposal]:
    with _measure(profiler, "nms"):
        proposals = nms(proposals, cfg["proposal"]["nms_iou"])
    return proposals[: cfg["proposal"]["max_proposals_per_image"]]


def combine_with_supplement_proposals(
    base: list[Proposal],
    supplements: list[Proposal],
    cfg: dict,
    profiler: StageProfiler | None = None,
) -> list[Proposal]:
    if not supplements:
        return select_top_proposals(base, cfg, profiler=profiler)

    dcfg = cfg.get("dark_blob", {})
    overlap_min = float(dcfg.get("suppress_base_overlap_min", 0.75))
    filtered_base = [
        proposal
        for proposal in base
        if all(
            bbox_smaller_overlap(proposal.bbox_xyxy, supplement.bbox_xyxy) < overlap_min
            for supplement in supplements
        )
    ]
    return select_top_proposals([*supplements, *filtered_base], cfg, profiler=profiler)


def _odd_kernel_px(px: int) -> int:
    px = int(px)
    if px <= 1:
        return 0
    return px + 1 - px % 2


def _dark_blob_trigger_cfg(dcfg: dict) -> dict:
    trigger_cfg = dcfg.get("trigger", {})
    if not isinstance(trigger_cfg, dict):
        trigger_cfg = {}
    legacy_enabled = dcfg.get("trigger_enabled", False)
    return {**trigger_cfg, "enabled": bool(trigger_cfg.get("enabled", legacy_enabled))}


def _dark_blob_trigger_passes(crop: np.ndarray, dcfg: dict) -> bool:
    trigger_cfg = _dark_blob_trigger_cfg(dcfg)
    if not trigger_cfg.get("enabled", False):
        return True
    if crop.size == 0:
        return False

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
    return linear_quantile(residual, quantile) >= quantile_threshold


def _dark_residual_crop_cv2(crop: np.ndarray, sigma: float) -> np.ndarray:
    if sigma > 0:
        background = cv2.GaussianBlur(
            crop,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT101,
        )
    else:
        background = crop
    return np.maximum(background - crop, 0.0).astype(np.float32)


def _dark_residual_crop_torch(crop: np.ndarray, sigma: float, device_name: str = "cuda") -> np.ndarray:
    if not torch.cuda.is_available() and str(device_name).startswith("cuda"):
        raise RuntimeError("CUDA is not available for torch dark_blob backend")
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.ascontiguousarray(crop, dtype=np.float32)).to(device=device).view(
        1,
        1,
        crop.shape[0],
        crop.shape[1],
    )
    background = gaussian_blur2d_torch_reflect101(x, sigma=float(sigma)) if sigma > 0 else x
    residual = torch.clamp(background - x, min=0.0)
    return residual.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)


def _record_dark_blob_fallback(
    fallback_events: list[dict[str, object]] | None,
    requested: str,
    actual: str,
    exc: Exception,
) -> None:
    if fallback_events is None:
        return
    fallback_events.append(
        {
            "backend": "dark_blob",
            "requested": requested,
            "actual": actual,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    )


def _dark_residual_crop(
    crop: np.ndarray,
    dcfg: dict,
    sigma: float,
    fallback_events: list[dict[str, object]] | None = None,
) -> np.ndarray:
    backend = str(dcfg.get("backend", "cv2")).lower()
    if backend not in {"torch", "torch_gpu", "gpu"}:
        return _dark_residual_crop_cv2(crop, sigma)
    try:
        return _dark_residual_crop_torch(crop, sigma, str(dcfg.get("torch_device", "cuda")))
    except Exception as exc:
        if not bool(dcfg.get("backend_fallback_on_error", True)):
            raise
        _record_dark_blob_fallback(fallback_events, backend, "cv2", exc)
        return _dark_residual_crop_cv2(crop, sigma)


def dark_residual_crop(
    crop: np.ndarray,
    dcfg: dict,
    sigma: float,
    fallback_events: list[dict[str, object]] | None = None,
) -> np.ndarray:
    return _dark_residual_crop(crop, dcfg, sigma, fallback_events=fallback_events)


def _clip_x_intervals_to_roi(
    x_intervals: list[tuple[int, int]] | None,
    roi: ValidROI,
) -> list[tuple[int, int]]:
    if x_intervals is None:
        return [(roi.x1, roi.x2)]
    return merge_x_intervals(x_intervals, roi.x1, roi.x2)


def _binary_interval_from_threshold(
    values: np.ndarray,
    threshold: float,
    close_px: int,
    dilate_px: int,
) -> np.ndarray:
    binary = (values >= threshold).astype(np.uint8)
    if close_px > 1:
        close_px += 1 - close_px % 2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    if dilate_px > 1:
        dilate_px += 1 - dilate_px % 2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px))
        binary = cv2.dilate(binary, kernel, iterations=1)
    return binary


def _column_mask_to_x_intervals(
    mask: np.ndarray,
    x_offset: int,
    expand_px: int,
    x_min: int,
    x_max: int,
) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for offset, selected in enumerate(mask.astype(bool).tolist() + [False]):
        if selected and start is None:
            start = offset
        elif not selected and start is not None:
            intervals.append((x_offset + start - expand_px, x_offset + offset + expand_px))
            start = None
    return merge_x_intervals(intervals, x_min, x_max)


def proposals_from_anomaly_map(
    amap: np.ndarray,
    roi: ValidROI,
    cfg: dict,
    profiler: StageProfiler | None = None,
    x_intervals: list[tuple[int, int]] | None = None,
) -> list[Proposal]:
    ccfg = cfg["connected_components"]
    tcfg = cfg["threshold"]
    rx1, ry1, rx2, ry2 = roi.as_xyxy()

    out: list[Proposal] = []
    with _measure(profiler, "threshold"):
        amap_roi = np.asarray(amap[ry1:ry2, rx1:rx2], dtype=np.float32)
        global_thr = quantile_threshold(amap_roi.reshape(-1), tcfg["global_quantile"], tcfg.get("min_score", 0.0))
        close_px = int(ccfg.get("morph_close_px", 0))
        dilate_px = int(ccfg.get("morph_dilate_px", 0))
        intervals = _clip_x_intervals_to_roi(x_intervals, roi)
        risk_cfg = cfg.get("risk_intervals", {})
        if x_intervals is not None and bool(risk_cfg.get("include_threshold_columns", True)):
            threshold_expand = int(
                risk_cfg.get("threshold_expand_px", max(close_px, dilate_px, 0) + 2)
            )
            threshold_intervals = _column_mask_to_x_intervals(
                (amap_roi >= global_thr).any(axis=0),
                rx1,
                max(0, threshold_expand),
                rx1,
                rx2,
            )
            intervals = merge_x_intervals([*intervals, *threshold_intervals], rx1, rx2)
        interval_binaries: list[tuple[int, np.ndarray, np.ndarray]] = []
        for ix1, ix2 in intervals:
            x0 = max(0, int(ix1) - rx1)
            x1 = min(rx2 - rx1, int(ix2) - rx1)
            if x1 <= x0:
                continue
            values = amap_roi[:, x0:x1]
            binary = _binary_interval_from_threshold(values, global_thr, close_px, dilate_px)
            interval_binaries.append((int(ix1), values, binary))

    with _measure(profiler, "cc"):
        h, w = amap.shape
        border = int(ccfg.get("border_exclusion_px", 0))
        for interval_x1, interval_values, binary in interval_binaries:
            n_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for label in range(1, n_labels):
                x, y, bw, bh, area = stats[label].tolist()
                x_abs = int(x + interval_x1)
                y_abs = int(y + ry1)
                if area < ccfg["min_area_px"] or bw < ccfg["min_width_px"] or bh < ccfg["min_height_px"]:
                    continue
                if area > ccfg["max_area_ratio"] * h * w:
                    continue
                if border and (
                    x_abs <= border
                    or y_abs <= border
                    or x_abs + bw >= w - border
                    or y_abs + bh >= h - border
                ):
                    continue
                aspect = max(bw / max(bh, 1), bh / max(bw, 1))
                if aspect > ccfg["max_aspect_ratio"]:
                    continue

                comp_mask = labels == label
                vals = interval_values[comp_mask]
                peak = float(vals.max())
                mean = float(vals.mean())
                if peak < ccfg["min_peak_score"] or mean < ccfg["min_mean_score"]:
                    continue

                bbox = [x_abs, y_abs, int(x_abs + bw), int(y_abs + bh)]
                roi_border = int(ccfg.get("roi_border_exclusion_px", 0))
                roi_border_y = int(ccfg.get("roi_border_exclusion_y_px", 0))
                if roi_border and (
                    bbox[0] < rx1 + roi_border
                    or bbox[2] > rx2 - roi_border
                ):
                    continue
                if roi_border_y and (
                    bbox[1] < ry1 + roi_border_y
                    or bbox[3] > ry2 - roi_border_y
                ):
                    continue
                bx1, by1 = max(bbox[0], rx1), max(bbox[1], ry1)
                bx2, by2 = min(bbox[2], rx2), min(bbox[3], ry2)
                inter = max(0, bx2 - bx1) * max(0, by2 - by1)
                box_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                invalid_overlap = 1.0 - inter / box_area
                if invalid_overlap > ccfg["invalid_roi_overlap_max"]:
                    continue

                score = 0.7 * peak + 0.3 * mean
                out.append(Proposal(bbox, score, peak, mean, int(area)))

    return select_top_proposals(out, cfg, profiler=profiler)


def dark_blob_supplement_proposals(
    gray: np.ndarray,
    roi: ValidROI,
    cfg: dict,
    fallback_events: list[dict[str, object]] | None = None,
    x_intervals: list[tuple[int, int]] | None = None,
    precomputed_dark_residual: np.ndarray | None = None,
) -> list[Proposal]:
    dcfg = cfg.get("dark_blob", {})
    if not dcfg.get("enabled", False):
        return []

    ccfg = cfg["connected_components"]
    rx1, ry1, rx2, ry2 = roi.as_xyxy()
    crop = gray[ry1:ry2, rx1:rx2].astype(np.float32)
    if crop.size == 0:
        return []
    if not _dark_blob_trigger_passes(crop, dcfg):
        return []

    sigma = float(dcfg.get("background_sigma", 31.0))
    intervals = _clip_x_intervals_to_roi(x_intervals, roi)
    full_dark_residual: np.ndarray | None = None
    full_threshold: float | None = None
    if precomputed_dark_residual is not None or x_intervals is None:
        if precomputed_dark_residual is not None:
            full_dark_residual = np.asarray(precomputed_dark_residual, dtype=np.float32)
        else:
            full_dark_residual = _dark_residual_crop(crop, dcfg, sigma, fallback_events=fallback_events)
        if full_dark_residual.shape != crop.shape:
            raise ValueError(
                "precomputed_dark_residual shape mismatch: "
                f"got={full_dark_residual.shape}, expected={crop.shape}"
            )

    contrast_quantile = float(dcfg.get("contrast_quantile", 0.99))
    min_contrast = float(dcfg.get("min_contrast", 18.0))
    if full_dark_residual is not None:
        full_threshold = max(min_contrast, linear_quantile(full_dark_residual, contrast_quantile))

    open_px = _odd_kernel_px(int(dcfg.get("morph_open_px", 0)))
    close_px = _odd_kernel_px(int(dcfg.get("morph_close_px", 9)))
    risk_cfg = cfg.get("risk_intervals", {})
    if (
        x_intervals is not None
        and full_dark_residual is not None
        and full_threshold is not None
        and bool(risk_cfg.get("include_dark_threshold_columns", True))
    ):
        dark_expand = int(risk_cfg.get("dark_threshold_expand_px", max(open_px, close_px, 0) + 2))
        dark_threshold_intervals = _column_mask_to_x_intervals(
            (full_dark_residual >= full_threshold).any(axis=0),
            rx1,
            max(0, dark_expand),
            rx1,
            rx2,
        )
        intervals = merge_x_intervals([*intervals, *dark_threshold_intervals], rx1, rx2)
    out: list[Proposal] = []
    h, w = gray.shape
    roi_area = max(1, (rx2 - rx1) * (ry2 - ry1))

    min_area = int(dcfg.get("min_area_px", max(ccfg["min_area_px"], 24)))
    min_width = int(dcfg.get("min_width_px", ccfg["min_width_px"]))
    min_height = int(dcfg.get("min_height_px", ccfg["min_height_px"]))
    max_area_ratio = float(dcfg.get("max_area_ratio", min(float(ccfg["max_area_ratio"]), 0.05)))
    max_aspect_ratio = float(dcfg.get("max_aspect_ratio", min(float(ccfg["max_aspect_ratio"]), 20.0)))
    min_fill_ratio = float(dcfg.get("min_fill_ratio", 0.08))
    min_mean_contrast = float(dcfg.get("min_mean_contrast", min_contrast))
    min_peak_contrast = float(dcfg.get("min_peak_contrast", min_contrast))
    roi_border = int(dcfg.get("roi_border_exclusion_px", ccfg.get("roi_border_exclusion_px", 0)))
    roi_border_y = int(dcfg.get("roi_border_exclusion_y_px", ccfg.get("roi_border_exclusion_y_px", 0)))
    bbox_padding = int(dcfg.get("bbox_padding_px", 0))

    for ix1, ix2 in intervals:
        x0 = max(0, int(ix1) - rx1)
        x1 = min(rx2 - rx1, int(ix2) - rx1)
        if x1 <= x0:
            continue
        if full_dark_residual is None:
            interval_crop = crop[:, x0:x1]
            interval_residual = _dark_residual_crop(
                interval_crop,
                dcfg,
                sigma,
                fallback_events=fallback_events,
            )
            threshold = max(min_contrast, linear_quantile(interval_residual, contrast_quantile))
        else:
            interval_residual = full_dark_residual[:, x0:x1]
            threshold = float(full_threshold)
        binary = (interval_residual >= threshold).astype(np.uint8)
        if open_px:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        if close_px:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        n_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label in range(1, n_labels):
            x, y, bw, bh, area = stats[label].tolist()
            if area < min_area or bw < min_width or bh < min_height:
                continue
            if area > max_area_ratio * roi_area:
                continue
            aspect = max(bw / max(bh, 1), bh / max(bw, 1))
            if aspect > max_aspect_ratio:
                continue
            fill_ratio = area / max(1, bw * bh)
            if fill_ratio < min_fill_ratio:
                continue

            bbox = [
                max(rx1, int(ix1 + x - bbox_padding)),
                max(ry1, int(ry1 + y - bbox_padding)),
                min(rx2, int(ix1 + x + bw + bbox_padding)),
                min(ry2, int(ry1 + y + bh + bbox_padding)),
            ]
            border = int(ccfg.get("border_exclusion_px", 0))
            if border and (
                bbox[0] <= border or bbox[1] <= border or bbox[2] >= w - border or bbox[3] >= h - border
            ):
                continue
            if roi_border and (bbox[0] < rx1 + roi_border or bbox[2] > rx2 - roi_border):
                continue
            if roi_border_y and (bbox[1] < ry1 + roi_border_y or bbox[3] > ry2 - roi_border_y):
                continue

            comp_mask = labels == label
            vals = interval_residual[comp_mask]
            peak = float(vals.max())
            mean = float(vals.mean())
            if peak < min_peak_contrast or mean < min_mean_contrast:
                continue

            norm = max(threshold, 1e-6)
            peak_score = peak / norm
            mean_score = mean / norm
            score = 0.7 * peak_score + 0.3 * mean_score
            out.append(Proposal(bbox, float(score), float(peak_score), float(mean_score), int(area)))

    return select_top_proposals(out, cfg)
