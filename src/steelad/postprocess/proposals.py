from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from steelad.data.roi import ValidROI
from steelad.postprocess.threshold import quantile_threshold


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


def nms(proposals: list[Proposal], iou_thr: float) -> list[Proposal]:
    proposals = sorted(proposals, key=lambda p: p.score, reverse=True)
    kept: list[Proposal] = []
    for proposal in proposals:
        if all(bbox_iou(proposal.bbox_xyxy, kept_proposal.bbox_xyxy) < iou_thr for kept_proposal in kept):
            kept.append(proposal)
    return kept


def proposals_from_anomaly_map(amap: np.ndarray, roi: ValidROI, cfg: dict) -> list[Proposal]:
    ccfg = cfg["connected_components"]
    tcfg = cfg["threshold"]

    amap2 = amap.copy().astype(np.float32)
    mask_roi = np.zeros_like(amap2, dtype=bool)
    mask_roi[roi.y1 : roi.y2, roi.x1 : roi.x2] = True
    amap2[~mask_roi] = 0.0

    global_thr = quantile_threshold(amap2[mask_roi], tcfg["global_quantile"], tcfg.get("min_score", 0.0))
    binary = (amap2 >= global_thr).astype(np.uint8)

    n_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out: list[Proposal] = []
    h, w = amap2.shape

    border = int(ccfg.get("border_exclusion_px", 0))
    for label in range(1, n_labels):
        x, y, bw, bh, area = stats[label].tolist()
        if area < ccfg["min_area_px"] or bw < ccfg["min_width_px"] or bh < ccfg["min_height_px"]:
            continue
        if area > ccfg["max_area_ratio"] * h * w:
            continue
        if border and (x <= border or y <= border or x + bw >= w - border or y + bh >= h - border):
            continue
        aspect = max(bw / max(bh, 1), bh / max(bw, 1))
        if aspect > ccfg["max_aspect_ratio"]:
            continue

        comp_mask = labels == label
        vals = amap2[comp_mask]
        peak = float(vals.max())
        mean = float(vals.mean())
        if peak < ccfg["min_peak_score"] or mean < ccfg["min_mean_score"]:
            continue

        bbox = [int(x), int(y), int(x + bw), int(y + bh)]
        rx1, ry1, rx2, ry2 = roi.as_xyxy()
        roi_border = int(ccfg.get("roi_border_exclusion_px", 0))
        if roi_border and (
            bbox[0] < rx1 + roi_border
            or bbox[2] > rx2 - roi_border
            or bbox[1] < ry1 + roi_border
            or bbox[3] > ry2 - roi_border
        ):
            continue
        ix1, iy1 = max(bbox[0], rx1), max(bbox[1], ry1)
        ix2, iy2 = min(bbox[2], rx2), min(bbox[3], ry2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        box_area = max(1, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
        invalid_overlap = 1.0 - inter / box_area
        if invalid_overlap > ccfg["invalid_roi_overlap_max"]:
            continue

        score = 0.7 * peak + 0.3 * mean
        out.append(Proposal(bbox, score, peak, mean, int(area)))

    out = nms(out, cfg["proposal"]["nms_iou"])
    return out[: cfg["proposal"]["max_proposals_per_image"]]
