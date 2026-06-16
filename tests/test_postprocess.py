import numpy as np

from steelad.data.roi import ValidROI
from steelad.postprocess.proposals import bbox_iou, proposals_from_anomaly_map


def test_bbox_iou():
    assert bbox_iou([0, 0, 10, 10], [5, 5, 15, 15]) == 25 / 175


def test_proposals_from_anomaly_map():
    amap = np.zeros((64, 128), dtype=np.float32)
    amap[20:30, 40:55] = 1.0
    cfg = {
        "threshold": {"global_quantile": 0.99, "min_score": 0.2},
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "min_mean_score": 0.5,
            "min_peak_score": 0.5,
            "border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    proposals = proposals_from_anomaly_map(amap, ValidROI(0, 0, 128, 64), cfg)
    assert len(proposals) == 1
    assert proposals[0].bbox_xyxy == [40, 20, 55, 30]


def test_proposals_filter_roi_border_band():
    amap = np.zeros((64, 128), dtype=np.float32)
    amap[20:30, 10:25] = 1.0
    cfg = {
        "threshold": {"global_quantile": 0.99, "min_score": 0.2},
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "min_mean_score": 0.5,
            "min_peak_score": 0.5,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 8,
            "invalid_roi_overlap_max": 0.05,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    proposals = proposals_from_anomaly_map(amap, ValidROI(8, 0, 120, 64), cfg)
    assert proposals == []
