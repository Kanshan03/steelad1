import numpy as np

from steelad.data.roi import ValidROI
from steelad.postprocess.proposals import (
    Proposal,
    bbox_iou,
    combine_with_supplement_proposals,
    dark_blob_supplement_proposals,
    dark_residual_crop,
    proposals_from_anomaly_map,
)
from steelad.utils.profiling import StageProfiler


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


def test_proposals_profile_does_not_change_output():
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
    roi = ValidROI(0, 0, 128, 64)

    baseline = proposals_from_anomaly_map(amap, roi, cfg)
    profiler = StageProfiler(True)
    profiled = proposals_from_anomaly_map(amap, roi, cfg, profiler=profiler)
    timing = profiler.snapshot_ms()

    assert profiled == baseline
    assert timing["threshold_ms"] >= 0.0
    assert timing["cc_ms"] >= 0.0
    assert timing["nms_ms"] >= 0.0


def test_proposals_risk_interval_preserves_bbox_mapping():
    amap = np.zeros((64, 128), dtype=np.float32)
    amap[20:30, 48:64] = 1.0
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
            "morph_close_px": 0,
            "morph_dilate_px": 0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    roi = ValidROI(8, 0, 120, 64)

    baseline = proposals_from_anomaly_map(amap, roi, cfg)
    interval = proposals_from_anomaly_map(amap, roi, cfg, x_intervals=[(40, 80)])

    assert [proposal.bbox_xyxy for proposal in interval] == [proposal.bbox_xyxy for proposal in baseline]
    assert interval[0].bbox_xyxy == [48, 20, 64, 30]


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


def test_proposals_do_not_filter_top_edge_with_horizontal_roi_border():
    amap = np.zeros((64, 128), dtype=np.float32)
    amap[0:16, 40:55] = 1.0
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
    assert len(proposals) == 1
    assert proposals[0].bbox_xyxy == [40, 0, 55, 16]


def test_proposals_can_dilate_fragmented_response():
    amap = np.zeros((64, 128), dtype=np.float32)
    amap[20:26, 70:76] = 1.0
    amap[32:38, 80:86] = 0.95
    cfg = {
        "threshold": {"global_quantile": 0.99, "min_score": 0.5},
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "min_mean_score": 0.05,
            "min_peak_score": 0.5,
            "morph_close_px": 0,
            "morph_dilate_px": 9,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    proposals = proposals_from_anomaly_map(amap, ValidROI(0, 0, 128, 64), cfg)
    assert len(proposals) == 1
    assert proposals[0].bbox_xyxy[0] <= 70
    assert proposals[0].bbox_xyxy[1] <= 20
    assert proposals[0].bbox_xyxy[2] >= 86
    assert proposals[0].bbox_xyxy[3] >= 38


def test_dark_blob_supplement_boxes_dark_body_without_neighbor_merge():
    gray = np.full((96, 160), 128, dtype=np.uint8)
    gray[30:62, 112:140] = 82
    gray[38:54, 84:100] = 112
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "background_sigma": 9.0,
            "contrast_quantile": 0.95,
            "min_contrast": 12.0,
            "min_area_px": 24,
            "min_width_px": 4,
            "min_height_px": 4,
            "max_area_ratio": 0.2,
            "max_aspect_ratio": 10.0,
            "min_fill_ratio": 0.2,
            "min_mean_contrast": 12.0,
            "min_peak_contrast": 12.0,
            "morph_close_px": 5,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }

    proposals = dark_blob_supplement_proposals(gray, ValidROI(0, 0, 160, 96), cfg)

    assert len(proposals) == 1
    assert proposals[0].bbox_xyxy[0] >= 108
    assert proposals[0].bbox_xyxy[2] <= 144
    assert proposals[0].bbox_xyxy[1] <= 32
    assert proposals[0].bbox_xyxy[3] >= 60


def test_dark_blob_supplement_is_disabled_by_default():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    gray[16:36, 52:70] = 58
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }

    assert dark_blob_supplement_proposals(gray, ValidROI(0, 0, 96, 64), cfg) == []


def test_dark_blob_trigger_skips_low_contrast_roi():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "trigger": {"enabled": True, "downsample_max_side": 48},
            "background_sigma": 9.0,
            "min_contrast": 12.0,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }

    assert dark_blob_supplement_proposals(gray, ValidROI(0, 0, 96, 64), cfg) == []


def test_dark_blob_trigger_preserves_dark_blob_case():
    gray = np.full((96, 160), 128, dtype=np.uint8)
    gray[30:62, 112:140] = 82
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "trigger": {"enabled": True, "downsample_max_side": 80},
            "background_sigma": 9.0,
            "contrast_quantile": 0.95,
            "min_contrast": 12.0,
            "min_area_px": 24,
            "min_width_px": 4,
            "min_height_px": 4,
            "max_area_ratio": 0.2,
            "max_aspect_ratio": 10.0,
            "min_fill_ratio": 0.2,
            "min_mean_contrast": 12.0,
            "min_peak_contrast": 12.0,
            "morph_close_px": 5,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }

    proposals = dark_blob_supplement_proposals(gray, ValidROI(0, 0, 160, 96), cfg)

    assert len(proposals) == 1


def test_dark_blob_torch_backend_preserves_dark_blob_case_on_cpu():
    gray = np.full((96, 160), 128, dtype=np.uint8)
    gray[30:62, 112:140] = 82
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "backend": "torch",
            "torch_device": "cpu",
            "background_sigma": 9.0,
            "contrast_quantile": 0.95,
            "min_contrast": 12.0,
            "min_area_px": 24,
            "min_width_px": 4,
            "min_height_px": 4,
            "max_area_ratio": 0.2,
            "max_aspect_ratio": 10.0,
            "min_fill_ratio": 0.2,
            "min_mean_contrast": 12.0,
            "min_peak_contrast": 12.0,
            "morph_close_px": 5,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }

    proposals = dark_blob_supplement_proposals(gray, ValidROI(0, 0, 160, 96), cfg)

    assert len(proposals) == 1


def test_dark_blob_interval_with_precomputed_residual_matches_full_roi():
    gray = np.full((96, 160), 128, dtype=np.uint8)
    gray[30:62, 112:140] = 82
    cfg = {
        "connected_components": {
            "min_area_px": 10,
            "min_width_px": 2,
            "min_height_px": 2,
            "max_area_ratio": 0.5,
            "max_aspect_ratio": 20.0,
            "border_exclusion_px": 0,
            "roi_border_exclusion_px": 0,
            "invalid_roi_overlap_max": 0.05,
        },
        "dark_blob": {
            "enabled": True,
            "background_sigma": 9.0,
            "contrast_quantile": 0.95,
            "min_contrast": 12.0,
            "min_area_px": 24,
            "min_width_px": 4,
            "min_height_px": 4,
            "max_area_ratio": 0.2,
            "max_aspect_ratio": 10.0,
            "min_fill_ratio": 0.2,
            "min_mean_contrast": 12.0,
            "min_peak_contrast": 12.0,
            "morph_close_px": 5,
        },
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    roi = ValidROI(0, 0, 160, 96)
    crop = gray[roi.y1 : roi.y2, roi.x1 : roi.x2].astype(np.float32)
    residual = dark_residual_crop(crop, cfg["dark_blob"], sigma=9.0)

    baseline = dark_blob_supplement_proposals(gray, roi, cfg)
    interval = dark_blob_supplement_proposals(
        gray,
        roi,
        cfg,
        x_intervals=[(96, 152)],
        precomputed_dark_residual=residual,
    )

    assert [proposal.bbox_xyxy for proposal in interval] == [proposal.bbox_xyxy for proposal in baseline]


def test_dark_blob_supplement_replaces_overlapping_base_fragment():
    cfg = {
        "dark_blob": {"suppress_base_overlap_min": 0.75},
        "proposal": {"nms_iou": 0.3, "max_proposals_per_image": 5},
    }
    base = [
        Proposal([1731, 78, 1767, 109], 0.9, 0.9, 0.9, 100),
        Proposal([1635, 96, 1733, 153], 0.8, 0.8, 0.8, 100),
    ]
    supplement = [Proposal([1728, 81, 1772, 155], 1.1, 1.2, 0.9, 100)]

    combined = combine_with_supplement_proposals(base, supplement, cfg)

    assert [p.bbox_xyxy for p in combined] == [[1728, 81, 1772, 155], [1635, 96, 1733, 153]]
