import numpy as np

from steelad.data.roi import detect_valid_roi, mask_invalid_columns


def test_detect_valid_roi_with_black_borders():
    img = np.zeros((512, 2048), dtype=np.uint8)
    img[:, 100:1900] = 80
    roi = detect_valid_roi(img, black_pixel_threshold=8, margin_x=0)
    assert abs(roi.x1 - 100) < 8
    assert abs(roi.x2 - 1900) < 8
    assert roi.y1 == 0 and roi.y2 == 512


def test_detect_valid_roi_rejects_dim_noisy_black_edge():
    img = np.zeros((512, 2048), dtype=np.uint8)
    img[:, 256:1802] = 80
    img[:, 1802:1822] = 9
    roi = detect_valid_roi(img, black_pixel_threshold=8, min_col_mean=20.0, margin_x=0)
    assert abs(roi.x1 - 256) < 8
    assert abs(roi.x2 - 1802) < 8


def test_detect_valid_roi_falls_back_to_full_image():
    img = np.zeros((512, 2048), dtype=np.uint8)
    roi = detect_valid_roi(img)
    assert roi.as_xyxy() == [0, 0, 2048, 512]


def test_mask_invalid_columns():
    img = np.zeros((4, 8), dtype=np.uint8)
    roi = detect_valid_roi(img, min_valid_width=1)
    mask = mask_invalid_columns((4, 8), roi)
    assert mask.shape == (4, 8)
    assert mask.all()
