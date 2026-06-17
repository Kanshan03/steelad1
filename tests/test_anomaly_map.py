import numpy as np

from steelad.data.roi import ValidROI
from steelad.patchcore.anomaly_map import photometric_anomaly_map, small_contrast_anomaly_map


def test_photometric_anomaly_map_detects_dark_blob_inside_roi():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    gray[:, :8] = 0
    gray[:, 88:] = 0
    gray[16:36, 52:70] = 58

    amap = photometric_anomaly_map(gray, ValidROI(8, 0, 88, 64), gaussian_sigma=7.0)

    defect_mean = float(amap[20:32, 56:66].mean())
    background_mean = float(amap[40:52, 24:40].mean())
    assert defect_mean > 0.5
    assert background_mean < 0.1
    assert defect_mean > background_mean + 0.4
    assert np.all(amap[:, :8] == 0.0)
    assert np.all(amap[:, 88:] == 0.0)


def test_small_contrast_anomaly_map_detects_tiny_bright_spot():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    gray[:, :8] = 0
    gray[:, 88:] = 0
    gray[28:32, 48:52] = 150

    amap = small_contrast_anomaly_map(gray, ValidROI(8, 0, 88, 64), kernel_px=13)

    spot_peak = float(amap[28:32, 48:52].max())
    background_mean = float(amap[40:52, 24:40].mean())
    assert spot_peak > 0.8
    assert background_mean < 0.1
    assert np.all(amap[:, :8] == 0.0)
    assert np.all(amap[:, 88:] == 0.0)
