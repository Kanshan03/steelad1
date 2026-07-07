import numpy as np
import torch

from steelad.data.roi import ValidROI
from steelad.patchcore.anomaly_map import (
    gaussian_blur2d_torch_reflect101,
    patch_scores_to_anomaly_map,
    patch_scores_to_anomaly_map_tensors,
    patch_scores_to_anomaly_maps,
    photometric_anomaly_crop_torch,
    photometric_anomaly_map,
    small_contrast_anomaly_crop_torch,
    small_contrast_anomaly_map,
)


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


def test_torch_reflect101_gaussian_matches_cv2():
    import cv2

    arr = np.arange(35, dtype=np.float32).reshape(5, 7)
    expected = cv2.GaussianBlur(arr, (0, 0), sigmaX=1.2, sigmaY=1.2, borderType=cv2.BORDER_REFLECT101)

    tensor = torch.from_numpy(arr).view(1, 1, 5, 7)
    actual = gaussian_blur2d_torch_reflect101(tensor, sigma=1.2).squeeze().numpy()

    assert np.allclose(actual, expected, atol=1e-5)


def test_torch_photometric_crop_detects_dark_blob():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    gray[:, :8] = 0
    gray[:, 88:] = 0
    gray[16:36, 52:70] = 58

    crop = photometric_anomaly_crop_torch(gray, ValidROI(8, 0, 88, 64), gaussian_sigma=7.0, device="cpu")

    assert float(crop[20:32, 48:58].mean()) > 0.5
    assert float(crop[40:52, 16:32].mean()) < 0.1


def test_torch_small_contrast_crop_detects_tiny_bright_spot():
    gray = np.full((64, 96), 128, dtype=np.uint8)
    gray[:, :8] = 0
    gray[:, 88:] = 0
    gray[28:32, 48:52] = 150

    crop = small_contrast_anomaly_crop_torch(gray, ValidROI(8, 0, 88, 64), kernel_px=13, device="cpu")

    assert float(crop[28:32, 40:44].max()) > 0.8
    assert float(crop[40:52, 16:32].mean()) < 0.1


def test_batch_patch_scores_to_anomaly_maps_matches_single():
    patch_scores = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    batch_maps = patch_scores_to_anomaly_maps(patch_scores, grid_hw=(4, 4), out_hw=(16, 16), gaussian_sigma=1.5)
    single_maps = [
        patch_scores_to_anomaly_map(row, grid_hw=(4, 4), out_hw=(16, 16), gaussian_sigma=1.5)
        for row in patch_scores
    ]

    assert len(batch_maps) == 2
    for batch_map, single_map in zip(batch_maps, single_maps, strict=True):
        assert np.allclose(batch_map, single_map)


def test_torch_patch_scores_to_anomaly_maps_matches_cpu_without_blur():
    patch_scores = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    tensor_maps = patch_scores_to_anomaly_map_tensors(
        patch_scores,
        grid_hw=(4, 4),
        out_hw=(16, 16),
        gaussian_sigma=0.0,
    )
    cpu_maps = patch_scores_to_anomaly_maps(
        patch_scores,
        grid_hw=(4, 4),
        out_hw=(16, 16),
        gaussian_sigma=0.0,
    )

    assert tuple(tensor_maps.shape) == (2, 16, 16)
    for tensor_map, cpu_map in zip(tensor_maps, cpu_maps, strict=True):
        assert np.allclose(tensor_map.numpy(), cpu_map)


def test_torch_patch_scores_to_anomaly_maps_matches_cpu_with_blur():
    patch_scores = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    tensor_maps = patch_scores_to_anomaly_map_tensors(
        patch_scores,
        grid_hw=(4, 4),
        out_hw=(16, 16),
        gaussian_sigma=1.5,
    )
    cpu_maps = patch_scores_to_anomaly_maps(
        patch_scores,
        grid_hw=(4, 4),
        out_hw=(16, 16),
        gaussian_sigma=1.5,
    )

    for tensor_map, cpu_map in zip(tensor_maps, cpu_maps, strict=True):
        assert np.allclose(tensor_map.numpy(), cpu_map, atol=1e-5)
