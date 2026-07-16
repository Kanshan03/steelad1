from __future__ import annotations

import numpy as np
import torch

from steelad.data.roi import ValidROI
from steelad.patchcore.anomaly_map import (
    AuxiliaryGpuWorkspace,
    gaussian_blur2d_torch_reflect101,
    gray_roi_tensor,
    photometric_anomaly_crop_tensor,
    photometric_anomaly_crop_torch,
    small_contrast_anomaly_crop_tensor,
    small_contrast_anomaly_crop_torch,
)


def test_shared_gray_auxiliary_tensors_match_reference() -> None:
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, size=(64, 96), dtype=np.uint8)
    roi = ValidROI(8, 0, 88, 64)
    shared = gray_roi_tensor(gray, roi, "cpu")

    photo_reference = photometric_anomaly_crop_torch(gray, roi, gaussian_sigma=7.0, device="cpu")
    photo_shared = photometric_anomaly_crop_tensor(
        shared, gaussian_sigma=7.0, cache_workspace=True
    ).numpy()
    small_reference = small_contrast_anomaly_crop_torch(gray, roi, kernel_px=13, device="cpu")
    small_shared = small_contrast_anomaly_crop_tensor(
        shared, kernel_px=13, workspace=AuxiliaryGpuWorkspace()
    ).numpy()

    assert np.array_equal(photo_shared, photo_reference)
    assert np.array_equal(small_shared, small_reference)


def test_cached_gaussian_kernel_and_reflect_indices_are_exact() -> None:
    values = torch.arange(63, dtype=torch.float32).reshape(1, 1, 7, 9)

    reference = gaussian_blur2d_torch_reflect101(values, sigma=2.5)
    cached = gaussian_blur2d_torch_reflect101(values, sigma=2.5, cache_workspace=True)

    assert torch.equal(cached, reference)


def test_exact_morphology_workspace_is_reusable() -> None:
    values = torch.arange(99, dtype=torch.float32).reshape(1, 1, 9, 11)
    workspace = AuxiliaryGpuWorkspace()

    first = small_contrast_anomaly_crop_tensor(values, kernel_px=7, workspace=workspace).clone()
    second = small_contrast_anomaly_crop_tensor(values, kernel_px=7, workspace=workspace).clone()
    reference = small_contrast_anomaly_crop_tensor(values, kernel_px=7)

    assert torch.equal(first, reference)
    assert torch.equal(second, reference)
