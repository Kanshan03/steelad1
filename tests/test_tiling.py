import numpy as np
import torch

from steelad.data.roi import ValidROI
from steelad.data.tiling import (
    extract_tile,
    filter_tiles_by_x_intervals,
    generate_horizontal_tiles,
    merge_anomaly_tile_tensors,
    merge_anomaly_tiles,
    merge_x_intervals,
)


def test_generate_horizontal_tiles_covers_roi_end():
    roi = ValidROI(100, 0, 1900, 512)
    tiles = generate_horizontal_tiles((2048, 512), roi, (512, 512), (384, 512), "512x512")
    assert tiles[0].x1 == 100
    assert tiles[-1].x2 == 1900
    assert all(t.y1 == 0 and t.y2 == 512 for t in tiles)


def test_extract_tile_pads_to_target():
    gray = np.ones((512, 300), dtype=np.uint8)
    roi = ValidROI(0, 0, 300, 512)
    tile = generate_horizontal_tiles((300, 512), roi, (512, 512), (384, 512), "512x512")[0]
    crop = extract_tile(gray, tile, (512, 512))
    assert crop.shape == (512, 512)


def test_merge_anomaly_tiles_max():
    tiles = generate_horizontal_tiles((1024, 512), ValidROI(0, 0, 1024, 512), (512, 512), (512, 512), "s")
    maps = [np.ones((512, 512), dtype=np.float32), np.full((512, 512), 2, dtype=np.float32)]
    out = merge_anomaly_tiles(maps, tiles, (512, 1024), fuse="max")
    assert out[:, :512].max() == 1
    assert out[:, 512:].max() == 2


def test_merge_anomaly_tile_tensors_matches_numpy_max():
    tiles = generate_horizontal_tiles((1024, 512), ValidROI(0, 0, 1024, 512), (512, 512), (512, 512), "s")
    maps = [np.ones((512, 512), dtype=np.float32), np.full((512, 512), 2, dtype=np.float32)]
    tensor_maps = [torch.from_numpy(amap) for amap in maps]

    expected = merge_anomaly_tiles(maps, tiles, (512, 1024), fuse="max")
    actual = merge_anomaly_tile_tensors(tensor_maps, tiles, (512, 1024), fuse="max")

    assert np.allclose(actual.numpy(), expected)


def test_merge_x_intervals_clips_and_merges():
    intervals = merge_x_intervals([(-20, 50), (40, 80), (200, 250)], x_min=0, x_max=220)
    assert intervals == [(0, 80), (200, 220)]


def test_filter_tiles_by_x_intervals():
    tiles = generate_horizontal_tiles((1536, 512), ValidROI(0, 0, 1536, 512), (512, 512), (512, 512), "s")
    selected = filter_tiles_by_x_intervals(tiles, [(700, 900)])
    assert [tile.x1 for tile in selected] == [512]


def test_filter_tiles_by_x_intervals_center_mode():
    tiles = generate_horizontal_tiles((1536, 512), ValidROI(0, 0, 1536, 512), (512, 512), (512, 512), "s")
    selected = filter_tiles_by_x_intervals(tiles, [(700, 900)], mode="center")
    assert [tile.x1 for tile in selected] == [512]
