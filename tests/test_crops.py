from steelad.postprocess.crops import adaptive_padding_for_bbox, expand_bbox


def test_adaptive_padding_uses_less_context_for_tiny_boxes():
    cfg = {
        "padding_px": 48,
        "adaptive_padding": {
            "enabled": True,
            "small_long_side_px": 32,
            "small_padding_px": 16,
            "large_long_side_px": 96,
            "large_padding_px": 80,
        },
    }

    assert adaptive_padding_for_bbox([10, 10, 18, 20], cfg) == 16
    assert adaptive_padding_for_bbox([10, 10, 130, 90], cfg) == 80


def test_expand_bbox_clips_to_roi():
    expanded = expand_bbox([10, 10, 20, 20], 16, (64, 64), clip_xyxy=[8, 0, 40, 40])

    assert expanded == [8, 0, 36, 36]
