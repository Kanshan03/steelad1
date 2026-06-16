from steelad.eval.metrics import _select_best_grid


def test_select_best_grid_respects_normal_budget():
    rows = [
        {"normal_avg_proposals": 2.0, "synthetic_avg_proposals": 5.0, "synthetic_image_hit_rate": 1.0},
        {"normal_avg_proposals": 0.5, "synthetic_avg_proposals": 1.0, "synthetic_image_hit_rate": 0.5},
        {"normal_avg_proposals": 0.8, "synthetic_avg_proposals": 2.0, "synthetic_image_hit_rate": 0.7},
    ]
    assert _select_best_grid(rows, max_avg_normal=1.0) == 2


def test_select_best_grid_falls_back_to_lowest_normal():
    rows = [
        {"normal_avg_proposals": 2.0, "synthetic_avg_proposals": 5.0, "synthetic_image_hit_rate": 1.0},
        {"normal_avg_proposals": 1.5, "synthetic_avg_proposals": 0.0, "synthetic_image_hit_rate": 0.0},
    ]
    assert _select_best_grid(rows, max_avg_normal=1.0) == 1
