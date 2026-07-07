import numpy as np

from steelad.utils.array_stats import linear_quantile


def test_linear_quantile_matches_numpy_quantile():
    values = np.array([4.0, 1.0, 8.0, 2.0, 9.0, 3.0], dtype=np.float32)

    for quantile in [0.0, 0.01, 0.5, 0.9, 0.999, 1.0]:
        assert linear_quantile(values, quantile) == float(np.quantile(values, quantile))
