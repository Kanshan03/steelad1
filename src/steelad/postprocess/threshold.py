from __future__ import annotations

import numpy as np

from steelad.utils.array_stats import linear_quantile


def quantile_threshold(values: np.ndarray, quantile: float, min_score: float = 0.0) -> float:
    if values.size == 0:
        return float(min_score)
    return max(float(min_score), linear_quantile(values, quantile))
