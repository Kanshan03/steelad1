from __future__ import annotations

import numpy as np


def quantile_threshold(values: np.ndarray, quantile: float, min_score: float = 0.0) -> float:
    if values.size == 0:
        return float(min_score)
    return max(float(min_score), float(np.quantile(values, quantile)))
