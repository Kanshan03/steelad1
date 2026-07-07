from __future__ import annotations

import math

import numpy as np


def linear_quantile(values: np.ndarray, quantile: float) -> float:
    arr = np.asarray(values).reshape(-1)
    if arr.size == 0:
        raise ValueError("values must not be empty")
    q = min(max(float(quantile), 0.0), 1.0)
    if q == 0.0:
        return float(arr.min())
    if q == 1.0:
        return float(arr.max())

    pos = (arr.size - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(np.partition(arr, lo)[lo])
    frac = pos - lo
    part = np.partition(arr, (lo, hi))
    return float(part[lo] * (1.0 - frac) + part[hi] * frac)
