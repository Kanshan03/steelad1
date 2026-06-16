from __future__ import annotations

from collections import defaultdict

import torch
from tqdm import tqdm


def average_logs(logs: list[dict[str, float]]) -> dict[str, float]:
    if not logs:
        return {}
    totals: dict[str, float] = defaultdict(float)
    for row in logs:
        for key, value in row.items():
            totals[key] += float(value)
    return {key: value / len(logs) for key, value in totals.items()}


def move_batch(batch, device: torch.device):
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    if isinstance(batch, (list, tuple)):
        return type(batch)(move_batch(x, device) for x in batch)
    if isinstance(batch, dict):
        return {k: move_batch(v, device) for k, v in batch.items()}
    return batch


def progress(iterable, enabled: bool = True, **kwargs):
    return tqdm(iterable, **kwargs) if enabled else iterable
