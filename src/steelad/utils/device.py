from __future__ import annotations


def choose_device(requested: str = "cuda") -> str:
    try:
        import torch
    except ModuleNotFoundError:
        return "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        return "cpu"
    return requested
