from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.inference_mode()
def approximate_greedy_coreset(
    embeddings: torch.Tensor,
    ratio: float,
    max_vectors: int,
    seed: int = 42,
    candidate_vectors: int | None = None,
    projection_dim: int | None = None,
    max_selected: int | None = None,
) -> torch.Tensor:
    """Select representative embeddings using a pure PyTorch greedy approximation."""
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be an NxC tensor")
    n = embeddings.shape[0]
    if n == 0:
        raise ValueError("empty embeddings")
    target = min(max(1, int(n * ratio)), max_vectors, n)
    if max_selected is not None:
        target = min(target, int(max_selected))
    generator = torch.Generator(device=embeddings.device)
    generator.manual_seed(seed)

    original = F.normalize(embeddings.float(), p=2, dim=1)
    embeddings = original
    pre_max = min(n, max(max_vectors * 10, target))
    if candidate_vectors is not None:
        pre_max = min(pre_max, int(candidate_vectors))
    if n > pre_max:
        idx = torch.randperm(n, generator=generator, device=embeddings.device)[:pre_max]
        embeddings = embeddings[idx]
        original = original[idx]
        n = embeddings.shape[0]
        target = min(target, n)

    if projection_dim is not None and 0 < int(projection_dim) < embeddings.shape[1]:
        proj = torch.randn(
            embeddings.shape[1],
            int(projection_dim),
            generator=generator,
            device=embeddings.device,
            dtype=embeddings.dtype,
        )
        embeddings = F.normalize(embeddings @ proj, p=2, dim=1)

    first = torch.randint(0, n, (1,), generator=generator, device=embeddings.device)
    selected = [first]
    min_dist = torch.cdist(embeddings[first], embeddings).squeeze(0)
    for _ in range(1, target):
        next_idx = torch.argmax(min_dist).view(1)
        selected.append(next_idx)
        dist = torch.cdist(embeddings[next_idx], embeddings).squeeze(0)
        min_dist = torch.minimum(min_dist, dist)
    selected_idx = torch.cat(selected)
    return original[selected_idx]
