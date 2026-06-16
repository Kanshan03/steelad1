from __future__ import annotations

import torch


@torch.inference_mode()
def knn_l2_scores(
    query: torch.Tensor,
    memory: torch.Tensor,
    k: int = 9,
    chunk_query: int = 8192,
    chunk_memory: int = 65536,
    distance: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute kNN distances from query patches to the PatchCore memory bank."""
    if distance != "l2":
        raise ValueError(f"Only l2 distance is supported in MVP, got {distance}")
    if query.ndim != 2 or memory.ndim != 2:
        raise ValueError("query and memory must be 2D tensors")
    if query.shape[1] != memory.shape[1]:
        raise ValueError("Embedding dims mismatch")
    if memory.shape[0] == 0:
        raise ValueError("memory bank is empty")

    out_k = min(k, memory.shape[0])
    all_dist: list[torch.Tensor] = []
    all_idx: list[torch.Tensor] = []
    for qs in range(0, query.shape[0], chunk_query):
        q = query[qs : qs + chunk_query]
        best_d = None
        best_i = None
        for ms in range(0, memory.shape[0], chunk_memory):
            m = memory[ms : ms + chunk_memory]
            d = torch.cdist(q.float(), m.float(), p=2)
            local_d, local_i = torch.topk(d, k=min(out_k, m.shape[0]), largest=False, dim=1)
            local_i = local_i + ms
            if best_d is None:
                best_d, best_i = local_d, local_i
            else:
                cat_d = torch.cat([best_d, local_d], dim=1)
                cat_i = torch.cat([best_i, local_i], dim=1)
                best_d, order = torch.topk(cat_d, k=min(out_k, cat_d.shape[1]), largest=False, dim=1)
                best_i = torch.gather(cat_i, 1, order)
        assert best_d is not None and best_i is not None
        all_dist.append(best_d)
        all_idx.append(best_i)
    return torch.cat(all_dist, dim=0), torch.cat(all_idx, dim=0)
