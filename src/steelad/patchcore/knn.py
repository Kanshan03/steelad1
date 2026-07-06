from __future__ import annotations

import torch


def _validate_knn_inputs(query: torch.Tensor, memory: torch.Tensor | None = None) -> None:
    if query.ndim != 2:
        raise ValueError("query must be a 2D tensor")
    if memory is not None:
        if memory.ndim != 2:
            raise ValueError("memory must be a 2D tensor")
        if query.shape[1] != memory.shape[1]:
            raise ValueError("Embedding dims mismatch")
        if memory.shape[0] == 0:
            raise ValueError("memory bank is empty")


@torch.inference_mode()
def knn_l2_topk_cdist(
    query: torch.Tensor,
    memory: torch.Tensor,
    k: int = 9,
    chunk_query: int = 8192,
    chunk_memory: int = 65536,
    distance: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact L2 kNN distances with torch.cdist."""
    if distance != "l2":
        raise ValueError(f"Only l2 distance is supported in MVP, got {distance}")
    _validate_knn_inputs(query, memory)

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


@torch.inference_mode()
def knn_l2_top1_normalized_mm(
    query: torch.Tensor,
    memory_t: torch.Tensor,
    chunk_query: int = 32768,
    distance: str = "l2",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Top-1 L2 KNN for L2-normalized embeddings using query @ memory.T."""
    if distance != "l2":
        raise ValueError(f"Only l2 distance is supported in MVP, got {distance}")
    if query.ndim != 2 or memory_t.ndim != 2:
        raise ValueError("query and memory_t must be 2D tensors")
    if query.shape[1] != memory_t.shape[0]:
        raise ValueError("Embedding dims mismatch")
    if memory_t.shape[1] == 0:
        raise ValueError("memory bank is empty")

    all_dist: list[torch.Tensor] = []
    all_idx: list[torch.Tensor] = []
    chunk_query = max(1, int(chunk_query))
    for qs in range(0, query.shape[0], chunk_query):
        q = query[qs : qs + chunk_query].to(dtype=memory_t.dtype)
        sim = torch.mm(q, memory_t)
        best_sim, best_idx = torch.max(sim, dim=1, keepdim=True)
        dist = torch.sqrt(torch.clamp(2.0 - 2.0 * best_sim.float(), min=0.0))
        all_dist.append(dist)
        all_idx.append(best_idx)
    return torch.cat(all_dist, dim=0), torch.cat(all_idx, dim=0)


@torch.inference_mode()
def knn_l2_scores(
    query: torch.Tensor,
    memory: torch.Tensor,
    k: int = 9,
    chunk_query: int = 8192,
    chunk_memory: int = 65536,
    distance: str = "l2",
    backend: str = "cdist",
    memory_t: torch.Tensor | None = None,
    memory_dtype: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute kNN distances from query patches to the PatchCore memory bank."""
    backend = str(backend or "cdist").lower()
    if backend == "cdist":
        return knn_l2_topk_cdist(
            query,
            memory,
            k=k,
            chunk_query=chunk_query,
            chunk_memory=chunk_memory,
            distance=distance,
        )
    if backend == "normalized_gemm":
        if int(k) != 1:
            raise ValueError("normalized_gemm backend supports only k=1")
        if memory_t is None:
            memory_t = memory.t().contiguous()
        return knn_l2_top1_normalized_mm(
            query,
            memory_t,
            chunk_query=chunk_query,
            distance=distance,
        )
    raise ValueError(f"Unsupported KNN backend: {backend}")
