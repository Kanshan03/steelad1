import torch

from steelad.patchcore.coreset import approximate_greedy_coreset
from steelad.patchcore.knn import knn_l2_scores


def test_knn_shapes():
    query = torch.randn(17, 8)
    memory = torch.randn(31, 8)
    dist, idx = knn_l2_scores(query, memory, k=5, chunk_query=7, chunk_memory=11)
    assert dist.shape == (17, 5)
    assert idx.shape == (17, 5)
    assert torch.all(dist[:, 0] <= dist[:, -1])


def test_coreset_shape():
    embeddings = torch.randn(100, 16)
    selected = approximate_greedy_coreset(embeddings, ratio=0.1, max_vectors=20, seed=1)
    assert selected.shape == (10, 16)
