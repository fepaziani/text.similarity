import numpy as np
from scipy.cluster.hierarchy import linkage

from cluster_documents import best_k


def test_best_k_finds_separated_groups():
    rng = np.random.default_rng(0)
    centres = np.eye(3) * 5
    points = np.vstack([c + rng.normal(scale=0.1, size=(10, 3)) for c in centres])
    points /= np.linalg.norm(points, axis=1, keepdims=True)
    k, scores = best_k(linkage(points, "ward"), points, max_k=8)
    assert k == 3
    assert all(2 <= kk <= 8 for kk, _ in scores)
