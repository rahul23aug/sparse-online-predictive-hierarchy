from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def top_k_indices(values: NDArray[np.float64], k: int) -> NDArray[np.int64]:
    if k <= 0:
        return np.array([], dtype=np.int64)
    if k >= values.shape[0]:
        return np.argsort(-np.abs(values)).astype(np.int64)
    partition = np.argpartition(-np.abs(values), k - 1)[:k]
    ordered = partition[np.argsort(-np.abs(values[partition]))]
    return ordered.astype(np.int64)


def safe_l2(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)))


def jaccard_distance(a_idx: NDArray[np.int64], b_idx: NDArray[np.int64]) -> float:
    a = set(map(int, a_idx))
    b = set(map(int, b_idx))
    if not a and not b:
        return 0.0
    return 1.0 - (len(a & b) / max(1, len(a | b)))


def stable_sigmoid(x: float) -> float:
    x = max(-40.0, min(40.0, x))
    return 1.0 / (1.0 + np.exp(-x))
