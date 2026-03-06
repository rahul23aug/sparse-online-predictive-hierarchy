from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sph_system.types import FloatArray, SparseState
from sph_system.utils.math_utils import top_k_indices


@dataclass(slots=True)
class SparseEncoder:
    input_dim: int
    output_dim: int
    top_k: int
    bucket_count: int = 8

    def encode(self, x: FloatArray) -> SparseState:
        if x.shape[0] != self.input_dim:
            raise ValueError(f"expected input_dim={self.input_dim}, got {x.shape[0]}")

        # Deterministic bucketized feature expansion into output space.
        expanded = np.zeros(self.output_dim, dtype=np.float64)
        stride = max(1, self.output_dim // max(1, self.input_dim))

        for i in range(self.input_dim):
            bucket = int((i * self.bucket_count + int(abs(x[i]) * 10)) % max(1, stride))
            idx = (i * stride + bucket) % self.output_dim
            expanded[idx] += float(x[i])

        idx = top_k_indices(expanded, self.top_k)
        vals = expanded[idx]
        return SparseState(indices=idx.astype(np.int64), values=vals.astype(np.float64), dimension=self.output_dim)
