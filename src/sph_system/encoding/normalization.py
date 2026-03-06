from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sph_system.types import FloatArray


@dataclass(slots=True)
class RunningNormalizer:
    dim: int
    epsilon: float = 1e-6
    decay: float = 0.02
    mean: FloatArray = field(init=False)
    var: FloatArray = field(init=False)
    initialized: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.mean = np.zeros(self.dim, dtype=np.float64)
        self.var = np.ones(self.dim, dtype=np.float64)
        self.initialized = False

    def transform(self, x: FloatArray) -> FloatArray:
        if x.shape[0] != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {x.shape[0]}")

        if not self.initialized:
            self.mean = x.copy()
            self.var = np.ones_like(x)
            self.initialized = True
            return np.zeros_like(x)

        delta = x - self.mean
        self.mean += self.decay * delta
        self.var = (1.0 - self.decay) * self.var + self.decay * (delta**2)
        std = np.sqrt(self.var + self.epsilon)
        return (x - self.mean) / std
