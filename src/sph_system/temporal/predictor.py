from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sph_system.temporal.transition_memory import StateKey, TransitionMemory
from sph_system.types import Prediction, SparseState


@dataclass(slots=True)
class OnlineTemporalPredictor:
    memory: TransitionMemory
    output_dim: int
    top_k: int
    smoothing: float = 0.2
    prev_key: StateKey | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.prev_key = None

    def _key(self, state: SparseState) -> StateKey:
        return tuple(sorted(map(int, state.indices.tolist())))

    def predict(self, state: SparseState) -> Prediction:
        key = self._key(state)
        next_key, confidence = self.memory.predict(key)
        if next_key is None:
            return Prediction(
                indices=np.array([], dtype=np.int64),
                values=np.array([], dtype=np.float64),
                confidence=0.0,
                horizon=1,
            )

        pred_indices = np.array(next_key[: self.top_k], dtype=np.int64)
        pred_values = np.full(pred_indices.shape[0], fill_value=max(0.1, confidence), dtype=np.float64)
        return Prediction(indices=pred_indices, values=pred_values, confidence=confidence, horizon=1)

    def update(self, state: SparseState) -> None:
        key = self._key(state)
        if self.prev_key is not None:
            self.memory.add(self.prev_key, key, weight=1.0)
        self.prev_key = key
