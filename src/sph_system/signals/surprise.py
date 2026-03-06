from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sph_system.types import Prediction, SparseState, SurpriseResult
from sph_system.utils.math_utils import jaccard_distance
from sph_system.utils.ring_buffer import RingBuffer


@dataclass(slots=True)
class SurpriseScorer:
    window: int = 100
    hist: RingBuffer[float] = field(init=False)

    def __post_init__(self) -> None:
        self.hist = RingBuffer[float](self.window)

    def score(self, pred: Prediction, actual: SparseState) -> SurpriseResult:
        mismatch = jaccard_distance(pred.indices, actual.indices)

        pred_dense = np.zeros(actual.dimension, dtype=np.float64)
        pred_dense[pred.indices] = pred.values
        actual_dense = actual.as_dense()
        mag_error = float(np.mean(np.abs(pred_dense - actual_dense)))

        raw = 0.6 * mismatch + 0.4 * mag_error
        vals = self.hist.values()
        mu = float(np.mean(vals)) if vals else raw
        sigma = float(np.std(vals)) if vals else 1e-6
        z = 0.0 if sigma <= 1e-8 else (raw - mu) / sigma
        z = max(-10.0, min(10.0, z))
        self.hist.append(raw)

        return SurpriseResult(
            score=float(raw),
            zscore=float(z),
            activation_mismatch=float(mismatch),
            magnitude_error=float(mag_error),
        )
