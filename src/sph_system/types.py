from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(slots=True)
class Observation:
    timestamp: float
    features: FloatArray
    meta: Dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class SparseState:
    indices: IntArray
    values: FloatArray
    dimension: int

    def as_dense(self) -> FloatArray:
        dense = np.zeros(self.dimension, dtype=np.float64)
        dense[self.indices] = self.values
        return dense


@dataclass(slots=True)
class Prediction:
    indices: IntArray
    values: FloatArray
    confidence: float
    horizon: int = 1


@dataclass(slots=True)
class SurpriseResult:
    score: float
    zscore: float
    activation_mismatch: float
    magnitude_error: float


@dataclass(slots=True)
class StepOutput:
    timestamp: float
    layer_predictions: list[Prediction]
    layer_surprises: list[SurpriseResult]
    anomaly_flags: list[bool]
    regime_flag: bool
    latest_actual: Optional[SparseState]
