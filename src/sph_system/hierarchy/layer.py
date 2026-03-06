from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sph_system.encoding.normalization import RunningNormalizer
from sph_system.encoding.sparse_encoder import SparseEncoder
from sph_system.signals.anomaly import AnomalyDetector
from sph_system.signals.surprise import SurpriseScorer
from sph_system.temporal.predictor import OnlineTemporalPredictor
from sph_system.types import FloatArray, Prediction, SparseState, SurpriseResult


@dataclass(slots=True)
class HierarchyLayer:
    normalizer: RunningNormalizer
    encoder: SparseEncoder
    predictor: OnlineTemporalPredictor
    surprise: SurpriseScorer
    anomaly: AnomalyDetector

    def step(self, dense_features: FloatArray) -> tuple[SparseState, Prediction, SurpriseResult, bool]:
        norm = self.normalizer.transform(dense_features)
        sparse = self.encoder.encode(norm)
        pred = self.predictor.predict(sparse)
        surpr = self.surprise.score(pred, sparse)
        flag = self.anomaly.is_anomaly(surpr)
        self.predictor.update(sparse)
        return sparse, pred, surpr, flag

    def summarize(self, sparse: SparseState, summary_dim: int) -> FloatArray:
        dense = sparse.as_dense()
        if summary_dim >= dense.shape[0]:
            return dense
        block = dense.shape[0] // summary_dim
        if block <= 0:
            return dense[:summary_dim]
        out = np.zeros(summary_dim, dtype=np.float64)
        for i in range(summary_dim):
            s = i * block
            e = min(dense.shape[0], s + block)
            out[i] = float(np.mean(dense[s:e])) if e > s else 0.0
        return out
