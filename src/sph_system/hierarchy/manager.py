from __future__ import annotations

from dataclasses import dataclass

from sph_system.config import AppConfig
from sph_system.encoding.normalization import RunningNormalizer
from sph_system.encoding.sparse_encoder import SparseEncoder
from sph_system.hierarchy.layer import HierarchyLayer
from sph_system.signals.anomaly import AnomalyDetector
from sph_system.signals.regime import RegimeShiftDetector
from sph_system.signals.surprise import SurpriseScorer
from sph_system.temporal.predictor import OnlineTemporalPredictor
from sph_system.temporal.transition_memory import TransitionMemory
from sph_system.types import FloatArray, Prediction, SparseState, StepOutput, SurpriseResult


@dataclass(slots=True)
class HierarchyManager:
    layers: list[HierarchyLayer]
    summary_dim: int
    regime: RegimeShiftDetector

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "HierarchyManager":
        layers: list[HierarchyLayer] = []
        dim = cfg.stream.feature_dim
        for _ in range(cfg.hierarchy.layers):
            normalizer = RunningNormalizer(
                dim=dim,
                epsilon=cfg.normalization.epsilon,
                decay=cfg.normalization.decay,
            )
            encoder = SparseEncoder(
                input_dim=dim,
                output_dim=cfg.encoding.output_dim,
                top_k=cfg.encoding.top_k,
                bucket_count=cfg.encoding.bucket_count,
            )
            memory = TransitionMemory(
                decay=cfg.temporal.decay,
                min_count=cfg.temporal.min_count,
                max_edges=cfg.temporal.max_edges,
            )
            predictor = OnlineTemporalPredictor(
                memory=memory,
                output_dim=cfg.encoding.output_dim,
                top_k=cfg.encoding.top_k,
                smoothing=cfg.temporal.smoothing,
            )
            surprise = SurpriseScorer(window=cfg.signals.surprise_window)
            anomaly = AnomalyDetector(z_threshold=cfg.signals.anomaly_z)
            layers.append(HierarchyLayer(normalizer, encoder, predictor, surprise, anomaly))
            dim = cfg.hierarchy.summary_dim

        regime = RegimeShiftDetector(persistence=cfg.signals.regime_persistence)
        return cls(layers=layers, summary_dim=cfg.hierarchy.summary_dim, regime=regime)

    def step(self, features: FloatArray, timestamp: float) -> StepOutput:
        in_features = features
        preds: list[Prediction] = []
        surprises: list[SurpriseResult] = []
        anomalies: list[bool] = []
        actual: SparseState | None = None

        for layer in self.layers:
            sparse, pred, surprise, anomaly = layer.step(in_features)
            preds.append(pred)
            surprises.append(surprise)
            anomalies.append(anomaly)
            actual = sparse
            in_features = layer.summarize(sparse, self.summary_dim)

        regime = self.regime.update(any(anomalies))
        return StepOutput(
            timestamp=timestamp,
            layer_predictions=preds,
            layer_surprises=surprises,
            anomaly_flags=anomalies,
            regime_flag=regime,
            latest_actual=actual,
        )
