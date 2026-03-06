from __future__ import annotations

from dataclasses import dataclass, field

from sph_system.config import AppConfig
from sph_system.data.synthetic import SyntheticFeatureStream, SyntheticMarketStream
from sph_system.hierarchy.manager import HierarchyManager
from sph_system.runtime.metrics import RollingMetrics
from sph_system.types import Observation, StepOutput


@dataclass(slots=True)
class OnlineEngine:
    cfg: AppConfig
    hierarchy: HierarchyManager = field(init=False)
    metrics: RollingMetrics = field(init=False)
    stream: SyntheticFeatureStream | SyntheticMarketStream = field(init=False)
    latest_step: StepOutput | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.hierarchy = HierarchyManager.from_config(self.cfg)
        self.metrics = RollingMetrics(window=self.cfg.signals.surprise_window)
        if self.cfg.stream.kind == "synthetic_market":
            self.stream = SyntheticMarketStream(self.cfg.stream, self.cfg.seed)
        else:
            self.stream = SyntheticFeatureStream(self.cfg.stream, self.cfg.seed)
        self.latest_step: StepOutput | None = None

    def tick(self) -> StepOutput:
        obs: Observation = self.stream.next()
        result = self.hierarchy.step(obs.features, obs.timestamp)
        surprise = result.layer_surprises[-1].score
        anomaly = result.anomaly_flags[-1]
        self.metrics.update(surprise, anomaly)
        self.latest_step = result
        return result

    def latest_prediction(self) -> dict[str, object]:
        if self.latest_step is None:
            return {}
        pred = self.latest_step.layer_predictions[-1]
        return {
            "indices": pred.indices.tolist(),
            "values": pred.values.tolist(),
            "confidence": pred.confidence,
            "horizon": pred.horizon,
        }

    def latest_actual(self) -> dict[str, object]:
        if self.latest_step is None or self.latest_step.latest_actual is None:
            return {}
        actual = self.latest_step.latest_actual
        return {"indices": actual.indices.tolist(), "values": actual.values.tolist()}

    def latest_surprise(self) -> dict[str, float]:
        if self.latest_step is None:
            return {}
        s = self.latest_step.layer_surprises[-1]
        return {
            "score": s.score,
            "zscore": s.zscore,
            "activation_mismatch": s.activation_mismatch,
            "magnitude_error": s.magnitude_error,
            "regime_flag": float(self.latest_step.regime_flag),
            "anomaly_flag": float(self.latest_step.anomaly_flags[-1]),
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "cfg": self.cfg,
            "latest_step": self.latest_step,
            "metrics": self.metrics.snapshot(),
            "engine": self,
        }
