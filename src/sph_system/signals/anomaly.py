from __future__ import annotations

from dataclasses import dataclass

from sph_system.types import SurpriseResult


@dataclass(slots=True)
class AnomalyDetector:
    z_threshold: float = 2.8

    def is_anomaly(self, surprise: SurpriseResult) -> bool:
        return surprise.zscore >= self.z_threshold
