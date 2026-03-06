from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sph_system.utils.ring_buffer import RingBuffer


@dataclass(slots=True)
class RollingMetrics:
    window: int = 200
    surprises: RingBuffer[float] = field(init=False)
    anomaly_flags: RingBuffer[int] = field(init=False)

    def __post_init__(self) -> None:
        self.surprises = RingBuffer(self.window)
        self.anomaly_flags = RingBuffer(self.window)

    def update(self, surprise: float, anomaly_flag: bool) -> None:
        self.surprises.append(float(surprise))
        self.anomaly_flags.append(1 if anomaly_flag else 0)

    def snapshot(self) -> dict[str, float]:
        svals = self.surprises.values()
        avals = self.anomaly_flags.values()
        return {
            "surprise_mean": float(np.mean(svals)) if svals else 0.0,
            "surprise_std": float(np.std(svals)) if svals else 0.0,
            "anomaly_rate": float(np.mean(avals)) if avals else 0.0,
            "count": float(len(svals)),
        }
