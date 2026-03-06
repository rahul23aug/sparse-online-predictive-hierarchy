from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class RegimeShiftDetector:
    persistence: int = 8
    count: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.count = 0

    def update(self, anomaly_flag: bool) -> bool:
        self.count = self.count + 1 if anomaly_flag else max(0, self.count - 1)
        return self.count >= self.persistence
