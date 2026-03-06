from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from sph_system.data.base import StreamSource
from sph_system.types import Observation


@dataclass(slots=True)
class MarketStreamAdapter(StreamSource):
    """Pluggable adapter stub for future live feeds."""

    source_name: str = "stub"

    def next(self) -> Observation:
        raise NotImplementedError("Live market adapter is intentionally not implemented in this prototype")


@dataclass(slots=True)
class ReplayAdapter(StreamSource):
    observations: list[Observation]
    idx: int = 0

    def next(self) -> Observation:
        if not self.observations:
            raise RuntimeError("ReplayAdapter has no observations")
        obs = self.observations[self.idx % len(self.observations)]
        self.idx += 1
        return obs
