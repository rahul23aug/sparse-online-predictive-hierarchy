from __future__ import annotations

from typing import Protocol

from sph_system.types import Observation


class StreamSource(Protocol):
    def next(self) -> Observation:
        ...
