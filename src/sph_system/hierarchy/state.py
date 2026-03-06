from __future__ import annotations

from dataclasses import dataclass

from sph_system.types import Prediction, SparseState, SurpriseResult


@dataclass(slots=True)
class LayerState:
    latest_sparse: SparseState | None = None
    latest_prediction: Prediction | None = None
    latest_surprise: SurpriseResult | None = None
    anomaly_flag: bool = False
