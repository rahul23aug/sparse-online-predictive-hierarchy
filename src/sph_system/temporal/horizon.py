from __future__ import annotations

from sph_system.temporal.predictor import OnlineTemporalPredictor
from sph_system.types import Prediction, SparseState


def multi_step_projection(
    predictor: OnlineTemporalPredictor,
    state: SparseState,
    horizon: int,
) -> list[Prediction]:
    preds: list[Prediction] = []
    cur = state
    for h in range(max(1, horizon)):
        pred = predictor.predict(cur)
        pred.horizon = h + 1
        preds.append(pred)
        if pred.indices.size == 0:
            break
    return preds
