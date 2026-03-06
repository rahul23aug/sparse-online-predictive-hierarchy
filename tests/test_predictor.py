import numpy as np

from sph_system.temporal.predictor import OnlineTemporalPredictor
from sph_system.temporal.transition_memory import TransitionMemory
from sph_system.types import SparseState


def _state(indices: list[int], dim: int = 32) -> SparseState:
    vals = np.ones(len(indices), dtype=np.float64)
    return SparseState(indices=np.array(indices, dtype=np.int64), values=vals, dimension=dim)


def test_predictor_learns_transition() -> None:
    mem = TransitionMemory(decay=0.0, min_count=0.0, max_edges=100)
    pred = OnlineTemporalPredictor(memory=mem, output_dim=32, top_k=3)
    a = _state([1, 2, 3])
    b = _state([4, 5, 6])

    for _ in range(20):
        pred.update(a)
        pred.update(b)

    out = pred.predict(a)
    assert set(out.indices.tolist()) == {4, 5, 6}
    assert out.confidence > 0.5
