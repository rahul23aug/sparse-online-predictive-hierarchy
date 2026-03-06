import numpy as np

from sph_system.signals.surprise import SurpriseScorer
from sph_system.types import Prediction, SparseState


def test_surprise_higher_for_mismatch() -> None:
    scorer = SurpriseScorer(window=20)
    pred_good = Prediction(indices=np.array([1, 2]), values=np.array([1.0, 1.0]), confidence=0.9)
    pred_bad = Prediction(indices=np.array([7, 8]), values=np.array([1.0, 1.0]), confidence=0.9)
    actual = SparseState(indices=np.array([1, 2]), values=np.array([1.0, 1.0]), dimension=16)

    good = scorer.score(pred_good, actual).score
    bad = scorer.score(pred_bad, actual).score
    assert bad > good
