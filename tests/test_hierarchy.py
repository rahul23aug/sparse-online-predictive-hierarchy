import numpy as np

from sph_system.config import load_config
from sph_system.hierarchy.manager import HierarchyManager


def test_hierarchy_step() -> None:
    cfg = load_config("configs/pi_safe.yaml")
    manager = HierarchyManager.from_config(cfg)
    x = np.random.default_rng(1).normal(size=cfg.stream.feature_dim)
    out = manager.step(x.astype(float), 1.0)
    assert len(out.layer_predictions) == cfg.hierarchy.layers
    assert out.latest_actual is not None
