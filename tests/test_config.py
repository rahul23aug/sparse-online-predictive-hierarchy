from sph_system.config import load_config


def test_config_load_default() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.stream.feature_dim > 0
    assert cfg.encoding.top_k > 0
    assert cfg.temporal.max_edges > 0
