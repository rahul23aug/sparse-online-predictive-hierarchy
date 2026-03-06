from sph_system.config import load_config
from sph_system.data.synthetic import SyntheticFeatureStream


def test_synthetic_stream_shapes_and_regimes() -> None:
    cfg = load_config("configs/default.yaml")
    cfg.stream.anomaly_probability = 0.35
    stream = SyntheticFeatureStream(cfg.stream, cfg.seed)

    regimes = set()
    spikes = 0
    prev_mean = None
    for _ in range(300):
        obs = stream.next()
        assert obs.features.shape[0] == cfg.stream.feature_dim
        regimes.add(int(obs.meta.get("regime", 0.0)))
        cur_mean = float(abs(obs.features).mean())
        if prev_mean is not None and cur_mean > prev_mean * 2.0:
            spikes += 1
        prev_mean = cur_mean

    assert len(regimes) >= 1
    assert spikes >= 1
