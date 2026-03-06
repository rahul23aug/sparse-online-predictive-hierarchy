from pathlib import Path

from sph_system.config import load_config
from sph_system.runtime.checkpoint import load_checkpoint
from sph_system.runtime.engine import OnlineEngine
from sph_system.runtime.loop import run_loop


def test_runtime_loop_checkpoint(tmp_path: Path) -> None:
    cfg = load_config("configs/pi_safe.yaml")
    cfg.runtime.steps = 30
    cfg.runtime.checkpoint_every = 10
    cfg.runtime.checkpoint_path = str(tmp_path / "cp.pkl")
    cfg.runtime.metrics_path = str(tmp_path / "metrics.json")

    engine = OnlineEngine(cfg)
    metrics = run_loop(engine)
    assert "surprise_mean" in metrics
    payload = load_checkpoint(cfg.runtime.checkpoint_path)
    assert "metrics" in payload
