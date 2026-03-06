from __future__ import annotations

import json
from pathlib import Path

from sph_system.runtime.checkpoint import save_checkpoint
from sph_system.runtime.engine import OnlineEngine
from sph_system.utils.logging_utils import build_logger


def run_loop(engine: OnlineEngine, steps: int | None = None) -> dict[str, float]:
    logger = build_logger()
    total_steps = engine.cfg.runtime.steps if steps is None else steps

    for i in range(1, total_steps + 1):
        step = engine.tick()
        if i % engine.cfg.runtime.log_every == 0:
            s = step.layer_surprises[-1]
            logger.info(
                "step=%s surprise=%.4f z=%.3f anomaly=%s regime=%s",
                i,
                s.score,
                s.zscore,
                step.anomaly_flags[-1],
                step.regime_flag,
            )
        if i % engine.cfg.runtime.checkpoint_every == 0:
            save_checkpoint(engine.cfg.runtime.checkpoint_path, engine.state_dict())

    metrics = engine.metrics.snapshot()
    path = Path(engine.cfg.runtime.metrics_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
