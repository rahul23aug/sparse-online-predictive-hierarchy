from __future__ import annotations

import argparse
import json
from pathlib import Path

from sph_system.config import load_config
from sph_system.dashboard.plots import save_surprise_plot
from sph_system.dashboard.terminal import print_terminal_snapshot
from sph_system.runtime.checkpoint import save_checkpoint
from sph_system.runtime.engine import OnlineEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    engine = OnlineEngine(cfg)

    surprise_trace: list[float] = []
    steps = cfg.runtime.steps if args.steps is None else args.steps
    for i in range(1, steps + 1):
        out = engine.tick()
        surprise_trace.append(out.layer_surprises[-1].score)
        if i % cfg.dashboard.refresh_every == 0:
            print_terminal_snapshot(engine, i)

    metrics = engine.metrics.snapshot()
    metrics_path = Path(cfg.runtime.metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_checkpoint(cfg.runtime.checkpoint_path, engine.state_dict())
    save_surprise_plot(surprise_trace, "outputs/plots/demo_surprise.png")
    print("Demo complete")
    print(metrics)


if __name__ == "__main__":
    main()
