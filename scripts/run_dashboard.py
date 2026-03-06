from __future__ import annotations

import argparse

from sph_system.config import load_config
from sph_system.dashboard.terminal import print_terminal_snapshot
from sph_system.runtime.engine import OnlineEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--steps", type=int, default=300)
    args = parser.parse_args()

    cfg = load_config(args.config)
    engine = OnlineEngine(cfg)
    for i in range(1, args.steps + 1):
        engine.tick()
        if i % max(1, cfg.dashboard.refresh_every) == 0:
            print_terminal_snapshot(engine, i)


if __name__ == "__main__":
    main()
