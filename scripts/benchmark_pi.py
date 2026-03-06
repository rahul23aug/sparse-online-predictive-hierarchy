from __future__ import annotations

import argparse
import time

from sph_system.config import load_config
from sph_system.runtime.engine import OnlineEngine


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pi_safe.yaml")
    parser.add_argument("--steps", type=int, default=1500)
    args = parser.parse_args()

    cfg = load_config(args.config)
    engine = OnlineEngine(cfg)

    start = time.perf_counter()
    for _ in range(args.steps):
        engine.tick()
    elapsed = max(1e-9, time.perf_counter() - start)
    print({"steps": args.steps, "seconds": elapsed, "steps_per_sec": args.steps / elapsed})


if __name__ == "__main__":
    main()
