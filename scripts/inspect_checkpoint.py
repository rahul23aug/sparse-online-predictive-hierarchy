from __future__ import annotations

import argparse

from sph_system.runtime.checkpoint import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", required=True)
    args = parser.parse_args()

    payload = load_checkpoint(args.path)
    keys = sorted(payload.keys())
    print({"keys": keys, "metrics": payload.get("metrics", {})})


if __name__ == "__main__":
    main()
