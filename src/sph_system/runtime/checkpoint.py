from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any


def save_checkpoint(path: str, payload: dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        pickle.dump(payload, f)


def load_checkpoint(path: str) -> dict[str, Any]:
    with Path(path).open("rb") as f:
        return pickle.load(f)
