from __future__ import annotations

from pathlib import Path


def save_surprise_plot(values: list[float], out_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    if not values:
        return

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(10, 3.5))
    plt.plot(values, label="surprise", linewidth=1.2)
    plt.title("Surprise Over Time")
    plt.xlabel("Step")
    plt.ylabel("Score")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
