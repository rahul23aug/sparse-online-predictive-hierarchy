from __future__ import annotations

from sph_system.runtime.engine import OnlineEngine


def print_terminal_snapshot(engine: OnlineEngine, step: int) -> None:
    pred = engine.latest_prediction()
    actual = engine.latest_actual()
    surprise = engine.latest_surprise()
    print(
        f"[step={step}] conf={pred.get('confidence', 0):.3f} "
        f"surprise={surprise.get('score', 0):.4f} z={surprise.get('zscore', 0):.3f} "
        f"anom={int(surprise.get('anomaly_flag', 0))} regime={int(surprise.get('regime_flag', 0))} "
        f"pred_k={len(pred.get('indices', []))} actual_k={len(actual.get('indices', []))}"
    )
