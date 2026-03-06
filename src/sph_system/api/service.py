from __future__ import annotations

from dataclasses import asdict

from fastapi import FastAPI

from sph_system.config import load_config
from sph_system.runtime.engine import OnlineEngine

app = FastAPI(title="SPH System API", version="0.1.0")
_engine = OnlineEngine(load_config("configs/default.yaml"))


def _ensure_live() -> None:
    if _engine.latest_step is None:
        _engine.tick()
    for _ in range(3):
        pred = _engine.latest_prediction()
        if pred.get("indices"):
            break
        _engine.tick()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/latest_prediction")
def latest_prediction() -> dict[str, object]:
    _ensure_live()
    return _engine.latest_prediction()


@app.get("/latest_actual")
def latest_actual() -> dict[str, object]:
    _ensure_live()
    return _engine.latest_actual()


@app.get("/latest_surprise")
def latest_surprise() -> dict[str, float]:
    _ensure_live()
    return _engine.latest_surprise()


@app.get("/recent_metrics")
def recent_metrics() -> dict[str, float]:
    _ensure_live()
    return _engine.metrics.snapshot()


@app.get("/config_summary")
def config_summary() -> dict[str, object]:
    cfg = _engine.cfg
    return {
        "seed": cfg.seed,
        "stream": asdict(cfg.stream),
        "encoding": asdict(cfg.encoding),
        "temporal": asdict(cfg.temporal),
        "hierarchy": asdict(cfg.hierarchy),
        "signals": asdict(cfg.signals),
    }
