from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class RuntimeConfig:
    steps: int = 1000
    checkpoint_every: int = 250
    checkpoint_path: str = "outputs/checkpoints/demo_checkpoint.pkl"
    metrics_path: str = "outputs/metrics/demo_metrics.json"
    log_every: int = 50


@dataclass(slots=True)
class StreamConfig:
    kind: str = "synthetic"
    feature_dim: int = 24
    anomaly_probability: float = 0.02
    regime_switch_probability: float = 0.01
    drift_scale: float = 0.01
    jump_scale: float = 3.0


@dataclass(slots=True)
class EncodingConfig:
    output_dim: int = 256
    top_k: int = 16
    bucket_count: int = 8


@dataclass(slots=True)
class NormalizationConfig:
    epsilon: float = 1e-6
    decay: float = 0.02


@dataclass(slots=True)
class TemporalConfig:
    decay: float = 0.002
    min_count: float = 1.0
    max_edges: int = 20000
    horizon: int = 1
    smoothing: float = 0.2


@dataclass(slots=True)
class HierarchyConfig:
    layers: int = 2
    summary_dim: int = 16


@dataclass(slots=True)
class SignalsConfig:
    surprise_window: int = 100
    anomaly_z: float = 2.8
    regime_persistence: int = 8


@dataclass(slots=True)
class ApiConfig:
    host: str = "0.0.0.0"
    port: int = 8010


@dataclass(slots=True)
class DashboardConfig:
    enabled: bool = True
    refresh_every: int = 20


@dataclass(slots=True)
class AppConfig:
    seed: int = 7
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    temporal: TemporalConfig = field(default_factory=TemporalConfig)
    hierarchy: HierarchyConfig = field(default_factory=HierarchyConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)



def _merge_dataclass(cls: type[Any], values: dict[str, Any] | None) -> Any:
    payload = {} if values is None else dict(values)
    return cls(**payload)


def load_config(path: str | Path) -> AppConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return AppConfig(
        seed=int(raw.get("seed", 7)),
        runtime=_merge_dataclass(RuntimeConfig, raw.get("runtime")),
        stream=_merge_dataclass(StreamConfig, raw.get("stream")),
        encoding=_merge_dataclass(EncodingConfig, raw.get("encoding")),
        normalization=_merge_dataclass(NormalizationConfig, raw.get("normalization")),
        temporal=_merge_dataclass(TemporalConfig, raw.get("temporal")),
        hierarchy=_merge_dataclass(HierarchyConfig, raw.get("hierarchy")),
        signals=_merge_dataclass(SignalsConfig, raw.get("signals")),
        api=_merge_dataclass(ApiConfig, raw.get("api")),
        dashboard=_merge_dataclass(DashboardConfig, raw.get("dashboard")),
    )
