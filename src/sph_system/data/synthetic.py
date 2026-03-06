from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sph_system.config import StreamConfig
from sph_system.data.market_features import OrderBookSnapshot, extract_market_features
from sph_system.types import Observation
from sph_system.utils.time_utils import now_ts


@dataclass(slots=True)
class SyntheticFeatureStream:
    cfg: StreamConfig
    seed: int
    rng: np.random.Generator = field(init=False)
    step: int = field(init=False, default=0)
    regime: int = field(init=False, default=0)
    base: np.ndarray = field(init=False)
    vol: float = field(init=False, default=0.8)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.step = 0
        self.regime = 0
        self.base = self.rng.normal(loc=0.0, scale=0.8, size=self.cfg.feature_dim)
        self.vol = 0.8

    def _maybe_switch_regime(self) -> None:
        if self.rng.random() < self.cfg.regime_switch_probability:
            self.regime += 1
            self.base = self.rng.normal(loc=0.0, scale=1.2, size=self.cfg.feature_dim)
            self.vol = float(self.rng.uniform(0.4, 2.0))

    def _anomaly_burst(self, x: np.ndarray) -> np.ndarray:
        if self.rng.random() < self.cfg.anomaly_probability:
            burst_size = int(self.rng.integers(1, max(2, self.cfg.feature_dim // 3)))
            idx = self.rng.choice(self.cfg.feature_dim, size=burst_size, replace=False)
            x[idx] += self.rng.normal(0.0, self.cfg.jump_scale, size=burst_size)
        return x

    def next(self) -> Observation:
        self._maybe_switch_regime()
        self.base += self.rng.normal(0.0, self.cfg.drift_scale, size=self.cfg.feature_dim)
        seasonal = np.sin((self.step / 20.0) + np.arange(self.cfg.feature_dim) * 0.2)
        noise = self.rng.normal(0.0, self.vol, size=self.cfg.feature_dim)
        x = self.base + 0.35 * seasonal + noise
        x = self._anomaly_burst(x)
        self.step += 1
        return Observation(timestamp=now_ts(), features=x.astype(np.float64), meta={"regime": float(self.regime)})


@dataclass(slots=True)
class SyntheticMarketStream:
    cfg: StreamConfig
    seed: int
    rng: np.random.Generator = field(init=False)
    mid: float = field(init=False, default=100.0)
    vwap: float = field(init=False, default=100.0)
    step: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.mid = 100.0
        self.vwap = 100.0
        self.step = 0

    def next(self) -> Observation:
        drift = self.rng.normal(0.0, self.cfg.drift_scale)
        shock = self.rng.normal(0.0, self.cfg.jump_scale) if self.rng.random() < self.cfg.anomaly_probability else 0.0
        vol_scale = 0.2 + 0.7 * abs(np.sin(self.step / 35.0))
        self.mid += drift + shock * 0.05 + self.rng.normal(0.0, 0.05 * vol_scale)
        spread = 0.01 + abs(self.rng.normal(0.0, 0.004 * vol_scale))

        bid = self.mid - spread / 2.0
        ask = self.mid + spread / 2.0
        bid_vol = float(self.rng.lognormal(mean=4.0, sigma=0.5))
        ask_vol = float(self.rng.lognormal(mean=4.0, sigma=0.5))
        trade_price = float(self.mid + self.rng.normal(0.0, spread * 0.35))
        self.vwap = 0.98 * self.vwap + 0.02 * trade_price

        depth_bid = float(self.rng.lognormal(mean=5.0, sigma=0.3))
        depth_ask = float(self.rng.lognormal(mean=5.0, sigma=0.3))
        snap = OrderBookSnapshot(
            bid_price=float(bid),
            ask_price=float(ask),
            bid_volume=bid_vol,
            ask_volume=ask_vol,
            last_trade_price=trade_price,
            vwap=float(self.vwap),
            depth_bid=depth_bid,
            depth_ask=depth_ask,
        )
        features = extract_market_features(snap)
        self.step += 1
        return Observation(timestamp=now_ts(), features=features, meta={"kind": 1.0})
