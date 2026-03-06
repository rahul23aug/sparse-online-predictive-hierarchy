from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sph_system.types import FloatArray


@dataclass(slots=True)
class OrderBookSnapshot:
    bid_price: float
    ask_price: float
    bid_volume: float
    ask_volume: float
    last_trade_price: float
    vwap: float
    depth_bid: float
    depth_ask: float


def extract_market_features(snapshot: OrderBookSnapshot) -> FloatArray:
    spread = snapshot.ask_price - snapshot.bid_price
    mid = 0.5 * (snapshot.ask_price + snapshot.bid_price)
    imbalance = (snapshot.bid_volume - snapshot.ask_volume) / max(
        1e-6, snapshot.bid_volume + snapshot.ask_volume
    )
    vwap_distance = (snapshot.last_trade_price - snapshot.vwap) / max(1e-6, snapshot.vwap)
    depth_ratio = (snapshot.depth_bid - snapshot.depth_ask) / max(
        1e-6, snapshot.depth_bid + snapshot.depth_ask
    )
    return np.array(
        [
            snapshot.bid_price,
            snapshot.ask_price,
            spread,
            mid,
            snapshot.last_trade_price,
            snapshot.vwap,
            imbalance,
            vwap_distance,
            snapshot.bid_volume,
            snapshot.ask_volume,
            snapshot.depth_bid,
            snapshot.depth_ask,
            depth_ratio,
        ],
        dtype=np.float64,
    )
