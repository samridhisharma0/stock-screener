"""
data_fetcher.py
================
Modular market-data layer.

Design goal: the rest of the app only depends on the abstract `DataFetcher`
interface (an async stream of `Tick` objects). Swap `MockDataFetcher` for your
own broker implementation (`BrokerDataFetcher`) without touching main.py.

A `Tick` is one snapshot for one symbol:
    symbol, ltp, ltq, bid_price, bid_qty, ask_price, ask_qty, cum_volume, ts
"""

from __future__ import annotations

import abc
import asyncio
import math
import random
import time
from dataclasses import dataclass, asdict
from typing import AsyncIterator, Dict, List


@dataclass
class Tick:
    symbol: str
    ltp: float          # Last traded price
    ltq: int            # Last traded quantity (this print)
    bid_price: float
    bid_qty: int        # Aggregate best-bid quantity
    ask_price: float
    ask_qty: int        # Aggregate best-ask quantity
    cum_volume: int     # Cumulative traded volume for the session
    ts: float           # Unix epoch seconds

    def to_dict(self) -> dict:
        return asdict(self)


class DataFetcher(abc.ABC):
    """Abstract streaming interface. Implement `stream()` for your broker."""

    @abc.abstractmethod
    async def stream(self) -> AsyncIterator[Tick]:
        """Yield Tick objects as they arrive. Should run until `stop()`."""
        raise NotImplementedError
        yield  # pragma: no cover  (makes this an async generator)

    async def stop(self) -> None:
        """Optional cleanup hook."""
        return None


# --------------------------------------------------------------------------- #
#  Mock generator — makes the whole app run with zero external dependencies.   #
# --------------------------------------------------------------------------- #
class _SymbolState:
    """Random-walk price + liquidity model for a single instrument."""

    def __init__(self, symbol: str, price: float, liquid: bool):
        self.symbol = symbol
        self.ltp = price
        self.cum_volume = random.randint(50_000, 500_000)
        self.liquid = liquid          # is this name "supposed" to be liquid
        self.vol = random.uniform(0.0006, 0.0025)  # per-tick volatility
        self.drift = random.uniform(-0.00003, 0.00003)
        # Liquidity flickers so we can exercise enter/exit-filter animations.
        self._liq_phase = random.uniform(0, math.tau)
        self._liq_speed = random.uniform(0.05, 0.25)

    def next(self, now: float) -> Tick:
        # Geometric-ish random walk, clamped to a sane band.
        shock = random.gauss(self.drift, self.vol)
        self.ltp = max(1.0, self.ltp * (1 + shock))

        ltq = random.randint(1, 800)
        self.cum_volume += ltq

        # Liquidity oscillates; "liquid" names spend more time above 1M.
        self._liq_phase += self._liq_speed
        wave = (math.sin(self._liq_phase) + 1) / 2  # 0..1
        base = 1_300_000 if self.liquid else 300_000
        spread_qty = base * (0.4 + 1.4 * wave)
        bid_qty = int(spread_qty * random.uniform(0.7, 1.3))
        ask_qty = int(spread_qty * random.uniform(0.7, 1.3))

        tick_size = 0.05
        spread = tick_size * random.randint(1, 4)
        bid_price = round(self.ltp - spread, 2)
        ask_price = round(self.ltp + spread, 2)

        return Tick(
            symbol=self.symbol,
            ltp=round(self.ltp, 2),
            ltq=ltq,
            bid_price=bid_price,
            bid_qty=bid_qty,
            ask_price=ask_price,
            ask_qty=ask_qty,
            cum_volume=self.cum_volume,
            ts=now,
        )


# A small NSE-flavoured universe. Extend freely.
_UNIVERSE = [
    ("RELIANCE", 480), ("TCS", 410), ("INFY", 190), ("HDFCBANK", 165),
    ("ICICIBANK", 120), ("SBIN", 78), ("ITC", 45), ("AXISBANK", 110),
    ("WIPRO", 62), ("ONGC", 39), ("COALINDIA", 44), ("NTPC", 41),
    ("POWERGRID", 33), ("TATASTEEL", 15), ("BPCL", 34), ("IOC", 16),
    ("GAIL", 22), ("VEDL", 48), ("HINDALCO", 68), ("JSWSTEEL", 90),
    ("PNB", 12), ("BANKBARODA", 27), ("YESBANK", 22), ("IDEA", 8),
    ("ZOMATO", 28), ("PAYTM", 47), ("NHPC", 8), ("SAIL", 13),
    ("CANBK", 10), ("FEDERALBNK", 15), ("RECLTD", 49), ("PFC", 43),
]


class MockDataFetcher(DataFetcher):
    """
    Emits a batch of ticks every `interval` seconds. High tick rate on purpose
    so the UI throttling / animation paths get exercised.
    """

    def __init__(self, interval: float = 0.25, symbols: List[tuple] | None = None):
        self.interval = interval
        self._running = True
        syms = symbols or _UNIVERSE
        self._state: Dict[str, _SymbolState] = {}
        for i, (sym, px) in enumerate(syms):
            # ~55% of names are "liquid" enough to flirt with the 1M filter.
            self._state[sym] = _SymbolState(sym, float(px), liquid=(i % 20) < 11)

    async def stream(self) -> AsyncIterator[Tick]:
        while self._running:
            now = time.time()
            # Only a random subset updates each cycle (real feeds are sparse).
            for st in self._state.values():
                if random.random() < 0.8:
                    yield st.next(now)
            await asyncio.sleep(self.interval)

    async def stop(self) -> None:
        self._running = False


# --------------------------------------------------------------------------- #
#  Broker stub — this is the only file you edit to go live.                    #
# --------------------------------------------------------------------------- #
class BrokerDataFetcher(DataFetcher):
    """
    Skeleton for a real broker websocket (Zerodha Kite, Fyers, Dhan, etc.).

    Fill in `stream()`:
      1. Open the broker websocket / subscribe to your token list.
      2. On each broker message, map its fields onto a `Tick(...)`.
      3. `yield` that Tick.
    The rest of the application is agnostic to the source.
    """

    def __init__(self, api_key: str, access_token: str, tokens: list[int]):
        self.api_key = api_key
        self.access_token = access_token
        self.tokens = tokens
        self._running = True

    async def stream(self) -> AsyncIterator[Tick]:
        raise NotImplementedError(
            "Plug your broker websocket in here and yield Tick(...) objects. "
            "See MockDataFetcher for the expected field mapping."
        )
        yield  # pragma: no cover

    async def stop(self) -> None:
        self._running = False
