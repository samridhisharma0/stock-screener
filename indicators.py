"""
indicators.py
=============
Vectorised technical-indicator maths on a rolling tick-level buffer.

Everything operates on a per-symbol pandas DataFrame with columns:
    ts (float epoch), ltp (float), ltq (int)
indexed 0..N (chronological). Helper `TickFrame` keeps a bounded rolling
buffer per symbol so main.py never re-allocates.

Indicators implemented
----------------------
- SMMA (Smoothed / Wilder Moving Average) for arbitrary periods (20 & 120).
- ETQ (Exchange Traded Quantity): sum of executed qty over trailing N minutes.
- Average LTP over trailing N minutes.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
#  Core vectorised functions                                                   #
# --------------------------------------------------------------------------- #
def smma(series: pd.Series, period: int) -> pd.Series:
    """
    Smoothed Moving Average (a.k.a. Wilder's RMA).

        SMMA_i = (SMMA_{i-1} * (period - 1) + price_i) / period

    This is mathematically identical to an EWMA with alpha = 1/period and
    `adjust=False`, seeded from the running mean. Fully vectorised.
    """
    if series.empty:
        return series
    return series.ewm(alpha=1.0 / period, adjust=False).mean()


def etq(df: pd.DataFrame, minutes: float, now: Optional[float] = None) -> int:
    """
    Exchange Traded Quantity: total executed volume in the trailing `minutes`.
    Sums `ltq` over all ticks with ts >= now - minutes*60.
    """
    if df.empty:
        return 0
    now = now if now is not None else float(df["ts"].iloc[-1])
    cutoff = now - minutes * 60.0
    mask = df["ts"].to_numpy() >= cutoff
    return int(df.loc[mask, "ltq"].sum())


def average_ltp(df: pd.DataFrame, minutes: float, now: Optional[float] = None) -> float:
    """Trailing average traded price over the last `minutes`."""
    if df.empty:
        return float("nan")
    now = now if now is not None else float(df["ts"].iloc[-1])
    cutoff = now - minutes * 60.0
    window = df.loc[df["ts"].to_numpy() >= cutoff, "ltp"]
    return float(window.mean()) if len(window) else float("nan")


def average_ltq(df: pd.DataFrame, minutes: float, now: Optional[float] = None) -> float:
    """Trailing average of last-traded-quantity over the last `minutes`.

    Used by the ML feature stage to detect 2-min vs 5-min volume surges.
    """
    if df.empty:
        return 0.0
    now = now if now is not None else float(df["ts"].iloc[-1])
    cutoff = now - minutes * 60.0
    window = df.loc[df["ts"].to_numpy() >= cutoff, "ltq"]
    return float(window.mean()) if len(window) else 0.0


# --------------------------------------------------------------------------- #
#  Rolling per-symbol buffer                                                   #
# --------------------------------------------------------------------------- #
class TickFrame:
    """
    Bounded rolling tick store for one symbol. Appends are O(1); `frame()`
    materialises a DataFrame only when indicators are requested.
    """

    __slots__ = ("symbol", "_ts", "_ltp", "_ltq", "maxlen")

    def __init__(self, symbol: str, maxlen: int = 20_000):
        self.symbol = symbol
        self.maxlen = maxlen
        self._ts: Deque[float] = deque(maxlen=maxlen)
        self._ltp: Deque[float] = deque(maxlen=maxlen)
        self._ltq: Deque[int] = deque(maxlen=maxlen)

    def push(self, ts: float, ltp: float, ltq: int) -> None:
        self._ts.append(ts)
        self._ltp.append(ltp)
        self._ltq.append(ltq)

    def __len__(self) -> int:
        return len(self._ts)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            {"ts": self._ts, "ltp": self._ltp, "ltq": self._ltq}
        )

    def compute(self) -> Dict[str, float]:
        """
        Snapshot of every indicator the app needs for this symbol.
        Returns NaN-safe values (0.0 / nan) while the buffer warms up.
        """
        df = self.frame()
        if df.empty:
            return {}

        ltp_series = df["ltp"]
        s20 = smma(ltp_series, 20)
        s120 = smma(ltp_series, 120)

        return {
            "smma20": float(s20.iloc[-1]),
            "smma120": float(s120.iloc[-1]),
            "smma20_prev": float(s20.iloc[-2]) if len(s20) > 1 else float(s20.iloc[-1]),
            "smma120_prev": float(s120.iloc[-2]) if len(s120) > 1 else float(s120.iloc[-1]),
            "etq_5m": etq(df, 5),
            "etq_20m": etq(df, 20),
            "etq_60m": etq(df, 60),
            "avg_ltp_20m": average_ltp(df, 20),
            "avg_ltp_60m": average_ltp(df, 60),
            "avg_ltq_2m": average_ltq(df, 2),
            "avg_ltq_5m": average_ltq(df, 5),
            "ticks": len(df),
        }


def detect_crossover(ind: Dict[str, float]) -> Optional[str]:
    """
    Return 'BUY' when SMMA20 crosses above SMMA120, 'SELL' when it crosses
    below, else None. Uses current + previous SMMA values from `compute()`.
    """
    if not ind or "smma20_prev" not in ind:
        return None
    prev_diff = ind["smma20_prev"] - ind["smma120_prev"]
    cur_diff = ind["smma20"] - ind["smma120"]
    if prev_diff <= 0 < cur_diff:
        return "BUY"
    if prev_diff >= 0 > cur_diff:
        return "SELL"
    return None
