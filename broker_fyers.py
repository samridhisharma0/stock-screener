"""
broker_fyers.py
===============
Live NSE feed via the official Fyers API v3 SDK (`fyers-apiv3`).

Auth model
----------
Fyers uses an OAuth flow to mint a daily `access_token`. You generate it once
per day (a tiny helper is included as `generate_access_token`) and pass it via
the FYERS_ACCESS_TOKEN env var. The SDK then wants the token as "APPID:token".

This adapter bridges the SDK's *threaded* callback socket onto the app's
`async` Tick stream via a thread-safe asyncio queue.

Install:  pip install fyers-apiv3
Docs:     https://myapi.fyers.in/docsv3
Symbol master (all NSE equities, public):
          https://public.fyers.in/sym_details/NSE_CM.csv
"""

from __future__ import annotations

import asyncio
import csv
import io
import time
from typing import AsyncIterator, Dict, List
from urllib.request import urlopen

from data_fetcher import DataFetcher, Tick

_SYM_MASTER_URL = "https://public.fyers.in/sym_details/NSE_CM.csv"


def load_nse_equity_symbols(limit: int = 200) -> List[str]:
    """
    Download the Fyers NSE cash-market master and return up to `limit`
    equity ('-EQ') symbols in 'NSE:SYMBOL-EQ' form. Falls back to a small
    built-in list if the download fails (offline / rate-limited).
    """
    try:
        raw = urlopen(_SYM_MASTER_URL, timeout=15).read().decode("utf-8", "ignore")
        syms: List[str] = []
        for row in csv.reader(io.StringIO(raw)):
            # Column layout: the Fyers ticker (e.g. 'NSE:SBIN-EQ') appears in the
            # row; we pick fields ending in '-EQ'. Layout is defensive-parsed.
            for cell in row:
                if isinstance(cell, str) and cell.startswith("NSE:") and cell.endswith("-EQ"):
                    syms.append(cell)
                    break
        # De-dup, keep order.
        seen, out = set(), []
        for s in syms:
            if s not in seen:
                seen.add(s); out.append(s)
        return out[:limit] if out else _FALLBACK
    except Exception:
        return _FALLBACK[:limit]


_FALLBACK = [
    "NSE:SBIN-EQ", "NSE:ITC-EQ", "NSE:WIPRO-EQ", "NSE:ONGC-EQ", "NSE:COALINDIA-EQ",
    "NSE:NTPC-EQ", "NSE:POWERGRID-EQ", "NSE:BPCL-EQ", "NSE:GAIL-EQ", "NSE:VEDL-EQ",
    "NSE:HINDALCO-EQ", "NSE:JSWSTEEL-EQ", "NSE:BANKBARODA-EQ", "NSE:PNB-EQ",
    "NSE:PFC-EQ", "NSE:RECLTD-EQ", "NSE:SAIL-EQ", "NSE:NHPC-EQ", "NSE:CANBK-EQ",
    "NSE:FEDERALBNK-EQ",
]


class FyersDataFetcher(DataFetcher):
    def __init__(self, app_id: str, access_token: str, max_symbols: int = 200):
        if not app_id or not access_token:
            raise ValueError(
                "Fyers credentials missing. Set FYERS_APP_ID and "
                "FYERS_ACCESS_TOKEN (see README / .env.example)."
            )
        # SDK wants "APPID:accesstoken".
        self._token = f"{app_id}:{access_token}" if ":" not in access_token else access_token
        self.symbols = load_nse_equity_symbols(max_symbols)
        self._queue: "asyncio.Queue[Tick]" = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sock = None
        self._running = True
        # remember last-seen fields per symbol (depth & symbol updates arrive separately)
        self._cache: Dict[str, dict] = {}

    # ---- SDK callbacks (run on the SDK's own thread) -------------------- #
    def _on_message(self, msg) -> None:
        try:
            items = msg if isinstance(msg, list) else [msg]
            for m in items:
                if not isinstance(m, dict):
                    continue
                sym = m.get("symbol") or m.get("s")
                if not sym:
                    continue
                c = self._cache.setdefault(sym, {})
                c.update(m)  # merge symbol-update + depth-update fields

                ltp = c.get("ltp") or c.get("lp")
                if ltp is None:
                    continue
                # Best bid/ask + aggregate quantities from the depth payload.
                bids = c.get("bids") or c.get("bid") or []
                asks = c.get("asks") or c.get("ask") or []
                bid_price = (bids[0].get("price") if bids else c.get("bid_price")) or ltp
                ask_price = (asks[0].get("price") if asks else c.get("ask_price")) or ltp
                bid_qty = c.get("tot_buy_qty") or c.get("total_buy_quantity") \
                    or sum(b.get("volume", b.get("qty", 0)) for b in bids)
                ask_qty = c.get("tot_sell_qty") or c.get("total_sell_quantity") \
                    or sum(a.get("volume", a.get("qty", 0)) for a in asks)

                tick = Tick(
                    symbol=sym.split(":")[-1].replace("-EQ", ""),
                    ltp=float(ltp),
                    ltq=int(c.get("last_traded_qty", c.get("ltq", 0)) or 0),
                    bid_price=float(bid_price), bid_qty=int(bid_qty or 0),
                    ask_price=float(ask_price), ask_qty=int(ask_qty or 0),
                    cum_volume=int(c.get("vol_traded_today", c.get("volume", 0)) or 0),
                    ts=time.time(),
                )
                if self._loop:
                    self._loop.call_soon_threadsafe(self._queue.put_nowait, tick)
        except Exception as exc:
            print(f"[fyers on_message] {exc}")

    def _on_connect(self) -> None:
        # Subscribe to depth (order book incl. LTP/volume for equities).
        try:
            self._sock.subscribe(symbols=self.symbols, data_type="DepthUpdate")
            self._sock.subscribe(symbols=self.symbols, data_type="SymbolUpdate")
            self._sock.keep_running()
        except Exception as exc:
            print(f"[fyers on_connect] {exc}")

    def _on_error(self, msg) -> None:
        print(f"[fyers error] {msg}")

    def _run_socket(self) -> None:
        from fyers_apiv3.FyersWebsocket import data_ws
        self._sock = data_ws.FyersDataSocket(
            access_token=self._token,
            log_path="",
            litemode=False,
            write_to_file=False,
            reconnect=True,               # SDK handles reconnection/backoff
            on_connect=self._on_connect,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=lambda m: print("[fyers] socket closed"),
        )
        self._sock.connect()             # blocks this worker thread

    async def stream(self) -> AsyncIterator[Tick]:
        import threading
        self._loop = asyncio.get_running_loop()
        threading.Thread(target=self._run_socket, daemon=True).start()
        while self._running:
            tick = await self._queue.get()
            yield tick

    async def stop(self) -> None:
        self._running = False
        try:
            if self._sock:
                self._sock.close_connection()
        except Exception:
            pass


def generate_access_token(app_id: str, secret_id: str, redirect_uri: str, auth_code: str) -> str:
    """
    One-time helper to mint the daily access token from an auth code.
    Run interactively, then export the printed token as FYERS_ACCESS_TOKEN.
    """
    from fyers_apiv3 import fyersModel
    session = fyersModel.SessionModel(
        client_id=app_id, secret_key=secret_id, redirect_uri=redirect_uri,
        response_type="code", grant_type="authorization_code",
    )
    session.set_token(auth_code)
    resp = session.generate_token()
    return resp["access_token"]
