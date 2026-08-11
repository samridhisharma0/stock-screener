"""
broker_angel.py
===============
Live NSE feed via Angel One's official SmartAPI SDK (`smartapi-python`).

Auth model
----------
Login with API key + client code + PIN + a TOTP generated from your base32
TOTP secret (the QR/secret you get at smartapi.angelone.in/enable-totp).
That yields a jwt/auth token + feed token used to open SmartWebSocketV2.

SNAP_QUOTE mode gives LTP, volume, last-traded-qty and total buy/sell
quantities (the values the liquidity filter needs) per instrument.

Install:  pip install smartapi-python websocket-client pyotp logzero
Scrip master (all NSE instruments, public JSON):
   https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator, Dict, List
from urllib.request import urlopen

from data_fetcher import DataFetcher, Tick

_SCRIP_MASTER = (
    "https://margincalculator.angelbroking.com/OpenAPI_File/files/OpenAPIScripMaster.json"
)
_NSE_CM = 1  # exchangeType for NSE cash market


def load_nse_equity_tokens(limit: int = 200) -> Dict[str, str]:
    """
    Return {symboltoken: tradingsymbol} for NSE '-EQ' instruments.
    Falls back to a tiny built-in map if the master can't be downloaded.
    """
    try:
        data = json.loads(urlopen(_SCRIP_MASTER, timeout=20).read().decode("utf-8", "ignore"))
        out: Dict[str, str] = {}
        for row in data:
            if row.get("exch_seg") == "NSE" and str(row.get("symbol", "")).endswith("-EQ"):
                out[str(row["token"])] = row["symbol"].replace("-EQ", "")
                if len(out) >= limit:
                    break
        return out or _FALLBACK
    except Exception:
        return dict(list(_FALLBACK.items())[:limit])


# token -> symbol (a few liquid names as an offline fallback)
_FALLBACK = {
    "3045": "SBIN", "1660": "ITC", "3787": "WIPRO", "2475": "ONGC",
    "20374": "COALINDIA", "11630": "NTPC", "14977": "POWERGRID",
    "526": "BPCL", "4717": "GAIL", "3063": "VEDL", "1363": "HINDALCO",
    "11723": "JSWSTEEL", "4668": "BANKBARODA", "10666": "PNB",
    "14299": "PFC", "15355": "RECLTD", "2963": "SAIL", "17400": "NHPC",
    "10794": "CANBK", "1023": "FEDERALBNK",
}


class AngelOneDataFetcher(DataFetcher):
    def __init__(self, api_key, client_code, pin, totp_secret, max_symbols=200):
        if not all([api_key, client_code, pin, totp_secret]):
            raise ValueError(
                "Angel One credentials missing. Set ANGEL_API_KEY, "
                "ANGEL_CLIENT_CODE, ANGEL_PIN, ANGEL_TOTP_SECRET (see .env.example)."
            )
        self.api_key = api_key
        self.client_code = client_code
        self.pin = pin
        self.totp_secret = totp_secret
        self.tokens = load_nse_equity_tokens(max_symbols)
        self._queue: "asyncio.Queue[Tick]" = asyncio.Queue()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._sws = None
        self._running = True

    def _login(self):
        import pyotp
        from SmartApi import SmartConnect
        smart = SmartConnect(api_key=self.api_key)
        otp = pyotp.TOTP(self.totp_secret).now()
        session = smart.generateSession(self.client_code, self.pin, otp)
        auth_token = session["data"]["jwtToken"]
        feed_token = smart.getfeedToken()
        return auth_token, feed_token

    def _on_data(self, wsapp, message) -> None:
        try:
            m = message if isinstance(message, dict) else json.loads(message)
            token = str(m.get("token", "")).strip('"')
            symbol = self.tokens.get(token, token)
            # SmartAPI sends prices in paise (x100). Guard for both.
            def px(v):
                v = float(v or 0)
                return v / 100.0 if v > 10000 else v
            ltp = px(m.get("last_traded_price"))
            if not ltp:
                return
            tick = Tick(
                symbol=symbol,
                ltp=ltp,
                ltq=int(m.get("last_traded_quantity", 0) or 0),
                bid_price=px(m.get("best_5_buy_data", [{}])[0].get("price")) if m.get("best_5_buy_data") else ltp,
                bid_qty=int(m.get("total_buy_quantity", 0) or 0),
                ask_price=px(m.get("best_5_sell_data", [{}])[0].get("price")) if m.get("best_5_sell_data") else ltp,
                ask_qty=int(m.get("total_sell_quantity", 0) or 0),
                cum_volume=int(m.get("volume_trade_for_the_day", 0) or 0),
                ts=time.time(),
            )
            if self._loop:
                self._loop.call_soon_threadsafe(self._queue.put_nowait, tick)
        except Exception as exc:
            print(f"[angel on_data] {exc}")

    def _run_socket(self, auth_token, feed_token) -> None:
        from SmartApi.smartWebSocketV2 import SmartWebSocketV2
        sws = SmartWebSocketV2(auth_token, self.api_key, self.client_code, feed_token)
        self._sws = sws
        token_list = [{"exchangeType": _NSE_CM, "tokens": list(self.tokens.keys())}]

        def on_open(wsapp):
            # mode 3 = SNAP_QUOTE (LTP, volume, LTQ, total buy/sell qty).
            sws.subscribe("stockscreener", 3, token_list)

        sws.on_open = on_open
        sws.on_data = self._on_data
        sws.on_error = lambda ws, e: print(f"[angel error] {e}")
        sws.on_close = lambda ws: print("[angel] socket closed")
        sws.connect()  # blocks; websocket-client auto-reconnects internally

    async def stream(self) -> AsyncIterator[Tick]:
        import threading
        self._loop = asyncio.get_running_loop()
        auth_token, feed_token = self._login()
        threading.Thread(
            target=self._run_socket, args=(auth_token, feed_token), daemon=True
        ).start()
        while self._running:
            yield await self._queue.get()

    async def stop(self) -> None:
        self._running = False
        try:
            if self._sws:
                self._sws.close_connection()
        except Exception:
            pass
