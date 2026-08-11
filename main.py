"""
main.py
=======
FastAPI application tying everything together.

Responsibilities
----------------
- Consume the (mock or broker) tick stream.
- Maintain a rolling TickFrame per symbol and recompute indicators.
- Run the liquidity screener (30<=LTP<=500, bid&ask qty > 1,000,000).
- Detect SMMA(20)/SMMA(120) crossovers and score them with the ML model.
- Broadcast throttled state snapshots + crossover events to all WS clients.
- Serve the built React frontend so the packaged .exe is fully self-contained.

Run (dev):   uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from typing import Deque, Dict, List, Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from data_fetcher import DataFetcher, MockDataFetcher, Tick
from indicators import TickFrame, detect_crossover
from ml_model import TradePredictor
import config

# ----------------------------- configuration ------------------------------- #
LTP_MIN, LTP_MAX = config.LTP_MIN, config.LTP_MAX
QTY_THRESHOLD = config.QTY_THRESHOLD  # 10,00,000 (10 lakh) by default
BROADCAST_HZ = 5                      # server push rate; UI throttles to 60fps
CROSSOVER_COOLDOWN_S = 20             # per-symbol de-dupe window

app = FastAPI(title="AI Stock Screener API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# --------------------------- connection manager ---------------------------- #
class ConnectionManager:
    def __init__(self) -> None:
        self.active: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, payload: dict) -> None:
        if not self.active:
            return
        msg = json.dumps(payload, default=str)
        dead: List[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


# ------------------------------- app state --------------------------------- #
class Engine:
    def __init__(self, fetcher: DataFetcher) -> None:
        self.fetcher = fetcher
        self.manager = ConnectionManager()
        self.predictor = TradePredictor().load_or_train()
        self.frames: Dict[str, TickFrame] = {}
        self.latest: Dict[str, Tick] = {}
        self.indicators: Dict[str, dict] = {}
        self.last_cross: Dict[str, float] = {}          # symbol -> ts of last signal
        self.pnl_history: Dict[str, Deque[dict]] = {}   # per-symbol simulated trades
        self.open_trade: Dict[str, dict] = {}           # symbol -> open sim trade
        self.crossovers: Deque[dict] = deque(maxlen=100)
        self._task: asyncio.Task | None = None

    # ---- per-tick processing -------------------------------------------- #
    def _ingest(self, t: Tick) -> None:
        frame = self.frames.get(t.symbol)
        if frame is None:
            frame = self.frames[t.symbol] = TickFrame(t.symbol)
            self.pnl_history[t.symbol] = deque(maxlen=50)
        frame.push(t.ts, t.ltp, t.ltq)
        self.latest[t.symbol] = t
        ind = frame.compute()
        self.indicators[t.symbol] = ind

        # --- crossover detection + ML scoring --- #
        side = detect_crossover(ind)
        now = t.ts
        if side and (now - self.last_cross.get(t.symbol, 0) > CROSSOVER_COOLDOWN_S):
            self.last_cross[t.symbol] = now
            self._simulate_trade(t.symbol, side, t.ltp, now)
            pred = self.predictor.predict(ind, t.ltp, side)
            event = {
                "symbol": t.symbol, "side": side, "ltp": t.ltp,
                "ts": now, **pred.to_dict(),
            }
            self.crossovers.appendleft(event)

    def _simulate_trade(self, symbol: str, side: str, price: float, now: float) -> None:
        """Close any open sim-trade on reverse crossover, then open a new one."""
        open_t = self.open_trade.get(symbol)
        if open_t is not None:
            pnl = (price - open_t["entry"]) if open_t["side"] == "BUY" \
                else (open_t["entry"] - price)
            self.pnl_history[symbol].appendleft({
                "side": open_t["side"], "entry": open_t["entry"], "exit": price,
                "pnl": round(pnl, 2), "opened": open_t["ts"], "closed": now,
                "win": pnl > 0,
            })
        self.open_trade[symbol] = {"side": side, "entry": price, "ts": now}

    # ---- screener -------------------------------------------------------- #
    def screened_rows(self) -> List[dict]:
        rows = []
        for sym, t in self.latest.items():
            passes = (
                LTP_MIN <= t.ltp <= LTP_MAX
                and t.bid_qty > QTY_THRESHOLD
                and t.ask_qty > QTY_THRESHOLD
            )
            if not passes:
                continue
            ind = self.indicators.get(sym, {})
            hist = list(self.pnl_history.get(sym, []))
            wins = sum(1 for h in hist if h["win"])
            rows.append({
                "symbol": sym,
                "ltp": t.ltp, "ltq": t.ltq,
                "bid_price": t.bid_price, "bid_qty": t.bid_qty,
                "ask_price": t.ask_price, "ask_qty": t.ask_qty,
                "cum_volume": t.cum_volume, "ts": t.ts,
                "smma20": ind.get("smma20"), "smma120": ind.get("smma120"),
                "etq_5m": ind.get("etq_5m"), "etq_20m": ind.get("etq_20m"),
                "etq_60m": ind.get("etq_60m"),
                "avg_ltp_20m": ind.get("avg_ltp_20m"),
                "avg_ltp_60m": ind.get("avg_ltp_60m"),
                "trades": len(hist), "wins": wins,
            })
        rows.sort(key=lambda r: r["symbol"])
        return rows

    # ---- background loops ------------------------------------------------ #
    async def run(self) -> None:
        consumer = asyncio.create_task(self._consume())
        broadcaster = asyncio.create_task(self._broadcast_loop())
        await asyncio.gather(consumer, broadcaster)

    async def _consume(self) -> None:
        async for tick in self.fetcher.stream():
            try:
                self._ingest(tick)
            except Exception as exc:  # never let one bad tick kill the stream
                print(f"[ingest error] {tick.symbol}: {exc}")

    async def _broadcast_loop(self) -> None:
        interval = 1.0 / BROADCAST_HZ
        while True:
            await asyncio.sleep(interval)
            payload = {
                "type": "snapshot",
                "ts": time.time(),
                "rows": self.screened_rows(),
                "crossovers": list(self.crossovers)[:12],
            }
            await self.manager.broadcast(payload)


engine = Engine(config.make_fetcher())


# ------------------------------- lifecycle --------------------------------- #
@app.on_event("startup")
async def _startup() -> None:
    engine._task = asyncio.create_task(engine.run())


@app.on_event("shutdown")
async def _shutdown() -> None:
    await engine.fetcher.stop()
    if engine._task:
        engine._task.cancel()


# --------------------------------- routes ---------------------------------- #
@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "symbols": len(engine.frames),
            "clients": len(engine.manager.active)}


@app.get("/api/stock/{symbol}")
async def stock_detail(symbol: str) -> JSONResponse:
    symbol = symbol.upper()
    frame = engine.frames.get(symbol)
    if frame is None:
        return JSONResponse({"error": "unknown symbol"}, status_code=404)
    df = frame.frame().tail(240)  # last ~1 min of ticks for the chart
    from indicators import smma
    series = df["ltp"]
    chart = [
        {"ts": float(r.ts), "ltp": float(r.ltp),
         "smma20": float(v20), "smma120": float(v120)}
        for r, v20, v120 in zip(
            df.itertuples(index=False),
            smma(series, 20).to_numpy(),
            smma(series, 120).to_numpy(),
        )
    ]
    return JSONResponse({
        "symbol": symbol,
        "indicators": engine.indicators.get(symbol, {}),
        "chart": chart,
        "pnl_history": list(engine.pnl_history.get(symbol, [])),
        "open_trade": engine.open_trade.get(symbol),
    })


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await engine.manager.connect(ws)
    try:
        # Immediately push a snapshot so a reconnecting client isn't blank.
        await ws.send_text(json.dumps({
            "type": "snapshot", "ts": time.time(),
            "rows": engine.screened_rows(),
            "crossovers": list(engine.crossovers)[:12],
        }, default=str))
        while True:
            await ws.receive_text()   # keep-alive / ignore client pings
    except WebSocketDisconnect:
        engine.manager.disconnect(ws)
    except Exception:
        engine.manager.disconnect(ws)


# ---- serve the built frontend (used by the .exe) -------------------------- #
def _static_dir() -> str:
    # When frozen by PyInstaller, bundled data lives under sys._MEIPASS.
    base = getattr(sys, "_MEIPASS", os.path.dirname(__file__))
    return os.path.join(base, "static")


_FRONTEND_DIST = _static_dir()
if os.path.isdir(_FRONTEND_DIST):
    app.mount("/", StaticFiles(directory=_FRONTEND_DIST, html=True), name="static")


if __name__ == "__main__":
    import sys
    import threading
    import webbrowser

    import uvicorn

    HOST, PORT = "127.0.0.1", 8000
    # Open the dashboard in the default browser once the server is up.
    threading.Timer(1.5, lambda: webbrowser.open(f"http://{HOST}:{PORT}")).start()
    uvicorn.run(app, host=HOST, port=PORT)
