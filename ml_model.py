"""
ml_model.py
===========
Trade-quality classifier for SMMA crossovers.

Pipeline
--------
1. FEATURE ENGINEERING  (`build_features`)
   From an indicator snapshot at the moment of a crossover, derive:
     - ltq_surge     : avg LTQ(2m) / avg LTQ(5m)   -> volume-surge detector
     - price_mom     : (ltp - avgLTP20m) / avgLTP20m
     - etq_accel     : short-window ETQ rate vs long-window ETQ rate
     - smma_gap      : (smma20 - smma120) / smma120
     - is_buy        : 1 for BUY crossover, 0 for SELL

2. LABELLING / TRADE SIMULATION  (`_simulate_training_data`)
   Generate synthetic random-walk paths, take every crossover, "trade" it
   until the reverse crossover, and label PnL>0 as a profitable (=1) trade.
   This gives an out-of-the-box trained model with no external dataset.

3. INFERENCE  (`TradePredictor.predict`)
   On a live crossover, output Action / Confidence / human Reasoning.

Swap `GradientBoostingClassifier` for `xgboost.XGBClassifier` if installed —
the feature/label contract is unchanged.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:                       # optional persistence
    import joblib
except Exception:          # pragma: no cover
    joblib = None

from sklearn.ensemble import GradientBoostingClassifier

from indicators import smma, etq, average_ltp, average_ltq, detect_crossover

FEATURES = ["ltq_surge", "price_mom", "etq_accel", "smma_gap", "is_buy"]
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "trade_model.joblib")


@dataclass
class Prediction:
    action: str          # "ACCEPT" | "REJECT"
    probability: float   # 0..1 confidence in a profitable trade
    reasoning: str
    features: Dict[str, float]

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "probability": round(self.probability, 4),
            "confidence_pct": round(self.probability * 100, 1),
            "reasoning": self.reasoning,
            "features": {k: round(v, 4) for k, v in self.features.items()},
        }


# --------------------------------------------------------------------------- #
#  Feature engineering                                                          #
# --------------------------------------------------------------------------- #
def build_features(ind: Dict[str, float], ltp: float, side: str) -> Dict[str, float]:
    """Turn an indicator snapshot at a crossover into the model's feature dict."""
    avg2 = ind.get("avg_ltq_2m", 0.0) or 0.0
    avg5 = ind.get("avg_ltq_5m", 0.0) or 1e-9
    ltq_surge = avg2 / avg5 if avg5 else 1.0

    avg20 = ind.get("avg_ltp_20m", ltp) or ltp
    price_mom = (ltp - avg20) / avg20 if avg20 else 0.0

    etq5 = ind.get("etq_5m", 0) or 0
    etq20 = ind.get("etq_20m", 0) or 1e-9
    # 5-min rate vs the average 5-min-equivalent rate implied by the 20-min sum.
    etq_accel = (etq5) / (etq20 / 4.0) if etq20 else 1.0

    s120 = ind.get("smma120", ltp) or ltp
    smma_gap = (ind.get("smma20", ltp) - s120) / s120 if s120 else 0.0

    return {
        "ltq_surge": float(ltq_surge),
        "price_mom": float(price_mom),
        "etq_accel": float(etq_accel),
        "smma_gap": float(smma_gap),
        "is_buy": 1.0 if side == "BUY" else 0.0,
    }


def _human_reasoning(action: str, side: str, f: Dict[str, float], prob: float) -> str:
    """Build the '85% — Accepted: ...' style explanation from top drivers."""
    bits: List[str] = []
    surge_pct = (f["ltq_surge"] - 1.0) * 100.0
    if abs(surge_pct) >= 25:
        word = "surge" if surge_pct > 0 else "drop"
        bits.append(f"{abs(surge_pct):.0f}% {word} in 2-min LTQ")
    if abs(f["price_mom"]) >= 0.002:
        d = "up" if f["price_mom"] > 0 else "down"
        bits.append(f"price momentum {d} {abs(f['price_mom'])*100:.1f}% vs 20-min avg")
    if abs(f["etq_accel"] - 1.0) >= 0.3:
        d = "accelerating" if f["etq_accel"] > 1 else "fading"
        bits.append(f"ETQ {d} ({f['etq_accel']:.1f}x baseline)")
    if not bits:
        bits.append("weak/neutral confirming signals")

    verb = "validated by" if action == "ACCEPT" else "not confirmed —"
    return f"{action.title()}: {side} signal {verb} " + ", ".join(bits) + "."


# --------------------------------------------------------------------------- #
#  Synthetic trade simulation for training labels                              #
# --------------------------------------------------------------------------- #
def _simulate_training_data(n_paths: int = 220, path_len: int = 2600) -> pd.DataFrame:
    """
    Create synthetic tick paths, walk every SMMA crossover to its reverse
    crossover, compute PnL, and emit (features, label) rows.
    """
    rows: List[Dict[str, float]] = []
    rng = np.random.default_rng(7)

    for _ in range(n_paths):
        price = rng.uniform(30, 500)
        vol = rng.uniform(0.0006, 0.003)
        drift = rng.uniform(-4e-5, 4e-5)
        # A latent "regime" makes some paths genuinely trend (profitable) and
        # others chop (unprofitable) so the labels carry real signal.
        regime = rng.uniform(-1, 1)

        ts = np.arange(path_len, dtype=float) * 1.0   # 1s spacing
        shocks = rng.normal(drift + regime * 6e-5, vol, path_len)
        ltp = price * np.exp(np.cumsum(shocks))
        ltq = rng.integers(1, 800, path_len).astype(float)
        # Inject volume bursts correlated with regime strength near crossovers.
        burst = rng.random(path_len) < 0.04
        ltq[burst] *= rng.uniform(2, 6)

        df = pd.DataFrame({"ts": ts, "ltp": ltp, "ltq": ltq})
        s20 = smma(df["ltp"], 20).to_numpy()
        s120 = smma(df["ltp"], 120).to_numpy()
        diff = s20 - s120

        open_side: Optional[str] = None
        open_i = 0
        for i in range(130, path_len):
            crossed_up = diff[i - 1] <= 0 < diff[i]
            crossed_dn = diff[i - 1] >= 0 > diff[i]
            if open_side is None and (crossed_up or crossed_dn):
                open_side, open_i = ("BUY" if crossed_up else "SELL"), i
            elif open_side is not None and (crossed_up or crossed_dn):
                # Reverse crossover -> exit and label.
                entry, exit_ = ltp[open_i], ltp[i]
                pnl = (exit_ - entry) if open_side == "BUY" else (entry - exit_)
                sub = df.iloc[: open_i + 1]
                ind = {
                    "avg_ltq_2m": average_ltq(sub, 2, now=ts[open_i]),
                    "avg_ltq_5m": average_ltq(sub, 5, now=ts[open_i]),
                    "avg_ltp_20m": average_ltp(sub, 20, now=ts[open_i]),
                    "etq_5m": etq(sub, 5, now=ts[open_i]),
                    "etq_20m": etq(sub, 20, now=ts[open_i]),
                    "smma20": s20[open_i],
                    "smma120": s120[open_i],
                }
                feat = build_features(ind, float(entry), open_side)
                feat["label"] = 1 if pnl > 0 else 0
                rows.append(feat)
                open_side, open_i = ("BUY" if crossed_up else "SELL"), i

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
#  Predictor                                                                    #
# --------------------------------------------------------------------------- #
class TradePredictor:
    def __init__(self, accept_threshold: float = 0.5):
        self.accept_threshold = accept_threshold
        self.model: Optional[GradientBoostingClassifier] = None

    def load_or_train(self) -> "TradePredictor":
        if joblib and os.path.exists(_MODEL_PATH):
            try:
                self.model = joblib.load(_MODEL_PATH)
                return self
            except Exception:
                pass
        self.train()
        return self

    def train(self) -> Dict[str, float]:
        data = _simulate_training_data()
        X, y = data[FEATURES], data["label"]
        model = GradientBoostingClassifier(
            n_estimators=180, max_depth=3, learning_rate=0.06, subsample=0.9
        )
        model.fit(X, y)
        self.model = model
        if joblib:
            try:
                joblib.dump(model, _MODEL_PATH)
            except Exception:
                pass
        return {
            "train_rows": int(len(data)),
            "positive_rate": float(y.mean()),
            "train_accuracy": float(model.score(X, y)),
        }

    def predict(self, ind: Dict[str, float], ltp: float, side: str) -> Prediction:
        feats = build_features(ind, ltp, side)
        if self.model is None:
            self.load_or_train()
        x = pd.DataFrame([[feats[k] for k in FEATURES]], columns=FEATURES)
        prob = float(self.model.predict_proba(x)[0, 1])
        action = "ACCEPT" if prob >= self.accept_threshold else "REJECT"
        return Prediction(
            action=action,
            probability=prob,
            reasoning=_human_reasoning(action, side, feats, prob),
            features=feats,
        )


if __name__ == "__main__":  # quick self-test / (re)train
    p = TradePredictor()
    print("Training metrics:", p.train())
    demo_ind = {
        "avg_ltq_2m": 900, "avg_ltq_5m": 300, "avg_ltp_20m": 100,
        "etq_5m": 40000, "etq_20m": 90000, "smma20": 101, "smma120": 100,
    }
    print(p.predict(demo_ind, ltp=102, side="BUY").to_dict())
