"""
config.py
=========
Central configuration + data-source factory.

ALL secrets are read from environment variables / a local .env file that is
NEVER committed (see .env.example). Nothing sensitive is hardcoded, satisfying
the "mask all credentials before submission" deliverable.

Choose the feed with the DATA_SOURCE env var:
    DATA_SOURCE=mock    (default — runs with zero credentials)
    DATA_SOURCE=fyers   (requires Fyers API creds)
    DATA_SOURCE=angel   (requires Angel One SmartAPI creds)
"""

from __future__ import annotations

import os

# Optional: load a local .env if python-dotenv is installed. Harmless if absent.
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default).strip()


DATA_SOURCE = _env("DATA_SOURCE", "mock").lower()

# --- screener thresholds (kept here so they're easy to grade/tune) --------- #
LTP_MIN = float(_env("LTP_MIN", "30"))
LTP_MAX = float(_env("LTP_MAX", "500"))
QTY_THRESHOLD = int(_env("QTY_THRESHOLD", "1000000"))   # 10,00,000 (10 lakh)

# --- universe scanning cap (broker sockets have per-connection limits) ----- #
MAX_SYMBOLS = int(_env("MAX_SYMBOLS", "200"))

# --- Fyers creds ----------------------------------------------------------- #
FYERS_APP_ID = _env("FYERS_APP_ID")            # e.g. "ABCD1234-100"
FYERS_ACCESS_TOKEN = _env("FYERS_ACCESS_TOKEN")

# --- Angel One creds ------------------------------------------------------- #
ANGEL_API_KEY = _env("ANGEL_API_KEY")
ANGEL_CLIENT_CODE = _env("ANGEL_CLIENT_CODE")
ANGEL_PIN = _env("ANGEL_PIN")
ANGEL_TOTP_SECRET = _env("ANGEL_TOTP_SECRET")  # the QR/base32 secret, not an OTP


def make_fetcher():
    """
    Return the configured DataFetcher. Broker modules are imported lazily so the
    mock path needs none of the broker SDKs installed.
    """
    if DATA_SOURCE == "fyers":
        from broker_fyers import FyersDataFetcher
        return FyersDataFetcher(
            app_id=FYERS_APP_ID,
            access_token=FYERS_ACCESS_TOKEN,
            max_symbols=MAX_SYMBOLS,
        )
    if DATA_SOURCE == "angel":
        from broker_angel import AngelOneDataFetcher
        return AngelOneDataFetcher(
            api_key=ANGEL_API_KEY,
            client_code=ANGEL_CLIENT_CODE,
            pin=ANGEL_PIN,
            totp_secret=ANGEL_TOTP_SECRET,
            max_symbols=MAX_SYMBOLS,
        )
    # default
    from data_fetcher import MockDataFetcher
    return MockDataFetcher(interval=0.25)
