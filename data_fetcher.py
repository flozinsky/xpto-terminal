"""
data_fetcher.py - Handles all market data fetching from Bybit (primary) and Binance (fallback)
"""
import ccxt
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, timezone
import time


# Top Bybit USDT perpetual futures by volume
TOP_BYBIT_SYMBOLS = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT",
    "XRP/USDT:USDT", "DOGE/USDT:USDT", "ADA/USDT:USDT", "AVAX/USDT:USDT",
    "LINK/USDT:USDT", "DOT/USDT:USDT", "MATIC/USDT:USDT", "UNI/USDT:USDT",
    "ATOM/USDT:USDT", "LTC/USDT:USDT", "BCH/USDT:USDT", "FIL/USDT:USDT",
    "NEAR/USDT:USDT", "ARB/USDT:USDT", "OP/USDT:USDT", "INJ/USDT:USDT",
    "SUI/USDT:USDT", "APT/USDT:USDT", "PEPE/USDT:USDT", "WIF/USDT:USDT",
    "TIA/USDT:USDT", "JUP/USDT:USDT", "PYTH/USDT:USDT", "WLD/USDT:USDT",
    "ORDI/USDT:USDT", "SATS/USDT:USDT", "BONK/USDT:USDT", "FTM/USDT:USDT",
    "RUNE/USDT:USDT", "AAVE/USDT:USDT", "CRV/USDT:USDT", "MKR/USDT:USDT",
    "SNX/USDT:USDT", "COMP/USDT:USDT", "LDO/USDT:USDT", "FXS/USDT:USDT",
    "ALGO/USDT:USDT", "ICP/USDT:USDT", "VET/USDT:USDT", "SAND/USDT:USDT",
    "MANA/USDT:USDT", "AXS/USDT:USDT", "FLOW/USDT:USDT", "EGLD/USDT:USDT",
    "GALA/USDT:USDT", "ENS/USDT:USDT",
]

# Display names (strip :USDT suffix for UI)
DISPLAY_SYMBOLS = [s.replace("/USDT:USDT", "USDT") for s in TOP_BYBIT_SYMBOLS]

TIMEFRAMES = {
    "1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m",
    "30m": "30m", "1h": "1h", "2h": "2h", "4h": "4h",
    "6h": "6h", "12h": "12h", "1d": "1d", "3d": "3d", "1w": "1w"
}


def get_exchange(name: str = "bybit"):
    """Initialize exchange (Bybit default, Binance fallback)."""
    try:
        if name == "bybit":
            ex = ccxt.bybit({
                "enableRateLimit": True,
                "options": {"defaultType": "linear"},
            })
        else:
            ex = ccxt.binance({
                "enableRateLimit": True,
                "options": {"defaultType": "future"},
            })
        ex.load_markets()
        return ex
    except Exception as e:
        st.warning(f"Could not connect to {name}: {e}. Trying fallback...")
        return None


@st.cache_data(ttl=30)
def fetch_ohlcv(symbol: str, timeframe: str = "1h", limit: int = 500, exchange_name: str = "bybit") -> pd.DataFrame:
    """Fetch OHLCV data from Bybit (default) or Binance (fallback)."""
    try:
        ex = get_exchange(exchange_name)
        if ex is None:
            fallback = "binance" if exchange_name == "bybit" else "bybit"
            ex = get_exchange(fallback)
        if ex is None:
            return pd.DataFrame()

        # Convert display symbol to exchange format
        raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if not raw:
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)
        df = df.astype(float)
        df.dropna(inplace=True)
        return df

    except Exception as e:
        st.error(f"Data fetch error for {symbol}: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=10)
def fetch_ticker(symbol: str, exchange_name: str = "bybit") -> dict:
    """Fetch real-time ticker data."""
    try:
        ex = get_exchange(exchange_name)
        if ex is None:
            return {}
        ticker = ex.fetch_ticker(symbol)
        return {
            "price": ticker.get("last", 0),
            "change_pct": ticker.get("percentage", 0),
            "volume": ticker.get("quoteVolume", 0),
            "high": ticker.get("high", 0),
            "low": ticker.get("low", 0),
        }
    except Exception:
        return {}


@st.cache_data(ttl=300)
def fetch_top_symbols_by_volume(exchange_name: str = "bybit", top_n: int = 50) -> list:
    """Fetch top N symbols by 24h trading volume."""
    try:
        ex = get_exchange(exchange_name)
        if ex is None:
            return TOP_BYBIT_SYMBOLS[:top_n]

        tickers = ex.fetch_tickers()
        usdt_perps = {}
        for sym, tick in tickers.items():
            if ":USDT" in sym and tick.get("quoteVolume"):
                usdt_perps[sym] = tick["quoteVolume"]

        sorted_syms = sorted(usdt_perps, key=lambda x: usdt_perps[x], reverse=True)
        return sorted_syms[:top_n]
    except Exception:
        return TOP_BYBIT_SYMBOLS[:top_n]


def get_current_session() -> dict:
    """Determine the current trading session based on UTC time."""
    now_utc = datetime.now(timezone.utc)
    hour = now_utc.hour + now_utc.minute / 60

    sessions = {
        "asian":    {"start": 0,    "end": 8,    "color": "rgba(255,200,0,0.08)",   "label": "Asian Session"},
        "london":   {"start": 7,    "end": 16,   "color": "rgba(0,150,255,0.10)",   "label": "London Session"},
        "ny":       {"start": 13.5, "end": 22,   "color": "rgba(0,212,170,0.10)",   "label": "NY/US Session"},
        "overlap":  {"start": 13.5, "end": 16,   "color": "rgba(255,100,100,0.12)", "label": "London/NY Overlap"},
    }

    active = []
    for key, s in sessions.items():
        if s["start"] <= hour < s["end"]:
            active.append(s["label"])

    # Kill zones (ICT specific)
    kill_zones = {
        "London KZ":   (7, 9),
        "NY AM KZ":    (13, 14),
        "NY Lunch KZ": (17, 18),
        "NY PM KZ":    (20, 21),
        "Silver Bullet": (14, 15),
    }
    active_kz = [k for k, (s, e) in kill_zones.items() if s <= hour < e]

    return {
        "time_utc": now_utc.strftime("%H:%M UTC"),
        "active_sessions": active,
        "active_kill_zones": active_kz,
        "hour": hour,
    }


def symbol_to_display(symbol: str) -> str:
    """Convert exchange symbol to display name."""
    return symbol.replace("/USDT:USDT", "USDT").replace("/USDT", "USDT")


def display_to_bybit(display: str) -> str:
    """Convert display name to Bybit perpetual symbol."""
    base = display.replace("USDT", "")
    return f"{base}/USDT:USDT"
