"""
scanner.py - Best Trades Scanner using ICT/SMC confluence scoring
"""
import pandas as pd
import numpy as np
import streamlit as st
from concurrent.futures import ThreadPoolExecutor, as_completed
from data_fetcher import fetch_ohlcv, fetch_ticker, TOP_BYBIT_SYMBOLS, symbol_to_display
from smc_indicators import get_ict_score, add_atr
import time


def _scan_single(symbol: str, timeframe: str = "1h", exchange: str = "bybit") -> dict | None:
    """Scan a single symbol and return its ICT score + trade setup."""
    try:
        df = fetch_ohlcv(symbol, timeframe=timeframe, limit=200, exchange_name=exchange)
        if df is None or len(df) < 50:
            return None

        ticker = fetch_ticker(symbol, exchange_name=exchange)
        score_data = get_ict_score(df)

        if score_data["score"] < 30:
            return None

        last = df.iloc[-1]
        direction = score_data["direction"]
        atr = df["atr"].iloc[-1] if "atr" in df.columns else last["close"] * 0.005

        entry = last["close"]
        if direction == "LONG":
            sl = entry - 1.5 * atr
            tp1 = entry + 2 * atr
            tp2 = entry + 4 * atr
        elif direction == "SHORT":
            sl = entry + 1.5 * atr
            tp1 = entry - 2 * atr
            tp2 = entry - 4 * atr
        else:
            sl = entry * 0.98
            tp1 = entry * 1.02
            tp2 = entry * 1.04

        rr = abs(tp1 - entry) / max(abs(entry - sl), 0.0001)

        return {
            "symbol": symbol_to_display(symbol),
            "raw_symbol": symbol,
            "direction": direction,
            "score": score_data["score"],
            "confidence": f"{score_data['score']}%",
            "entry": round(entry, 6),
            "sl": round(sl, 6),
            "tp1": round(tp1, 6),
            "tp2": round(tp2, 6),
            "rr": round(rr, 2),
            "change_24h": ticker.get("change_pct", 0),
            "volume": ticker.get("volume", 0),
            "reasons": score_data["reasons"],
            "price": ticker.get("price", entry),
        }
    except Exception as e:
        return None


@st.cache_data(ttl=120)
def run_scanner(symbols: list = None, timeframe: str = "1h", exchange: str = "bybit", max_symbols: int = 50) -> pd.DataFrame:
    """
    Scan top Bybit perpetuals for best ICT trade setups.
    Returns ranked DataFrame of top opportunities.
    """
    if symbols is None:
        symbols = TOP_BYBIT_SYMBOLS[:max_symbols]

    results = []

    # Use threading for faster scanning
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(_scan_single, sym, timeframe, exchange): sym for sym in symbols}
        for future in as_completed(futures):
            result = future.result()
            if result is not None:
                results.append(result)

    if not results:
        return pd.DataFrame()

    df_results = pd.DataFrame(results)
    df_results = df_results.sort_values("score", ascending=False).reset_index(drop=True)
    df_results.index += 1  # 1-indexed ranking

    return df_results


def format_scanner_results(df: pd.DataFrame) -> pd.DataFrame:
    """Format scanner results for display."""
    if df.empty:
        return df

    display = df[[
        "symbol", "direction", "confidence", "entry",
        "sl", "tp1", "tp2", "rr", "change_24h"
    ]].copy()

    display.columns = [
        "Symbol", "Direction", "Confidence", "Entry",
        "Stop Loss", "TP1", "TP2", "R:R", "24h Change"
    ]

    display["Direction"] = display["Direction"].apply(
        lambda x: f"🟢 {x}" if x == "LONG" else (f"🔴 {x}" if x == "SHORT" else f"⚪ {x}")
    )
    display["24h Change"] = display["24h Change"].apply(
        lambda x: f"+{x:.2f}%" if x > 0 else f"{x:.2f}%"
    )

    return display
