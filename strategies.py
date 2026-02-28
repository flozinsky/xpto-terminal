"""
strategies.py - ICT/SMC trading strategies with entry/exit signal generation
"""
import pandas as pd
import numpy as np
from smc_indicators import compute_all_smc, add_atr
from datetime import timezone


STRATEGIES = {
    "london_liq_grab": {
        "name": "🇬🇧 London Liquidity Grab + Reversal",
        "description": "Captures the London session liquidity sweep above/below Asian range, then trades the reversal into NY session.",
        "session": "London (07:00–09:00 UTC)",
        "timeframe": "15m",
        "entry_rules": [
            "1. Identify Asian session range (00:00–07:00 UTC high/low)",
            "2. Wait for London open (07:00–08:00 UTC) to sweep above/below Asian range",
            "3. Confirm CHoCH on 5m or 15m chart after sweep",
            "4. Look for OB or FVG in direction of reversal",
            "5. Enter on retest of OB/FVG after CHoCH",
        ],
        "exit_rules": [
            "SL: 1 ATR beyond the swept level",
            "TP1: 50% of Asian range (0.5 RR minimum)",
            "TP2: Opposite side of Asian range",
            "Trail stop after TP1 hit",
        ],
    },
    "ny_silver_bullet": {
        "name": "🥈 NY Silver Bullet",
        "description": "ICT's signature strategy: enter during the NY Silver Bullet window (14:00–15:00 UTC) on FVG fills.",
        "session": "NY Session 14:00–15:00 UTC",
        "timeframe": "1m / 5m",
        "entry_rules": [
            "1. Only trade 14:00–15:00 UTC (Silver Bullet window)",
            "2. Identify a FVG that forms within this window on 1m chart",
            "3. Price must be in correct premium/discount zone",
            "4. Confirm with 5m market structure direction",
            "5. Enter on FVG fill (price returns to fill the gap)",
        ],
        "exit_rules": [
            "SL: Below/above the FVG",
            "TP1: 1:2 RR",
            "TP2: Next liquidity pool / previous swing",
            "Max 2 trades per Silver Bullet window",
        ],
    },
    "ob_fvg_reclaim": {
        "name": "🔶 Order Block + FVG Confluence (Highest Probability)",
        "description": "The most reliable ICT setup: OB and FVG overlap creates a 'confluent zone' that acts as a powerful magnet.",
        "session": "London & NY sessions",
        "timeframe": "1h / 4h",
        "entry_rules": [
            "1. Identify a Bullish/Bearish Order Block on 1h or 4h",
            "2. Confirm there is an FVG overlapping the OB zone",
            "3. Wait for price to pull back INTO the OB+FVG zone",
            "4. Confirm BOS on 15m in the direction of the trade",
            "5. Enter at the 50% level of the OB or at FVG edge",
        ],
        "exit_rules": [
            "SL: 1 ATR below/above the OB zone",
            "TP1: Previous structure high/low (1:2 RR min)",
            "TP2: Next major liquidity pool",
            "Move SL to BE after TP1",
        ],
    },
    "bos_continuation": {
        "name": "📈 BOS Continuation After Liquidity Sweep",
        "description": "After a confirmed Break of Structure and liquidity sweep, enter in the direction of the new trend.",
        "session": "Any session",
        "timeframe": "4h / 1h",
        "entry_rules": [
            "1. Identify the prevailing trend on 4h",
            "2. Wait for price to sweep liquidity (equal highs/lows, swing points)",
            "3. Confirm Break of Structure (BOS) after the sweep on 1h",
            "4. Look for a retracement OB or FVG in direction of BOS",
            "5. Enter on retest of the OB/FVG",
        ],
        "exit_rules": [
            "SL: Beyond the swept liquidity",
            "TP1: 1:2 RR",
            "TP2: HTF liquidity pool / key level",
            "Partial close 50% at TP1, trail remainder",
        ],
    },
}


def generate_signals_ob_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate entry/exit signals based on OB + FVG confluence strategy.
    Returns df with 'signal' column: 1=long entry, -1=short entry, 0=no signal.
    """
    df = compute_all_smc(df)
    df["signal"] = 0
    df["sl"] = np.nan
    df["tp1"] = np.nan
    df["tp2"] = np.nan

    atr_col = "atr" if "atr" in df.columns else None

    for i in range(5, len(df)):
        row = df.iloc[i]
        atr = df["atr"].iloc[i] if atr_col else (row["close"] * 0.005)

        # Long signal: Bullish OB with Bullish FVG
        if row.get("ob_bull", False) and row.get("fvg_bull", False) and not row.get("bos_bear", False):
            df.iloc[i, df.columns.get_loc("signal")] = 1
            df.iloc[i, df.columns.get_loc("sl")] = row["low"] - atr
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] + 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] + 4 * atr

        # Short signal: Bearish OB with Bearish FVG
        elif row.get("ob_bear", False) and row.get("fvg_bear", False) and not row.get("bos_bull", False):
            df.iloc[i, df.columns.get_loc("signal")] = -1
            df.iloc[i, df.columns.get_loc("sl")] = row["high"] + atr
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] - 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] - 4 * atr

    return df


def generate_signals_bos(df: pd.DataFrame) -> pd.DataFrame:
    """BOS continuation signals."""
    df = compute_all_smc(df)
    df["signal"] = 0
    df["sl"] = np.nan
    df["tp1"] = np.nan
    df["tp2"] = np.nan

    for i in range(5, len(df)):
        row = df.iloc[i]
        atr = df["atr"].iloc[i] if "atr" in df.columns else row["close"] * 0.005

        if row.get("bos_bull", False):
            df.iloc[i, df.columns.get_loc("signal")] = 1
            df.iloc[i, df.columns.get_loc("sl")] = row["low"] - atr
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] + 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] + 4 * atr

        elif row.get("bos_bear", False):
            df.iloc[i, df.columns.get_loc("signal")] = -1
            df.iloc[i, df.columns.get_loc("sl")] = row["high"] + atr
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] - 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] - 4 * atr

    return df


def generate_signals_silver_bullet(df: pd.DataFrame) -> pd.DataFrame:
    """NY Silver Bullet: FVG fill between 14:00–15:00 UTC."""
    df = compute_all_smc(df)
    df["signal"] = 0
    df["sl"] = np.nan
    df["tp1"] = np.nan
    df["tp2"] = np.nan

    for i in range(5, len(df)):
        idx = df.index[i]
        hour = idx.hour if hasattr(idx, 'hour') else 0
        if not (14 <= hour < 15):
            continue

        row = df.iloc[i]
        atr = df["atr"].iloc[i] if "atr" in df.columns else row["close"] * 0.005

        if row.get("fvg_bull", False):
            df.iloc[i, df.columns.get_loc("signal")] = 1
            df.iloc[i, df.columns.get_loc("sl")] = row.get("fvg_bottom", row["low"]) - (atr * 0.5)
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] + 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] + 4 * atr

        elif row.get("fvg_bear", False):
            df.iloc[i, df.columns.get_loc("signal")] = -1
            df.iloc[i, df.columns.get_loc("sl")] = row.get("fvg_top", row["high"]) + (atr * 0.5)
            df.iloc[i, df.columns.get_loc("tp1")] = row["close"] - 2 * atr
            df.iloc[i, df.columns.get_loc("tp2")] = row["close"] - 4 * atr

    return df


def generate_signals_london(df: pd.DataFrame) -> pd.DataFrame:
    """London Liquidity Grab signals."""
    df = compute_all_smc(df)
    df["signal"] = 0
    df["sl"] = np.nan
    df["tp1"] = np.nan
    df["tp2"] = np.nan

    # Find Asian range (00:00–07:00 UTC)
    asian_mask = df.index.hour < 7
    if asian_mask.sum() > 0:
        asian_high = df.loc[asian_mask, "high"].max()
        asian_low = df.loc[asian_mask, "low"].min()
    else:
        return df

    # London open period (07:00–10:00)
    for i in range(5, len(df)):
        idx = df.index[i]
        hour = idx.hour if hasattr(idx, 'hour') else 0
        if not (7 <= hour < 10):
            continue

        row = df.iloc[i]
        atr = df["atr"].iloc[i] if "atr" in df.columns else row["close"] * 0.005

        # Sweep above Asian high → reverse short
        if row["high"] > asian_high and row["close"] < asian_high:
            df.iloc[i, df.columns.get_loc("signal")] = -1
            df.iloc[i, df.columns.get_loc("sl")] = row["high"] + atr
            df.iloc[i, df.columns.get_loc("tp1")] = asian_low + (asian_high - asian_low) * 0.5
            df.iloc[i, df.columns.get_loc("tp2")] = asian_low

        # Sweep below Asian low → reverse long
        elif row["low"] < asian_low and row["close"] > asian_low:
            df.iloc[i, df.columns.get_loc("signal")] = 1
            df.iloc[i, df.columns.get_loc("sl")] = row["low"] - atr
            df.iloc[i, df.columns.get_loc("tp1")] = asian_high - (asian_high - asian_low) * 0.5
            df.iloc[i, df.columns.get_loc("tp2")] = asian_high

    return df


STRATEGY_FUNCTIONS = {
    "london_liq_grab": generate_signals_london,
    "ny_silver_bullet": generate_signals_silver_bullet,
    "ob_fvg_reclaim": generate_signals_ob_fvg,
    "bos_continuation": generate_signals_bos,
}
