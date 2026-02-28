"""
smc_indicators.py - ICT/SMC indicator calculations using smartmoneyconcepts + custom logic
"""
import pandas as pd
import numpy as np
import pandas_ta as ta
from typing import Optional
import warnings
warnings.filterwarnings("ignore")

try:
    import smartmoneyconcepts as smc
    SMC_AVAILABLE = True
except ImportError:
    SMC_AVAILABLE = False


# ─── STANDARD INDICATORS ────────────────────────────────────────────────────

def add_ema(df: pd.DataFrame, periods: list = [20, 50, 200]) -> pd.DataFrame:
    df = df.copy()
    for p in periods:
        df[f"ema_{p}"] = ta.ema(df["close"], length=p)
    return df


def add_sma(df: pd.DataFrame, periods: list = [20, 50, 200]) -> pd.DataFrame:
    df = df.copy()
    for p in periods:
        df[f"sma_{p}"] = ta.sma(df["close"], length=p)
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["rsi"] = ta.rsi(df["close"], length=period)
    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    macd = ta.macd(df["close"])
    if macd is not None:
        df["macd"] = macd.iloc[:, 0]
        df["macd_signal"] = macd.iloc[:, 1]
        df["macd_hist"] = macd.iloc[:, 2]
    return df


def add_bbands(df: pd.DataFrame, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    df = df.copy()
    bb = ta.bbands(df["close"], length=period, std=std)
    if bb is not None:
        df["bb_upper"] = bb.iloc[:, 0]
        df["bb_mid"] = bb.iloc[:, 1]
        df["bb_lower"] = bb.iloc[:, 2]
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["atr"] = ta.atr(df["high"], df["low"], df["close"], length=period)
    return df


# ─── ICT / SMC INDICATORS ────────────────────────────────────────────────────

def detect_order_blocks(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    """
    Detect bullish and bearish order blocks.
    Bullish OB: Last down candle before a strong up move.
    Bearish OB: Last up candle before a strong down move.
    """
    df = df.copy()
    df["ob_bull"] = False
    df["ob_bear"] = False
    df["ob_bull_high"] = np.nan
    df["ob_bull_low"] = np.nan
    df["ob_bear_high"] = np.nan
    df["ob_bear_low"] = np.nan

    if SMC_AVAILABLE:
        try:
            ob = smc.ob(df, close_mitigation=False)
            if ob is not None and not ob.empty:
                df["ob_bull"] = ob.get("OB", 0) == 1
                df["ob_bear"] = ob.get("OB", 0) == -1
                df["ob_bull_high"] = ob.get("Top", np.nan)
                df["ob_bull_low"] = ob.get("Bottom", np.nan)
                df["ob_bear_high"] = ob.get("Top", np.nan)
                df["ob_bear_low"] = ob.get("Bottom", np.nan)
                return df
        except Exception:
            pass

    # Fallback: manual detection
    body_size = abs(df["close"] - df["open"])
    avg_body = body_size.rolling(20).mean()
    strong_move = body_size > avg_body * 1.5

    for i in range(lookback, len(df) - 1):
        # Bullish OB: bearish candle followed by strong bullish move
        if df["close"].iloc[i] < df["open"].iloc[i]:  # bearish
            future_high = df["high"].iloc[i+1:i+lookback+1].max()
            if future_high > df["high"].iloc[i] * 1.002:
                df.iloc[i, df.columns.get_loc("ob_bull")] = True
                df.iloc[i, df.columns.get_loc("ob_bull_high")] = df["high"].iloc[i]
                df.iloc[i, df.columns.get_loc("ob_bull_low")] = df["low"].iloc[i]

        # Bearish OB: bullish candle followed by strong bearish move
        elif df["close"].iloc[i] > df["open"].iloc[i]:  # bullish
            future_low = df["low"].iloc[i+1:i+lookback+1].min()
            if future_low < df["low"].iloc[i] * 0.998:
                df.iloc[i, df.columns.get_loc("ob_bear")] = True
                df.iloc[i, df.columns.get_loc("ob_bear_high")] = df["high"].iloc[i]
                df.iloc[i, df.columns.get_loc("ob_bear_low")] = df["low"].iloc[i]

    return df


def detect_fvg(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Fair Value Gaps (3-candle pattern)."""
    df = df.copy()
    df["fvg_bull"] = False
    df["fvg_bear"] = False
    df["fvg_top"] = np.nan
    df["fvg_bottom"] = np.nan

    if SMC_AVAILABLE:
        try:
            fvg = smc.fvg(df, join_consecutive=False)
            if fvg is not None and not fvg.empty:
                df["fvg_bull"] = fvg.get("FVG", 0) == 1
                df["fvg_bear"] = fvg.get("FVG", 0) == -1
                df["fvg_top"] = fvg.get("Top", np.nan)
                df["fvg_bottom"] = fvg.get("Bottom", np.nan)
                return df
        except Exception:
            pass

    # Fallback manual FVG
    for i in range(2, len(df)):
        c1_high = df["high"].iloc[i - 2]
        c1_low = df["low"].iloc[i - 2]
        c3_high = df["high"].iloc[i]
        c3_low = df["low"].iloc[i]

        # Bullish FVG: gap between candle 1 high and candle 3 low
        if c3_low > c1_high:
            df.iloc[i, df.columns.get_loc("fvg_bull")] = True
            df.iloc[i, df.columns.get_loc("fvg_top")] = c3_low
            df.iloc[i, df.columns.get_loc("fvg_bottom")] = c1_high

        # Bearish FVG: gap between candle 3 high and candle 1 low
        elif c3_high < c1_low:
            df.iloc[i, df.columns.get_loc("fvg_bear")] = True
            df.iloc[i, df.columns.get_loc("fvg_top")] = c1_low
            df.iloc[i, df.columns.get_loc("fvg_bottom")] = c3_high

    return df


def detect_liquidity(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
    """Detect liquidity pools (equal highs/lows, swing points)."""
    df = df.copy()
    df["liq_high"] = np.nan
    df["liq_low"] = np.nan
    df["swing_high"] = False
    df["swing_low"] = False

    if SMC_AVAILABLE:
        try:
            liq = smc.liquidity(df, range_percent=0.01)
            if liq is not None and not liq.empty:
                df["liq_high"] = liq.get("Level", np.nan) if (liq.get("Liquidity", 0) == 1).any() else np.nan
                df["liq_low"] = liq.get("Level", np.nan) if (liq.get("Liquidity", 0) == -1).any() else np.nan
        except Exception:
            pass

    # Always compute swing highs/lows
    for i in range(lookback, len(df) - lookback):
        high_window = df["high"].iloc[i - lookback:i + lookback + 1]
        low_window = df["low"].iloc[i - lookback:i + lookback + 1]

        if df["high"].iloc[i] == high_window.max():
            df.iloc[i, df.columns.get_loc("swing_high")] = True
            df.iloc[i, df.columns.get_loc("liq_high")] = df["high"].iloc[i]

        if df["low"].iloc[i] == low_window.min():
            df.iloc[i, df.columns.get_loc("swing_low")] = True
            df.iloc[i, df.columns.get_loc("liq_low")] = df["low"].iloc[i]

    return df


def detect_bos_choch(df: pd.DataFrame) -> pd.DataFrame:
    """Detect Break of Structure (BOS) and Change of Character (CHoCH)."""
    df = df.copy()
    df["bos_bull"] = False
    df["bos_bear"] = False
    df["choch_bull"] = False
    df["choch_bear"] = False
    df["structure_level"] = np.nan

    if SMC_AVAILABLE:
        try:
            bos = smc.bos_choch(df, close_break=True)
            if bos is not None and not bos.empty:
                df["bos_bull"] = bos.get("BOS", 0) == 1
                df["bos_bear"] = bos.get("BOS", 0) == -1
                df["choch_bull"] = bos.get("CHOCH", 0) == 1
                df["choch_bear"] = bos.get("CHOCH", 0) == -1
                df["structure_level"] = bos.get("Level", np.nan)
                return df
        except Exception:
            pass

    # Manual BOS detection
    highs = []
    lows = []
    trend = "neutral"

    for i in range(5, len(df)):
        recent_high = df["high"].iloc[max(0, i-20):i].max()
        recent_low = df["low"].iloc[max(0, i-20):i].min()
        close = df["close"].iloc[i]

        if close > recent_high and trend != "bull":
            df.iloc[i, df.columns.get_loc("bos_bull")] = True
            df.iloc[i, df.columns.get_loc("structure_level")] = recent_high
            trend = "bull"
        elif close < recent_low and trend != "bear":
            df.iloc[i, df.columns.get_loc("bos_bear")] = True
            df.iloc[i, df.columns.get_loc("structure_level")] = recent_low
            trend = "bear"

    return df


def detect_premium_discount(df: pd.DataFrame) -> pd.DataFrame:
    """Detect premium/discount zones using recent range."""
    df = df.copy()
    window = min(100, len(df))
    high = df["high"].iloc[-window:].max()
    low = df["low"].iloc[-window:].min()
    mid = (high + low) / 2
    df["range_high"] = high
    df["range_low"] = low
    df["range_mid"] = mid
    df["in_premium"] = df["close"] > mid
    df["in_discount"] = df["close"] < mid
    return df


def detect_market_structure(df: pd.DataFrame) -> str:
    """Determine overall market structure (bullish/bearish/ranging)."""
    if len(df) < 50:
        return "insufficient_data"

    ema_fast = ta.ema(df["close"], 20).iloc[-1]
    ema_slow = ta.ema(df["close"], 50).iloc[-1]
    recent_high = df["high"].iloc[-20:].max()
    recent_low = df["low"].iloc[-20:].min()
    prev_high = df["high"].iloc[-40:-20].max()
    prev_low = df["low"].iloc[-40:-20].min()

    if ema_fast > ema_slow and recent_high > prev_high and recent_low > prev_low:
        return "bullish"
    elif ema_fast < ema_slow and recent_high < prev_high and recent_low < prev_low:
        return "bearish"
    else:
        return "ranging"


def compute_all_smc(df: pd.DataFrame) -> pd.DataFrame:
    """Run all SMC/ICT indicators on a DataFrame."""
    df = add_ema(df, [20, 50, 200])
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bbands(df)
    df = add_atr(df)
    df = detect_order_blocks(df)
    df = detect_fvg(df)
    df = detect_liquidity(df)
    df = detect_bos_choch(df)
    df = detect_premium_discount(df)
    return df


def get_ict_score(df: pd.DataFrame) -> dict:
    """
    Calculate ICT confluence score for scanner (0-100).
    Higher = better trade setup.
    """
    if df is None or len(df) < 50:
        return {"score": 0, "direction": "neutral", "reasons": []}

    df = compute_all_smc(df)
    score = 0
    reasons = []
    direction = "neutral"

    last = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else df.iloc[-1]

    # Market structure
    structure = detect_market_structure(df)
    if structure == "bullish":
        score += 15
        reasons.append("✅ Bullish market structure")
        direction = "LONG"
    elif structure == "bearish":
        score += 15
        reasons.append("✅ Bearish market structure")
        direction = "SHORT"

    # RSI confluence
    rsi = last.get("rsi", 50)
    if pd.notna(rsi):
        if rsi < 35 and direction != "SHORT":
            score += 10
            reasons.append("✅ RSI oversold (<35)")
        elif rsi > 65 and direction != "LONG":
            score += 10
            reasons.append("✅ RSI overbought (>65)")

    # Order Block
    if last.get("ob_bull", False) and direction != "SHORT":
        score += 20
        reasons.append("🔶 Active Bullish Order Block")
        direction = "LONG"
    elif last.get("ob_bear", False) and direction != "LONG":
        score += 20
        reasons.append("🔶 Active Bearish Order Block")
        direction = "SHORT"

    # FVG
    if last.get("fvg_bull", False):
        score += 15
        reasons.append("⚡ Bullish Fair Value Gap")
    elif last.get("fvg_bear", False):
        score += 15
        reasons.append("⚡ Bearish Fair Value Gap")

    # BOS
    if last.get("bos_bull", False):
        score += 15
        reasons.append("📈 Break of Structure (Bullish)")
        direction = "LONG"
    elif last.get("bos_bear", False):
        score += 15
        reasons.append("📉 Break of Structure (Bearish)")
        direction = "SHORT"

    # CHoCH
    if last.get("choch_bull", False):
        score += 20
        reasons.append("🔄 Change of Character (Bullish)")
        direction = "LONG"
    elif last.get("choch_bear", False):
        score += 20
        reasons.append("🔄 Change of Character (Bearish)")
        direction = "SHORT"

    # Premium/Discount
    if last.get("in_discount", False) and direction == "LONG":
        score += 10
        reasons.append("✅ Price in Discount zone (ideal for longs)")
    elif last.get("in_premium", False) and direction == "SHORT":
        score += 10
        reasons.append("✅ Price in Premium zone (ideal for shorts)")

    # EMA trend filter
    ema20 = last.get("ema_20", np.nan)
    ema50 = last.get("ema_50", np.nan)
    close = last["close"]
    if pd.notna(ema20) and pd.notna(ema50):
        if ema20 > ema50 and close > ema20 and direction == "LONG":
            score += 10
            reasons.append("✅ EMA trend aligned (bullish)")
        elif ema20 < ema50 and close < ema20 and direction == "SHORT":
            score += 10
            reasons.append("✅ EMA trend aligned (bearish)")

    score = min(score, 100)
    return {"score": score, "direction": direction, "reasons": reasons}
