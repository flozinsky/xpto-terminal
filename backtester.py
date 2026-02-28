"""
backtester.py - Vectorbt-powered backtesting engine
"""
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

try:
    import vectorbt as vbt
    VBT_AVAILABLE = True
except ImportError:
    VBT_AVAILABLE = False


def run_backtest(
    df: pd.DataFrame,
    signals_df: pd.DataFrame,
    initial_capital: float = 10000.0,
    risk_per_trade: float = 0.02,  # 2% risk per trade
    use_sl_tp: bool = True,
) -> dict:
    """
    Run backtest on signals using vectorbt or manual simulation.
    Returns dict with stats and equity curve.
    """
    if df is None or len(df) < 10:
        return {"error": "Insufficient data"}

    if signals_df is None or "signal" not in signals_df.columns:
        return {"error": "No signals to backtest"}

    # Filter to rows with signals
    entries_long = signals_df["signal"] == 1
    entries_short = signals_df["signal"] == -1

    close = df["close"] if "close" in df.columns else signals_df["close"]

    # Use vectorbt if available
    if VBT_AVAILABLE:
        try:
            return _run_vbt_backtest(close, entries_long, entries_short, initial_capital, signals_df)
        except Exception as e:
            pass  # Fall through to manual

    # Manual simulation fallback
    return _run_manual_backtest(signals_df, initial_capital, risk_per_trade)


def _run_vbt_backtest(close, entries_long, entries_short, initial_capital, signals_df):
    """Run backtest using vectorbt."""
    sl_prices = signals_df.get("sl", pd.Series(index=close.index, dtype=float))
    tp_prices = signals_df.get("tp1", pd.Series(index=close.index, dtype=float))

    # Long portfolio
    try:
        long_pf = vbt.Portfolio.from_signals(
            close,
            entries=entries_long,
            exits=entries_short,
            sl_stop=None,
            tp_stop=None,
            init_cash=initial_capital,
            fees=0.0006,  # 0.06% per trade (Bybit maker fee)
            size=0.95,
            size_type="valuepercent",
        )

        stats = long_pf.stats()
        equity = long_pf.value()

        return {
            "success": True,
            "total_return": float(stats.get("Total Return [%]", 0)),
            "sharpe": float(stats.get("Sharpe Ratio", 0) or 0),
            "max_drawdown": float(stats.get("Max Drawdown [%]", 0)),
            "win_rate": float(stats.get("Win Rate [%]", 0) or 0),
            "total_trades": int(stats.get("Total Trades", 0) or 0),
            "profit_factor": float(stats.get("Profit Factor", 0) or 0),
            "equity_curve": equity,
            "avg_trade_duration": str(stats.get("Avg Winning Trade Duration", "N/A")),
        }
    except Exception as e:
        return {"error": str(e)}


def _run_manual_backtest(signals_df: pd.DataFrame, initial_capital: float, risk_pct: float) -> dict:
    """Simple manual backtesting loop."""
    equity = initial_capital
    equity_curve = []
    trades = []
    in_trade = False
    entry_price = 0
    trade_dir = 0
    sl = 0
    tp = 0

    for i, (idx, row) in enumerate(signals_df.iterrows()):
        price = row["close"]
        equity_curve.append({"timestamp": idx, "equity": equity})

        if in_trade:
            # Check SL/TP
            pnl_pct = (price - entry_price) / entry_price * trade_dir
            if (trade_dir == 1 and price <= sl) or (trade_dir == -1 and price >= sl):
                loss = equity * risk_pct
                equity -= loss
                trades.append({"result": "loss", "pnl": -loss})
                in_trade = False
            elif (trade_dir == 1 and price >= tp) or (trade_dir == -1 and price <= tp):
                profit = equity * risk_pct * 2  # 1:2 RR
                equity += profit
                trades.append({"result": "win", "pnl": profit})
                in_trade = False

        if not in_trade and row.get("signal", 0) != 0:
            in_trade = True
            entry_price = price
            trade_dir = int(row["signal"])
            sl = float(row.get("sl", price * (0.98 if trade_dir == 1 else 1.02)))
            tp = float(row.get("tp1", price * (1.04 if trade_dir == 1 else 0.96)))

    total_trades = len(trades)
    wins = [t for t in trades if t["result"] == "win"]
    losses = [t for t in trades if t["result"] == "loss"]
    win_rate = (len(wins) / total_trades * 100) if total_trades > 0 else 0
    total_pnl = sum(t["pnl"] for t in trades)
    total_return = (equity - initial_capital) / initial_capital * 100

    gross_profit = sum(t["pnl"] for t in wins) if wins else 0
    gross_loss = abs(sum(t["pnl"] for t in losses)) if losses else 1
    profit_factor = gross_profit / max(gross_loss, 0.001)

    eq_series = pd.Series(
        [e["equity"] for e in equity_curve],
        index=[e["timestamp"] for e in equity_curve]
    )
    rolling_max = eq_series.cummax()
    drawdown = (eq_series - rolling_max) / rolling_max * 100
    max_dd = drawdown.min()

    return {
        "success": True,
        "total_return": round(total_return, 2),
        "sharpe": 0,
        "max_drawdown": round(abs(max_dd), 2),
        "win_rate": round(win_rate, 2),
        "total_trades": total_trades,
        "profit_factor": round(profit_factor, 2),
        "equity_curve": eq_series,
        "final_equity": round(equity, 2),
    }


def plot_equity_curve(equity_curve, symbol: str = "") -> go.Figure:
    """Create interactive equity curve chart."""
    if hasattr(equity_curve, 'values'):
        y = equity_curve.values
        x = equity_curve.index
    else:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=y,
        mode="lines",
        name="Equity",
        line=dict(color="#00d4aa", width=2),
        fill="tozeroy",
        fillcolor="rgba(0,212,170,0.1)",
    ))

    fig.update_layout(
        title=f"Equity Curve — {symbol}",
        plot_bgcolor="#0d1117",
        paper_bgcolor="#161b22",
        font=dict(color="#e6edf3"),
        xaxis=dict(gridcolor="#21262d"),
        yaxis=dict(gridcolor="#21262d", tickprefix="$"),
        height=350,
        margin=dict(l=10, r=10, t=40, b=10),
    )

    return fig


def plot_backtest_stats(stats: dict) -> go.Figure:
    """Create stats bar chart."""
    labels = ["Total Return %", "Win Rate %", "Max Drawdown %", "Profit Factor"]
    values = [
        stats.get("total_return", 0),
        stats.get("win_rate", 0),
        stats.get("max_drawdown", 0),
        stats.get("profit_factor", 0) * 10,  # scale for visibility
    ]
    colors = ["#00d4aa", "#4fc3f7", "#f44336", "#ff9800"]

    fig = go.Figure(go.Bar(
        x=labels,
        y=values,
        marker_color=colors,
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
    ))

    fig.update_layout(
        title="Backtest Performance Summary",
        plot_bgcolor="#0d1117",
        paper_bgcolor="#161b22",
        font=dict(color="#e6edf3"),
        yaxis=dict(gridcolor="#21262d"),
        height=300,
        margin=dict(l=10, r=10, t=40, b=10),
    )

    return fig
