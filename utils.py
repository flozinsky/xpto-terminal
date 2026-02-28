"""
utils.py - Utility functions: position sizing, trade journal, formatting
"""
import pandas as pd
import numpy as np
import streamlit as st
import json
import os
from datetime import datetime


# ─── POSITION SIZE CALCULATOR ───────────────────────────────────────────────

def calculate_position_size(
    account_balance: float,
    risk_percent: float,
    entry: float,
    stop_loss: float,
) -> dict:
    """Calculate position size based on account risk."""
    if entry <= 0 or stop_loss <= 0 or account_balance <= 0:
        return {"error": "Invalid inputs"}

    risk_amount = account_balance * (risk_percent / 100)
    distance = abs(entry - stop_loss)
    if distance == 0:
        return {"error": "Entry and SL cannot be equal"}

    contracts = risk_amount / distance
    position_value = contracts * entry
    leverage_needed = position_value / account_balance

    return {
        "risk_amount": round(risk_amount, 2),
        "contracts": round(contracts, 4),
        "position_value": round(position_value, 2),
        "leverage_needed": round(leverage_needed, 2),
        "distance_pct": round(distance / entry * 100, 3),
    }


# ─── TRADE JOURNAL ───────────────────────────────────────────────────────────

JOURNAL_FILE = "trade_journal.json"


def load_journal() -> list:
    """Load trade journal from session state or file."""
    if "trade_journal" not in st.session_state:
        try:
            if os.path.exists(JOURNAL_FILE):
                with open(JOURNAL_FILE, "r") as f:
                    st.session_state["trade_journal"] = json.load(f)
            else:
                st.session_state["trade_journal"] = []
        except Exception:
            st.session_state["trade_journal"] = []
    return st.session_state["trade_journal"]


def save_journal(journal: list):
    """Save journal to session state."""
    st.session_state["trade_journal"] = journal
    try:
        with open(JOURNAL_FILE, "w") as f:
            json.dump(journal, f, indent=2, default=str)
    except Exception:
        pass


def add_trade(
    symbol: str,
    direction: str,
    entry: float,
    sl: float,
    tp: float,
    size: float,
    notes: str = "",
    strategy: str = "",
    outcome: str = "open",
    pnl: float = 0.0,
):
    """Add a trade to the journal."""
    journal = load_journal()
    trade = {
        "id": len(journal) + 1,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "symbol": symbol,
        "direction": direction,
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "size": size,
        "notes": notes,
        "strategy": strategy,
        "outcome": outcome,
        "pnl": pnl,
        "rr": round(abs(tp - entry) / max(abs(entry - sl), 0.001), 2),
    }
    journal.append(trade)
    save_journal(journal)
    return trade


def get_journal_stats(journal: list) -> dict:
    """Calculate journal statistics."""
    if not journal:
        return {}

    closed = [t for t in journal if t.get("outcome") in ("win", "loss")]
    wins = [t for t in closed if t.get("outcome") == "win"]
    losses = [t for t in closed if t.get("outcome") == "loss"]

    total_pnl = sum(t.get("pnl", 0) for t in closed)
    win_rate = len(wins) / max(len(closed), 1) * 100

    return {
        "total_trades": len(journal),
        "closed_trades": len(closed),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(win_rate, 1),
        "total_pnl": round(total_pnl, 2),
        "avg_win": round(np.mean([t.get("pnl", 0) for t in wins]), 2) if wins else 0,
        "avg_loss": round(np.mean([t.get("pnl", 0) for t in losses]), 2) if losses else 0,
    }


# ─── FORMATTING HELPERS ─────────────────────────────────────────────────────

def format_price(price: float, decimals: int = None) -> str:
    """Smart price formatting based on magnitude."""
    if price is None or price != price:
        return "N/A"
    if decimals is not None:
        return f"{price:.{decimals}f}"
    if price >= 1000:
        return f"{price:,.2f}"
    elif price >= 1:
        return f"{price:.4f}"
    elif price >= 0.01:
        return f"{price:.5f}"
    else:
        return f"{price:.8f}"


def format_volume(vol: float) -> str:
    """Format volume with K/M/B suffixes."""
    if vol >= 1e9:
        return f"{vol/1e9:.2f}B"
    elif vol >= 1e6:
        return f"{vol/1e6:.2f}M"
    elif vol >= 1e3:
        return f"{vol/1e3:.2f}K"
    else:
        return f"{vol:.2f}"


def get_pct_color(pct: float) -> str:
    """Return color string for positive/negative percentage."""
    return "#00d4aa" if pct >= 0 else "#f44336"


def session_badge(session_info: dict) -> str:
    """Return HTML badge for active session."""
    active = session_info.get("active_sessions", [])
    kz = session_info.get("active_kill_zones", [])

    badges = []
    for s in active:
        if "NY" in s or "US" in s:
            badges.append(f'<span style="background:#00d4aa22;color:#00d4aa;padding:2px 8px;border-radius:4px;font-size:0.8em">🟢 {s}</span>')
        elif "London" in s:
            badges.append(f'<span style="background:#4fc3f722;color:#4fc3f7;padding:2px 8px;border-radius:4px;font-size:0.8em">🔵 {s}</span>')
        elif "Asian" in s:
            badges.append(f'<span style="background:#ffc10722;color:#ffc107;padding:2px 8px;border-radius:4px;font-size:0.8em">🟡 {s}</span>')

    for kzone in kz:
        badges.append(f'<span style="background:#f4433622;color:#f44336;padding:2px 8px;border-radius:4px;font-size:0.8em">⚡ {kzone}</span>')

    if not badges:
        badges.append('<span style="background:#21262d;color:#8b949e;padding:2px 8px;border-radius:4px;font-size:0.8em">💤 Off Hours</span>')

    return " ".join(badges)
