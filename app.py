"""
app.py - Crypto Trading Terminal
ICT/SMC Day Trading Dashboard — Bybit Perpetuals
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config (must be first) ────────────────────────────────────────────
st.set_page_config(
    page_title="ICT Crypto Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Internal modules ────────────────────────────────────────────────────────
from data_fetcher import (
    fetch_ohlcv, fetch_ticker, TOP_BYBIT_SYMBOLS, DISPLAY_SYMBOLS,
    TIMEFRAMES, get_current_session, symbol_to_display, display_to_bybit
)
from smc_indicators import compute_all_smc
from strategies import STRATEGIES, STRATEGY_FUNCTIONS
from backtester import run_backtest, plot_equity_curve, plot_backtest_stats
from scanner import run_scanner, format_scanner_results
from utils import (
    calculate_position_size, load_journal, save_journal, add_trade,
    get_journal_stats, format_price, format_volume, get_pct_color, session_badge
)


# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
.main { background: #0d1117; }
.stApp { background: #0d1117; }

/* Hide Streamlit default branding */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* Custom ticker */
.price-ticker {
    font-size: 2.2rem;
    font-weight: 700;
    font-family: 'Courier New', monospace;
    letter-spacing: 0.05em;
}

/* Metric cards */
.metric-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 4px 0;
}

/* Scanner button */
.scan-btn {
    background: linear-gradient(135deg, #00d4aa, #00a878);
    color: #0d1117;
    font-size: 1.2rem;
    font-weight: 700;
    border: none;
    border-radius: 8px;
    padding: 12px 32px;
    cursor: pointer;
    width: 100%;
    letter-spacing: 0.05em;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: #161b22;
    border-radius: 8px;
    padding: 4px;
}

.stTabs [data-baseweb="tab"] {
    color: #8b949e;
    border-radius: 6px;
}

.stTabs [aria-selected="true"] {
    color: #00d4aa !important;
    background: #21262d !important;
}

/* Sidebar */
.css-1d391kg { background: #161b22; }

/* Green/Red tags */
.tag-long { color: #00d4aa; font-weight: 700; }
.tag-short { color: #f44336; font-weight: 700; }
.tag-neutral { color: #8b949e; font-weight: 700; }

/* Strategy card */
.strategy-card {
    background: #161b22;
    border: 1px solid #21262d;
    border-left: 3px solid #00d4aa;
    border-radius: 8px;
    padding: 16px;
    margin: 8px 0;
}

/* Signal arrow */
.arrow-long { color: #00d4aa; font-size: 1.5rem; }
.arrow-short { color: #f44336; font-size: 1.5rem; }

/* Data table */
.stDataFrame { background: #161b22; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────
if "selected_symbol" not in st.session_state:
    st.session_state["selected_symbol"] = "BTCUSDT"
if "exchange" not in st.session_state:
    st.session_state["exchange"] = "bybit"
if "timeframe" not in st.session_state:
    st.session_state["timeframe"] = "1h"
if "scan_results" not in st.session_state:
    st.session_state["scan_results"] = None
if "active_strategy" not in st.session_state:
    st.session_state["active_strategy"] = None


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 ICT Crypto Terminal")
    st.markdown("---")

    # Exchange selector
    exchange = st.selectbox(
        "🏦 Exchange",
        ["bybit", "binance"],
        index=0,
        help="Bybit is the default (USDT perpetuals). Binance is fallback.",
        key="exchange_select"
    )
    st.session_state["exchange"] = exchange

    # Symbol search
    symbol_display = st.selectbox(
        "🔍 Symbol",
        DISPLAY_SYMBOLS,
        index=DISPLAY_SYMBOLS.index(st.session_state.get("selected_symbol", "BTCUSDT"))
        if st.session_state.get("selected_symbol") in DISPLAY_SYMBOLS else 0,
        key="symbol_select"
    )
    st.session_state["selected_symbol"] = symbol_display

    # Timeframe
    tf = st.selectbox(
        "⏱️ Timeframe",
        list(TIMEFRAMES.keys()),
        index=list(TIMEFRAMES.keys()).index(st.session_state.get("timeframe", "1h")),
        key="tf_select"
    )
    st.session_state["timeframe"] = tf

    st.markdown("---")

    # Indicator toggles
    st.markdown("### 📊 Indicators")
    show_ema = st.checkbox("EMA (20/50/200)", value=True)
    show_bb = st.checkbox("Bollinger Bands", value=False)
    show_rsi = st.checkbox("RSI", value=True)
    show_macd = st.checkbox("MACD", value=False)

    st.markdown("### 🔮 ICT Overlays")
    show_ob = st.checkbox("Order Blocks", value=True)
    show_fvg = st.checkbox("Fair Value Gaps", value=True)
    show_liq = st.checkbox("Liquidity Pools", value=True)
    show_bos = st.checkbox("BOS / CHoCH", value=True)
    show_sessions = st.checkbox("Session Shading", value=True)

    st.markdown("---")

    # Live session status
    session_info = get_current_session()
    st.markdown(f"**🕐 {session_info['time_utc']}**")
    st.markdown(session_badge(session_info), unsafe_allow_html=True)

    if session_info["active_kill_zones"]:
        st.success(f"⚡ Active Kill Zone: {', '.join(session_info['active_kill_zones'])}")

    st.markdown("---")
    st.markdown("*Bybit USDT Perpetuals*")
    st.markdown("*ICT/SMC methodology*")


# ─── Main Content ─────────────────────────────────────────────────────────────
# Resolve symbol
raw_symbol = display_to_bybit(st.session_state["selected_symbol"])
current_tf = st.session_state["timeframe"]
current_exchange = st.session_state["exchange"]

# Header with live ticker
col_title, col_price, col_chg, col_vol = st.columns([3, 2, 1.5, 2])

ticker_data = fetch_ticker(raw_symbol, exchange_name=current_exchange)
price = ticker_data.get("price", 0)
change_pct = ticker_data.get("change_pct", 0)
volume = ticker_data.get("volume", 0)

with col_title:
    st.markdown(f"## {st.session_state['selected_symbol']}")
    st.caption(f"Bybit USDT Perpetual • {current_tf}")

with col_price:
    color = get_pct_color(change_pct)
    st.markdown(
        f'<div class="price-ticker" style="color:{color}">{format_price(price)}</div>',
        unsafe_allow_html=True
    )

with col_chg:
    sign = "+" if change_pct >= 0 else ""
    color = get_pct_color(change_pct)
    st.markdown(
        f'<div style="font-size:1.3rem;color:{color};font-weight:700;padding-top:8px">'
        f'{sign}{change_pct:.2f}%</div>',
        unsafe_allow_html=True
    )

with col_vol:
    st.markdown(
        f'<div style="padding-top:8px;color:#8b949e">Vol 24h<br>'
        f'<span style="color:#e6edf3;font-size:1.1rem;font-weight:600">'
        f'${format_volume(volume)}</span></div>',
        unsafe_allow_html=True
    )

st.markdown("---")

# ─── TABS ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 Chart Dashboard",
    "⚔️ ICT Strategies",
    "🔬 Backtesting",
    "🔍 Scanner",
    "📓 Trade Journal",
])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1: CHART DASHBOARD
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    with st.spinner("Loading market data..."):
        df = fetch_ohlcv(raw_symbol, timeframe=current_tf, limit=300, exchange_name=current_exchange)

    if df is None or df.empty:
        st.error("⚠️ Could not load market data. Please check your connection or try a different symbol.")
        st.stop()

    df_smc = compute_all_smc(df)

    # Apply active strategy signals if any
    active_strat = st.session_state.get("active_strategy")
    if active_strat and active_strat in STRATEGY_FUNCTIONS:
        df_signals = STRATEGY_FUNCTIONS[active_strat](df.copy())
    else:
        df_signals = None

    # ─── Build Main Chart ─────────────────────────────────────────────────
    num_subplots = 1
    subplot_heights = [0.7]
    subplot_names = ["Price"]
    if show_rsi:
        num_subplots += 1
        subplot_heights.append(0.15)
        subplot_names.append("RSI")
    if show_macd:
        num_subplots += 1
        subplot_heights.append(0.15)
        subplot_names.append("MACD")

    fig = make_subplots(
        rows=num_subplots, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.02,
        row_heights=subplot_heights,
    )

    # ─ Candlesticks
    fig.add_trace(go.Candlestick(
        x=df_smc.index,
        open=df_smc["open"],
        high=df_smc["high"],
        low=df_smc["low"],
        close=df_smc["close"],
        name="Price",
        increasing_line_color="#00d4aa",
        decreasing_line_color="#f44336",
        increasing_fillcolor="#00d4aa",
        decreasing_fillcolor="#f44336",
    ), row=1, col=1)

    # ─ EMAs
    if show_ema and "ema_20" in df_smc.columns:
        for period, color, dash in [(20, "#4fc3f7", "solid"), (50, "#ff9800", "dot"), (200, "#f44336", "dash")]:
            col = f"ema_{period}"
            if col in df_smc.columns:
                fig.add_trace(go.Scatter(
                    x=df_smc.index, y=df_smc[col],
                    name=f"EMA{period}",
                    line=dict(color=color, width=1.2, dash=dash),
                    opacity=0.8,
                ), row=1, col=1)

    # ─ Bollinger Bands
    if show_bb and "bb_upper" in df_smc.columns:
        fig.add_trace(go.Scatter(
            x=df_smc.index, y=df_smc["bb_upper"],
            name="BB Upper", line=dict(color="#8b949e", width=1, dash="dot"), opacity=0.6,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df_smc.index, y=df_smc["bb_lower"],
            name="BB Lower", line=dict(color="#8b949e", width=1, dash="dot"), opacity=0.6,
            fill="tonexty", fillcolor="rgba(139,148,158,0.05)",
        ), row=1, col=1)

    # ─ Order Blocks
    if show_ob:
        ob_bull = df_smc[df_smc["ob_bull"] == True]
        ob_bear = df_smc[df_smc["ob_bear"] == True]

        for idx_row, row in ob_bull.tail(5).iterrows():
            if pd.notna(row.get("ob_bull_high")) and pd.notna(row.get("ob_bull_low")):
                fig.add_hrect(
                    y0=row["ob_bull_low"], y1=row["ob_bull_high"],
                    fillcolor="rgba(0,212,170,0.10)",
                    line_color="rgba(0,212,170,0.4)",
                    line_width=1,
                    annotation_text="Bull OB",
                    annotation_font_color="#00d4aa",
                    annotation_font_size=9,
                    row=1, col=1
                )

        for idx_row, row in ob_bear.tail(5).iterrows():
            if pd.notna(row.get("ob_bear_high")) and pd.notna(row.get("ob_bear_low")):
                fig.add_hrect(
                    y0=row["ob_bear_low"], y1=row["ob_bear_high"],
                    fillcolor="rgba(244,67,54,0.10)",
                    line_color="rgba(244,67,54,0.4)",
                    line_width=1,
                    annotation_text="Bear OB",
                    annotation_font_color="#f44336",
                    annotation_font_size=9,
                    row=1, col=1
                )

    # ─ FVGs
    if show_fvg:
        fvg_bull = df_smc[df_smc["fvg_bull"] == True]
        fvg_bear = df_smc[df_smc["fvg_bear"] == True]

        for idx_row, row in fvg_bull.tail(5).iterrows():
            if pd.notna(row.get("fvg_top")) and pd.notna(row.get("fvg_bottom")):
                fig.add_hrect(
                    y0=row["fvg_bottom"], y1=row["fvg_top"],
                    fillcolor="rgba(0,212,170,0.15)",
                    line_color="rgba(0,212,170,0.6)",
                    line_dash="dash",
                    line_width=1,
                    row=1, col=1
                )

        for idx_row, row in fvg_bear.tail(5).iterrows():
            if pd.notna(row.get("fvg_top")) and pd.notna(row.get("fvg_bottom")):
                fig.add_hrect(
                    y0=row["fvg_bottom"], y1=row["fvg_top"],
                    fillcolor="rgba(244,67,54,0.15)",
                    line_color="rgba(244,67,54,0.6)",
                    line_dash="dash",
                    line_width=1,
                    row=1, col=1
                )

    # ─ Liquidity pools
    if show_liq:
        swing_highs = df_smc[df_smc["swing_high"] == True]
        swing_lows = df_smc[df_smc["swing_low"] == True]

        for idx_row, row in swing_highs.tail(3).iterrows():
            if pd.notna(row.get("liq_high")):
                fig.add_hline(
                    y=row["liq_high"],
                    line_color="rgba(255,193,7,0.5)",
                    line_dash="dash", line_width=1,
                    annotation_text="🎯 Liq High",
                    annotation_font_color="#ffc107",
                    annotation_font_size=9,
                    row=1, col=1,
                )

        for idx_row, row in swing_lows.tail(3).iterrows():
            if pd.notna(row.get("liq_low")):
                fig.add_hline(
                    y=row["liq_low"],
                    line_color="rgba(255,193,7,0.5)",
                    line_dash="dash", line_width=1,
                    annotation_text="🎯 Liq Low",
                    annotation_font_color="#ffc107",
                    annotation_font_size=9,
                    row=1, col=1,
                )

    # ─ BOS / CHoCH arrows
    if show_bos:
        bos_bull = df_smc[df_smc["bos_bull"] == True]
        bos_bear = df_smc[df_smc["bos_bear"] == True]
        choch_bull = df_smc[df_smc["choch_bull"] == True]
        choch_bear = df_smc[df_smc["choch_bear"] == True]

        for name, data, symbol, color, ay in [
            ("BOS↑", bos_bull, "triangle-up", "#00d4aa", -30),
            ("BOS↓", bos_bear, "triangle-down", "#f44336", 30),
            ("CHoCH↑", choch_bull, "triangle-up", "#4fc3f7", -50),
            ("CHoCH↓", choch_bear, "triangle-down", "#ff9800", 50),
        ]:
            if not data.empty:
                fig.add_trace(go.Scatter(
                    x=data.index,
                    y=data["close"],
                    mode="markers+text",
                    name=name,
                    marker=dict(symbol=symbol, size=12, color=color),
                    text=[name.replace("↑", "").replace("↓", "")] * len(data),
                    textposition="top center" if ay < 0 else "bottom center",
                    textfont=dict(size=8, color=color),
                ), row=1, col=1)

    # ─ Session shading
    if show_sessions and len(df_smc) > 0:
        session_colors = {
            (7, 9):   ("rgba(65,105,225,0.07)", "London KZ"),
            (13, 14): ("rgba(0,212,170,0.07)", "NY AM KZ"),
            (14, 15): ("rgba(0,212,170,0.12)", "Silver Bullet"),
            (20, 21): ("rgba(0,212,170,0.07)", "NY PM KZ"),
        }
        # Group by hour for shading
        for (h_start, h_end), (color, label) in session_colors.items():
            mask = (df_smc.index.hour >= h_start) & (df_smc.index.hour < h_end)
            if mask.any():
                session_times = df_smc.index[mask]
                if len(session_times) > 0:
                    fig.add_vrect(
                        x0=session_times[0], x1=session_times[-1],
                        fillcolor=color, line_width=0,
                        annotation_text=label,
                        annotation_font_color="#8b949e",
                        annotation_font_size=8,
                        row=1, col=1,
                    )

    # ─ Signal arrows from strategy
    if df_signals is not None:
        long_sigs = df_signals[df_signals["signal"] == 1]
        short_sigs = df_signals[df_signals["signal"] == -1]

        if not long_sigs.empty:
            fig.add_trace(go.Scatter(
                x=long_sigs.index,
                y=long_sigs["low"] * 0.999,
                mode="markers",
                name="Long Entry",
                marker=dict(symbol="triangle-up", size=16, color="#00d4aa", line=dict(width=2, color="#ffffff")),
            ), row=1, col=1)

        if not short_sigs.empty:
            fig.add_trace(go.Scatter(
                x=short_sigs.index,
                y=short_sigs["high"] * 1.001,
                mode="markers",
                name="Short Entry",
                marker=dict(symbol="triangle-down", size=16, color="#f44336", line=dict(width=2, color="#ffffff")),
            ), row=1, col=1)

    # ─ RSI subplot
    row_offset = 2
    if show_rsi and "rsi" in df_smc.columns:
        fig.add_trace(go.Scatter(
            x=df_smc.index, y=df_smc["rsi"],
            name="RSI", line=dict(color="#b39ddb", width=1.5),
        ), row=row_offset, col=1)
        fig.add_hline(y=70, line_color="#f44336", line_dash="dot", line_width=1, row=row_offset, col=1)
        fig.add_hline(y=30, line_color="#00d4aa", line_dash="dot", line_width=1, row=row_offset, col=1)
        fig.add_hrect(y0=30, y1=70, fillcolor="rgba(179,157,219,0.05)", row=row_offset, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100], row=row_offset, col=1)
        row_offset += 1

    # ─ MACD subplot
    if show_macd and "macd" in df_smc.columns:
        colors = ["#00d4aa" if v >= 0 else "#f44336" for v in df_smc["macd_hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=df_smc.index, y=df_smc["macd_hist"],
            name="MACD Hist", marker_color=colors, opacity=0.7,
        ), row=row_offset, col=1)
        fig.add_trace(go.Scatter(
            x=df_smc.index, y=df_smc["macd"],
            name="MACD", line=dict(color="#4fc3f7", width=1.2),
        ), row=row_offset, col=1)
        fig.add_trace(go.Scatter(
            x=df_smc.index, y=df_smc["macd_signal"],
            name="Signal", line=dict(color="#ff9800", width=1.2),
        ), row=row_offset, col=1)
        fig.update_yaxes(title_text="MACD", row=row_offset, col=1)

    # ─ Chart layout
    fig.update_layout(
        plot_bgcolor="#0d1117",
        paper_bgcolor="#0d1117",
        font=dict(color="#e6edf3", size=11),
        xaxis_rangeslider_visible=False,
        legend=dict(
            bgcolor="#161b22", border_color="#21262d",
            borderwidth=1, font=dict(size=10),
            orientation="h", y=1.02,
        ),
        height=650 if (show_rsi or show_macd) else 520,
        margin=dict(l=10, r=10, t=40, b=10),
        hovermode="x unified",
        xaxis=dict(
            gridcolor="#21262d",
            zerolinecolor="#21262d",
        ),
        yaxis=dict(
            gridcolor="#21262d",
            zerolinecolor="#21262d",
            side="right",
        ),
    )

    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

    # ─ Market Info Cards
    col1, col2, col3, col4, col5 = st.columns(5)

    last_row = df_smc.iloc[-1]
    structure = "Bullish 📈" if (last_row.get("ema_20", 0) or 0) > (last_row.get("ema_50", 0) or 0) else "Bearish 📉"

    with col1:
        st.metric("Structure", structure)
    with col2:
        rsi_val = df_smc["rsi"].iloc[-1] if "rsi" in df_smc.columns else 0
        rsi_label = "Overbought" if rsi_val > 70 else ("Oversold" if rsi_val < 30 else "Neutral")
        st.metric("RSI", f"{rsi_val:.1f}", rsi_label)
    with col3:
        atr_val = df_smc["atr"].iloc[-1] if "atr" in df_smc.columns else 0
        st.metric("ATR", format_price(atr_val))
    with col4:
        in_discount = last_row.get("in_discount", False)
        zone = "Discount ✅" if in_discount else "Premium 🔺"
        st.metric("Zone", zone)
    with col5:
        ob_active = last_row.get("ob_bull", False) or last_row.get("ob_bear", False)
        fvg_active = last_row.get("fvg_bull", False) or last_row.get("fvg_bear", False)
        st.metric("ICT Setup", "🎯 Active" if (ob_active or fvg_active) else "Waiting")


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2: ICT STRATEGIES
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("## ⚔️ Built-in ICT/SMC Strategies")
    st.markdown("Select a strategy to view its rules and apply signals to the chart.")

    for strat_key, strat_info in STRATEGIES.items():
        with st.expander(f"{strat_info['name']}", expanded=False):
            col_info, col_btn = st.columns([4, 1])

            with col_info:
                st.markdown(f"**{strat_info['description']}**")
                st.markdown(f"🕐 **Session:** {strat_info['session']} | ⏱️ **Timeframe:** {strat_info['timeframe']}")

                st.markdown("#### 📥 Entry Rules")
                for rule in strat_info["entry_rules"]:
                    st.markdown(f"  {rule}")

                st.markdown("#### 📤 Exit Rules")
                for rule in strat_info["exit_rules"]:
                    st.markdown(f"  {rule}")

            with col_btn:
                st.markdown("<br><br>", unsafe_allow_html=True)
                if st.button(f"Apply to Chart", key=f"apply_{strat_key}"):
                    st.session_state["active_strategy"] = strat_key
                    st.success(f"✅ {strat_info['name']} applied! Switch to Chart tab to see signals.")

    active = st.session_state.get("active_strategy")
    if active:
        st.info(f"🎯 Active Strategy: **{STRATEGIES[active]['name']}** — visible on Chart tab")
        if st.button("Clear Strategy"):
            st.session_state["active_strategy"] = None
            st.rerun()


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3: BACKTESTING
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("## 🔬 Strategy Backtester")

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        bt_strategy = st.selectbox("Strategy", list(STRATEGIES.keys()),
                                   format_func=lambda x: STRATEGIES[x]["name"])
    with col_cfg2:
        bt_capital = st.number_input("Initial Capital ($)", value=10000, min_value=100, step=500)
    with col_cfg3:
        bt_risk = st.slider("Risk per Trade (%)", min_value=0.5, max_value=5.0, value=2.0, step=0.5)

    col_bt1, col_bt2 = st.columns([3, 1])
    with col_bt2:
        bt_limit = st.selectbox("Data Points", [200, 500, 1000], index=1)

    with col_bt1:
        run_bt = st.button("▶️ Run Backtest", type="primary", use_container_width=True)

    if run_bt:
        with st.spinner("Running backtest..."):
            bt_df = fetch_ohlcv(raw_symbol, timeframe=current_tf, limit=bt_limit, exchange_name=current_exchange)

            if bt_df is not None and not bt_df.empty:
                strat_fn = STRATEGY_FUNCTIONS.get(bt_strategy)
                if strat_fn:
                    bt_signals = strat_fn(bt_df.copy())
                    results = run_backtest(bt_df, bt_signals, initial_capital=bt_capital, risk_per_trade=bt_risk/100)

                    if results.get("success"):
                        # Stats row
                        st.markdown("### 📊 Performance Summary")
                        m1, m2, m3, m4, m5, m6 = st.columns(6)
                        m1.metric("Total Return", f"{results['total_return']:.2f}%",
                                  delta_color="normal")
                        m2.metric("Win Rate", f"{results['win_rate']:.1f}%")
                        m3.metric("Max Drawdown", f"{results['max_drawdown']:.2f}%",
                                  delta_color="inverse")
                        m4.metric("Total Trades", results["total_trades"])
                        m5.metric("Profit Factor", f"{results['profit_factor']:.2f}")
                        m6.metric("Final Equity", f"${results.get('final_equity', bt_capital):,.2f}")

                        # Equity curve
                        if "equity_curve" in results and results["equity_curve"] is not None:
                            st.markdown("### 📈 Equity Curve")
                            eq_fig = plot_equity_curve(results["equity_curve"], symbol=st.session_state["selected_symbol"])
                            st.plotly_chart(eq_fig, use_container_width=True)

                        # Signal count
                        n_signals = (bt_signals["signal"] != 0).sum()
                        st.info(f"📍 {n_signals} signals detected on {len(bt_df)} candles of {current_tf} data")
                    else:
                        st.error(f"Backtest failed: {results.get('error', 'Unknown error')}")
            else:
                st.error("Could not fetch data for backtest.")

    else:
        st.info("👆 Configure your backtest parameters above and click **Run Backtest** to start.")


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4: SCANNER
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("## 🔍 Best Trades of the Day")
    st.markdown("Scan 50+ Bybit perpetuals using ICT/SMC confluence scoring and session filters.")

    col_scan1, col_scan2, col_scan3 = st.columns([2, 1, 1])
    with col_scan1:
        scan_tf = st.selectbox("Scanner Timeframe", ["15m", "1h", "4h"], index=1, key="scan_tf")
    with col_scan2:
        scan_n = st.slider("Max Symbols", 10, 50, 30, key="scan_n")
    with col_scan3:
        min_score = st.slider("Min Score %", 20, 80, 40, key="min_score")

    # Giant scan button
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔍 SCAN BEST TRADES NOW", type="primary", use_container_width=True):
        with st.spinner(f"Scanning {scan_n} Bybit perpetuals... This may take 30–60 seconds."):
            symbols_to_scan = TOP_BYBIT_SYMBOLS[:scan_n]
            raw_results = run_scanner(
                symbols=symbols_to_scan,
                timeframe=scan_tf,
                exchange=current_exchange,
                max_symbols=scan_n
            )

            if not raw_results.empty:
                filtered = raw_results[raw_results["score"] >= min_score]
                st.session_state["scan_results"] = filtered
            else:
                st.session_state["scan_results"] = pd.DataFrame()
                st.warning("No results found. Market may be quiet or connection issue.")

    # Display results
    if st.session_state.get("scan_results") is not None:
        results_df = st.session_state["scan_results"]

        if results_df.empty:
            st.warning("⚠️ No high-confidence setups found. Try lowering the minimum score or scanning more symbols.")
        else:
            st.success(f"✅ Found **{len(results_df)} setups** matching your criteria!")
            st.markdown("### 🏆 Top Ranked Setups")

            # Display each result as a card
            for i, (_, row) in enumerate(results_df.head(10).iterrows()):
                dir_color = "#00d4aa" if row["direction"] == "LONG" else "#f44336"
                dir_emoji = "🟢" if row["direction"] == "LONG" else "🔴"

                with st.container():
                    col_rank, col_sym, col_dir, col_score, col_entry, col_sl, col_tp1, col_tp2, col_rr, col_action = st.columns(
                        [0.5, 1.5, 1, 1, 1.2, 1.2, 1.2, 1.2, 0.8, 1]
                    )

                    col_rank.markdown(f"**#{i+1}**")
                    col_sym.markdown(f"**{row['symbol']}**")
                    col_dir.markdown(
                        f'<span style="color:{dir_color};font-weight:700">{dir_emoji} {row["direction"]}</span>',
                        unsafe_allow_html=True
                    )
                    col_score.markdown(
                        f'<span style="color:{dir_color};font-weight:700">{row["score"]}%</span>',
                        unsafe_allow_html=True
                    )
                    col_entry.markdown(f"`{format_price(row['entry'])}`")
                    col_sl.markdown(f'<span style="color:#f44336">`{format_price(row["sl"])}`</span>', unsafe_allow_html=True)
                    col_tp1.markdown(f'<span style="color:#00d4aa">`{format_price(row["tp1"])}`</span>', unsafe_allow_html=True)
                    col_tp2.markdown(f'<span style="color:#4fc3f7">`{format_price(row["tp2"])}`</span>', unsafe_allow_html=True)
                    col_rr.markdown(f"**{row['rr']}:1**")

                    if col_action.button("📈 Load", key=f"load_{i}_{row['symbol']}"):
                        st.session_state["selected_symbol"] = row["symbol"]
                        st.rerun()

                # Reasons
                with st.expander(f"📋 Why {row['symbol']}?", expanded=False):
                    for reason in row.get("reasons", []):
                        st.markdown(f"  {reason}")

                st.divider()

            # Table view
            st.markdown("### 📊 Full Results Table")
            display_df = format_scanner_results(results_df)
            st.dataframe(display_df, use_container_width=True, hide_index=False)
    else:
        st.markdown("""
        <div style="text-align:center;padding:60px;color:#8b949e">
            <div style="font-size:4rem">🔍</div>
            <h3 style="color:#e6edf3">Ready to Scan</h3>
            <p>Click the button above to scan Bybit perpetuals for the best ICT setups.</p>
            <p>The scanner evaluates: Order Blocks, FVGs, BOS/CHoCH, Session timing, RSI, and EMA confluence.</p>
        </div>
        """, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 5: TRADE JOURNAL
# ──────────────────────────────────────────────────────────────────────────────
with tab5:
    st.markdown("## 📓 Trade Journal")

    col_j1, col_j2 = st.columns([2, 3])

    with col_j1:
        st.markdown("### ➕ Log a Trade")
        with st.form("new_trade_form"):
            j_symbol = st.text_input("Symbol", value=st.session_state.get("selected_symbol", "BTCUSDT"))
            j_dir = st.selectbox("Direction", ["LONG", "SHORT"])
            j_strategy = st.selectbox("Strategy", [s["name"] for s in STRATEGIES.values()])
            j_entry = st.number_input("Entry Price", min_value=0.0, value=float(ticker_data.get("price", 0)), format="%.6f")
            j_sl = st.number_input("Stop Loss", min_value=0.0, format="%.6f")
            j_tp = st.number_input("Take Profit", min_value=0.0, format="%.6f")
            j_size = st.number_input("Position Size ($)", min_value=0.0, value=100.0)
            j_outcome = st.selectbox("Outcome", ["open", "win", "loss", "breakeven"])
            j_pnl = st.number_input("PnL ($)", value=0.0)
            j_notes = st.text_area("Notes", height=80)
            submitted = st.form_submit_button("📝 Log Trade", use_container_width=True)

            if submitted and j_entry > 0:
                add_trade(
                    symbol=j_symbol,
                    direction=j_dir,
                    entry=j_entry,
                    sl=j_sl,
                    tp=j_tp,
                    size=j_size,
                    notes=j_notes,
                    strategy=j_strategy,
                    outcome=j_outcome,
                    pnl=j_pnl,
                )
                st.success("✅ Trade logged!")

    with col_j2:
        # Position Size Calculator
        st.markdown("### 🧮 Position Size Calculator")
        with st.container():
            pc1, pc2 = st.columns(2)
            with pc1:
                calc_balance = st.number_input("Account Balance ($)", value=10000, min_value=100, key="calc_bal")
                calc_risk = st.slider("Risk %", 0.5, 5.0, 2.0, 0.5, key="calc_risk")
            with pc2:
                calc_entry = st.number_input("Entry Price", value=float(ticker_data.get("price", 1)), format="%.6f", key="calc_entry")
                calc_sl = st.number_input("Stop Loss Price", format="%.6f", key="calc_sl")

            if calc_entry > 0 and calc_sl > 0 and calc_entry != calc_sl:
                pos = calculate_position_size(calc_balance, calc_risk, calc_entry, calc_sl)
                if "error" not in pos:
                    pm1, pm2, pm3, pm4 = st.columns(4)
                    pm1.metric("Risk Amount", f"${pos['risk_amount']:.2f}")
                    pm2.metric("Contracts", f"{pos['contracts']:.4f}")
                    pm3.metric("Position Value", f"${pos['position_value']:.2f}")
                    pm4.metric("SL Distance", f"{pos['distance_pct']:.3f}%")

        # Journal stats & history
        st.markdown("### 📊 Journal Statistics")
        journal = load_journal()
        stats = get_journal_stats(journal)

        if stats:
            js1, js2, js3, js4 = st.columns(4)
            js1.metric("Total Trades", stats.get("total_trades", 0))
            js2.metric("Win Rate", f"{stats.get('win_rate', 0):.1f}%")
            js3.metric("Total PnL", f"${stats.get('total_pnl', 0):.2f}")
            js4.metric("Closed Trades", stats.get("closed_trades", 0))

        if journal:
            st.markdown("### 📜 Trade History")
            journal_df = pd.DataFrame(journal)
            display_cols = ["date", "symbol", "direction", "entry", "sl", "tp", "outcome", "pnl", "rr", "notes"]
            available = [c for c in display_cols if c in journal_df.columns]
            st.dataframe(journal_df[available], use_container_width=True, hide_index=True)

            if st.button("🗑️ Clear Journal", type="secondary"):
                save_journal([])
                st.rerun()
        else:
            st.info("📝 No trades logged yet. Use the form on the left to log your first trade.")


# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;color:#8b949e;font-size:0.8rem">'
    '⚠️ For educational purposes only. Not financial advice. '
    'ICT Crypto Terminal — Bybit USDT Perpetuals — ICT/SMC Methodology'
    '</div>',
    unsafe_allow_html=True
)
