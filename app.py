import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Behavioral Guardrail Agent",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Behavioral Guardrail & Regime Check")
st.caption(
    "Quantitative baseline measuring crowd momentum, market fear (^VIX), "
    "and rate pressure (^TNX). Does not read breaking news, earnings, or fundamentals."
)

# ---------------------------------------------------------
# User Input & Single Action Button
# ---------------------------------------------------------
ticker_input = st.text_input(
    label="Enter One Stock Ticker Symbol (e.g., KO, AAPL, SPY, D05.SI)",
    value="KO",
    max_chars=15
)

run_button = st.button("Run Behavioral & Regime Check", type="primary", use_container_width=True)

# ---------------------------------------------------------
# Core Model & Behavioral Logic
# ---------------------------------------------------------
def analyze_ticker(ticker: str):
    # Fetch 3 years of target stock + macro fear (^VIX) + yields (^TNX)
    raw = yf.download([ticker, "^VIX", "^TNX"], period="3y", interval="1d", progress=False)["Close"]
    
    if raw.empty or ticker not in raw.columns:
        return None, f"Could not find valid price data for '{ticker}'. Please check the ticker symbol."

    df = pd.DataFrame({
        "close": raw[ticker],
        "vix": raw["^VIX"],
        "tnx": raw["^TNX"]
    }).ffill().dropna()

    if len(df) < 60:
        return None, f"Not enough historical data for '{ticker}' to run the 3-year behavioral model."

    # Engineer Multi-Factor Features
    df["ret_1d"] = df["close"].pct_change(1)
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_21d"] = df["close"].pct_change(21)
    df["sma_ratio"] = df["close"].rolling(10).mean() / df["close"].rolling(20).mean()
    df["volatility"] = df["ret_1d"].rolling(15).std()
    df["vix_ret_5d"] = df["vix"].pct_change(5)
    df["vix_ratio"] = df["vix"] / df["vix"].rolling(20).mean()
    df["tnx_diff_5d"] = df["tnx"].diff(5)

    # 14-day RSI (Herd Momentum Gauge)
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    df = df.dropna()

    feature_cols = [
        "ret_1d", "ret_5d", "ret_21d", "sma_ratio",
        "volatility", "vix_ret_5d", "vix_ratio", "tnx_diff_5d", "rsi"
    ]

    latest_row = df.iloc[-1]
    latest_X = df[feature_cols].iloc[[-1]]
    current_price = float(latest_row["close"])
    last_date = df.index[-1].strftime("%Y-%m-%d")

    # Train Random Forest for 1D, 5D, and 21D Horizons
    horizons = {
        "Tomorrow (1 Day)": 1,
        "1 Week (5 Days)": 5,
        "1 Month (21 Days)": 21
    }
    forecasts = {}

    for label, days in horizons.items():
        df_h = df.copy()
        df_h["target"] = df_h["close"].shift(-days) / df_h["close"] - 1.0
        train_df = df_h.dropna()

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=4,
            random_state=42
        )
        model.fit(train_df[feature_cols], train_df["target"])

        pred_ret = float(model.predict(latest_X)[0])
        pred_price = current_price * (1.0 + pred_ret)
        forecasts[label] = (pred_price, pred_ret * 100.0)

    # Behavioral Regime Evaluation ("Should we worry?")
    rsi_val = float(latest_row["rsi"])
    vix_val = float(latest_row["vix"])
    vix_ratio_val = float(latest_row["vix_ratio"])
    tnx_diff_val = float(latest_row["tnx_diff_5d"])
    pred_21d_pct = forecasts["1 Month (21 Days)"][1]

    worry_flags = []
    if vix_val >= 25 or vix_ratio_val >= 1.20:
        worry_flags.append("Elevated market fear (VIX is spiking above its 20-day average).")
    if rsi_val >= 70:
        worry_flags.append("Crowd FOMO / Overbought territory (14-day RSI > 70). High risk of short-term pullback.")
    elif rsi_val <= 30:
        worry_flags.append("Panic selling / Oversold territory (14-day RSI < 30). Crowd is capitulating.")
    if tnx_diff_val >= 0.20:
        worry_flags.append("Bond yields (^TNX) jumped sharply over the past week, creating macro liquidity pressure.")
    if pred_21d_pct <= -3.0:
        worry_flags.append("Historical pattern baseline points to downside drag over the next 21 trading days.")

    if len(worry_flags) >= 2 or vix_val >= 28:
        status = "HIGH WORRY"
        summary = "High Behavioral Stress: Market fear or momentum extremes are elevated. Do not lump-sum; split entries into tranches."
    elif len(worry_flags) == 1:
        status = "MODERATE CAUTION"
        summary = "Mild Behavioral Caution: One stress or FOMO signal is active. Stick to your fundamental plan and avoid chasing."
    else:
        status = "NO WORRY"
        summary = "Calm Behavioral Regime: Volatility, yields, and crowd momentum are normal. Safe to follow your allocation sizing."

    return {
        "ticker": ticker,
        "last_date": last_date,
        "current_price": current_price,
        "forecasts": forecasts,
        "rsi": rsi_val,
        "vix": vix_val,
        "vix_ratio": vix_ratio_val,
        "status": status,
        "summary": summary,
        "flags": worry_flags
    }, None

# ---------------------------------------------------------
# Execution & Display Output
# ---------------------------------------------------------
if run_button:
    clean_ticker = ticker_input.strip().upper()

    # Enforce strictly ONE ticker symbol
    if not clean_ticker:
        st.warning("Please enter a ticker symbol first.")
    elif any(sep in clean_ticker for sep in [" ", ",", ";", "/"]):
        st.error("Please enter only ONE ticker symbol at a time (e.g., KO).")
    else:
        with st.spinner(f"Analyzing crowd behavior and 3-year macro patterns for {clean_ticker}..."):
            result, error_msg = analyze_ticker(clean_ticker)

        if error_msg:
            st.error(error_msg)
        else:
            st.divider()
            st.subheader(f"Behavioral Verdict for {result['ticker']} (As of {result['last_date']})")

            # 1. Behavioral "Should We Worry?" Banner
            if result["status"] == "NO WORRY":
                st.success(f"**{result['status']}** — {result['summary']}")
            elif result["status"] == "MODERATE CAUTION":
                st.warning(f"**{result['status']}** — {result['summary']}")
            else:
                st.error(f"**{result['status']}** — {result['summary']}")

            if result["flags"]:
                st.markdown("**Active Behavioral Signals:**")
                for flag in result["flags"]:
                    st.markdown(f"- {flag}")

            # 2. Crowd Psychology Gauges
            st.markdown("### Crowd Psychology Gauges")
            g1, g2, g3 = st.columns(3)
            g1.metric("Current Price", f"${result['current_price']:.2f}")
            g2.metric("14-Day RSI (Herd Mood)", f"{result['rsi']:.1f}", help="Above 70 = FOMO/Overbought | Below 30 = Panic/Oversold")
            g3.metric("VIX Fear Ratio", f"{result['vix_ratio']:.2f}x", help="Above 1.20x means market fear is spiking above normal")

            # 3. Quantitative Baseline Table
            st.markdown("### Quantitative Price Baseline")
            f_data = []
            for horizon, (price, pct) in result["forecasts"].items():
                f_data.append({
                    "Horizon": horizon,
                    "Baseline Price": f"${price:.2f}",
                    "Expected Move": f"{pct:+.2f}%"
                })
            st.table(pd.DataFrame(f_data))

            st.info(
                "**Guardrail Reminder:** Treat this output strictly as a behavioral and quantitative baseline, "
                "not a guaranteed future price. Always pair it with your Fundamental Valuation and Allocation Sizing agents."
            )
