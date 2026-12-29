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

st.title("🧠 Behavioral Guardrail & Mood Check")
st.caption(
    "Measures everyday market fear, crowd excitement, big-money buying pressure, and interest rate stress "
    "to help you avoid emotional mistakes. Does not read breaking news, earnings, or company fundamentals."
)

# Clear on-page rule for single-ticker input
st.info("📌 **Rule:** Enter **ONLY ONE** stock symbol at a time (for example: `KO`, `AAPL`, `SPY`, or `D05.SI`).")

# ---------------------------------------------------------
# User Input & Single Action Button
# ---------------------------------------------------------
ticker_input = st.text_input(
    label="Enter One Stock Symbol (Single Ticker Only)",
    value="KO",
    max_chars=15,
    help="Type one stock ticker symbol without spaces, commas, or multiple symbols."
)

run_button = st.button("Check Market Mood & Behavioral Risk", type="primary", use_container_width=True)

# ---------------------------------------------------------
# Core Model & 12-Parameter Behavioral Logic
# ---------------------------------------------------------
def analyze_ticker(ticker: str):
    tickers_to_fetch = list(set([ticker, "SPY", "^VIX", "^TNX"]))
    raw = yf.download(tickers_to_fetch, period="3y", interval="1d", progress=False)

    if raw.empty or "Close" not in raw or ticker not in raw["Close"].columns:
        return None, f"Could not find valid price data for '{ticker}'. Please check the symbol and try again."

    close_df = raw["Close"]
    vol_df = raw["Volume"]

    df = pd.DataFrame({
        "close": close_df[ticker],
        "volume": vol_df[ticker],
        "spy_close": close_df["SPY"],
        "vix": close_df["^VIX"],
        "tnx": close_df["^TNX"]
    }).ffill().dropna()

    if len(df) < 60:
        return None, f"Not enough historical data for '{ticker}' to run the 3-year behavioral check."

    # 1. Price Momentum & Trend Parameters (4 features)
    df["ret_1d"] = df["close"].pct_change(1)
    df["ret_5d"] = df["close"].pct_change(5)
    df["ret_21d"] = df["close"].pct_change(21)
    df["sma_ratio"] = df["close"].rolling(10).mean() / df["close"].rolling(20).mean()

    # 2. Stock Price Swings & Crowd Excitement / Panic (2 features)
    df["volatility"] = df["ret_1d"].rolling(15).std()
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # 3. Trading Activity & Big-Money Buying Pressure (2 features)
    df["vol_ratio"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    signed_vol = np.sign(df["ret_1d"]).fillna(0) * df["volume"]
    obv = signed_vol.cumsum()
    df["obv_trend"] = (obv - obv.rolling(10).mean()) / (df["volume"].rolling(10).mean() + 1e-9)

    # 4. Stock Strength vs. Overall Market (1 feature)
    df["spy_ret_5d"] = df["spy_close"].pct_change(5)
    df["rel_strength_5d"] = df["ret_5d"] - df["spy_ret_5d"]

    # 5. Broad Market Fear & Interest Rate Stress (3 features)
    df["vix_ret_5d"] = df["vix"].pct_change(5)
    df["vix_ratio"] = df["vix"] / df["vix"].rolling(20).mean()
    df["tnx_diff_5d"] = df["tnx"].diff(5)

    df = df.dropna()

    feature_cols = [
        "ret_1d", "ret_5d", "ret_21d", "sma_ratio",
        "volatility", "rsi", "vol_ratio", "obv_trend",
        "rel_strength_5d", "vix_ret_5d", "vix_ratio", "tnx_diff_5d"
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

    # Extract Latest Behavioral Readings
    rsi_val = float(latest_row["rsi"])
    vix_val = float(latest_row["vix"])
    vix_ratio_val = float(latest_row["vix_ratio"])
    tnx_diff_val = float(latest_row["tnx_diff_5d"])
    vol_val = float(latest_row["volatility"]) * 100.0
    vol_ratio_val = float(latest_row["vol_ratio"])
    obv_trend_val = float(latest_row["obv_trend"])
    rel_strength_val = float(latest_row["rel_strength_5d"]) * 100.0
    sma_ratio_val = float(latest_row["sma_ratio"])
    pred_21d_pct = forecasts["1 Month (21 Days)"][1]

    # Plain-English Behavioral Risk Evaluation ("Should we worry?")
    worry_flags = []
    if vix_val >= 25 or vix_ratio_val >= 1.20:
        worry_flags.append("Overall market fear is jumping well above normal levels.")
    if rsi_val >= 70:
        worry_flags.append("Crowd excitement is overheated (fear of missing out). High risk of a short-term pullback.")
    elif rsi_val <= 30:
        worry_flags.append("Heavy panic selling in this stock. The crowd is rushing for the exits.")
    if tnx_diff_val >= 0.20:
        worry_flags.append("Interest rate pressure spiked over the past week, which often drags down stock prices.")
    if vol_ratio_val >= 1.80 and float(latest_row["ret_1d"]) < 0:
        worry_flags.append("Unusually high trading volume on a down day, showing strong selling pressure.")
    if obv_trend_val < -2.0:
        worry_flags.append("Money flow shows steady selling pressure behind recent price moves.")
    if pred_21d_pct <= -3.0:
        worry_flags.append("Historical patterns point to downward drag over the next month.")

    if len(worry_flags) >= 2 or vix_val >= 28:
        status = "HIGH WORRY"
        summary = "High Emotional & Market Stress: Fear or crowd extremes are elevated. Avoid investing all at once—split your buying into smaller steps."
    elif len(worry_flags) == 1:
        status = "MODERATE CAUTION"
        summary = "Mild Caution: One warning sign is active. Stick to your research plan and avoid chasing sudden price jumps."
    else:
        status = "NO WORRY"
        summary = "Calm Market Mood: Fear, interest rate pressure, and crowd behavior are steady. Safe to follow your normal investment sizing."

    return {
        "ticker": ticker,
        "last_date": last_date,
        "current_price": current_price,
        "forecasts": forecasts,
        "rsi": rsi_val,
        "vix": vix_val,
        "vix_ratio": vix_ratio_val,
        "tnx_diff": tnx_diff_val,
        "volatility": vol_val,
        "vol_ratio": vol_ratio_val,
        "obv_trend": obv_trend_val,
        "rel_strength": rel_strength_val,
        "sma_ratio": sma_ratio_val,
        "status": status,
        "summary": summary,
        "flags": worry_flags
    }, None

# ---------------------------------------------------------
# Execution & Display Output
# ---------------------------------------------------------
if run_button:
    clean_ticker = ticker_input.strip().upper()

    if not clean_ticker:
        st.warning("Please enter one stock symbol first.")
    elif any(sep in clean_ticker for sep in [" ", ",", ";", "/", "&", "+"]):
        st.error("❌ Multiple symbols detected. Please enter **ONLY ONE** stock symbol at a time (for example: `KO`).")
    else:
        currency_prefix = "S$" if clean_ticker.endswith(".SI") else "$"

        with st.spinner(f"Checking market fear, crowd behavior, and 12 historical signals for {clean_ticker}..."):
            result, error_msg = analyze_ticker(clean_ticker)

        if error_msg:
            st.error(error_msg)
        else:
            st.divider()
            st.subheader(f"Behavioral Verdict for {result['ticker']} (As of {result['last_date']})")

            if result["status"] == "NO WORRY":
                st.success(f"**{result['status']}** — {result['summary']}")
            elif result["status"] == "MODERATE CAUTION":
                st.warning(f"**{result['status']}** — {result['summary']}")
            else:
                st.error(f"**{result['status']}** — {result['summary']}")

            if result["flags"]:
                st.markdown("**What to Watch Out For Right Now:**")
                for flag in result["flags"]:
                    st.markdown(f"- {flag}")

            st.markdown("### Everyday Crowd Mood Gauges")
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Current Price", f"{currency_prefix}{result['current_price']:.2f}")

            mood_label = "Overheated" if result["rsi"] >= 70 else ("Panicking" if result["rsi"] <= 30 else "Balanced")
            g2.metric("Crowd Excitement", f"{result['rsi']:.0f} / 100", delta=mood_label, delta_color="off")

            fear_label = "Spiking" if result["vix_ratio"] >= 1.2 else "Normal"
            g3.metric("Market Fear Level", f"{result['vix_ratio']:.2f}x", delta=fear_label, delta_color="off")

            vol_label = "Heavy Activity" if result["vol_ratio"] >= 1.5 else "Normal Activity"
            g4.metric("Trading Volume", f"{result['vol_ratio']:.2f}x", delta=vol_label, delta_color="off")

            st.markdown("### Historical Pattern Price Baseline")
            f_data = []
            for horizon, (price, pct) in result["forecasts"].items():
                f_data.append({
Use code with caution.
"Timeframe": horizon,
"Baseline Price": f"{currency_prefix}{price:.2f}",
"Expected Move": f"{pct:+.2f}%"
})
st.table(pd.DataFrame(f_data))
with st.expander("View All 12 Behavioral & Market Signals Checked"):
st.markdown(
f"""
- Short-Term Price Moves: 1-day, 1-week, and 1-month price changes
- Trend Direction: {result['sma_ratio']:.3f} (10-day average price vs. 20-day average price)
- Daily Price Chop: {result['volatility']:.2f}% average daily swing over 15 days
- Crowd Excitement / Panic Score: {result['rsi']:.1f} out of 100 (above 70 = overheated; below 30 = panic)
- Trading Activity Spike: {result['vol_ratio']:.2f}x compared to 20-day average volume
- Big-Money Buying vs. Selling Flow: {result['obv_trend']:+.2f} (positive = accumulation; negative = distribution)
- Performance vs. Overall Market (1 Week): {result['rel_strength']:+.2f}% ahead or behind the broad market
- Market Fear Level & 5-Day Fear Change: {result['vix_ratio']:.2f}x of normal fear (raw fear index: {result['vix']:.1f})
- Interest Rate Stress (5-Day Change): {result['tnx_diff']:+.3f} shift in 10-year bond yields
"""
)
st.caption(
"Guardrail Reminder: Treat this output strictly as a behavioral and historical baseline—not a guaranteed future price. "
"Always combine it with your business valuation and position-sizing rules."
)
