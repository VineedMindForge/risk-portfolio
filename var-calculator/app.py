import streamlit as st
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Portfolio Risk Analyzer", layout="wide")

st.title("Portfolio Risk Analyzer")

# =========================
# PORTFOLIO INPUT (ROW STYLE)
# =========================
st.subheader("Portfolio Setup")
st.caption("Enter ticker symbols and adjust their allocation.")

tickers = []
weights = []

defaults = ["AAPL", "MSFT", "TSLA"]

for i in range(3):
    col1, col2 = st.columns([2, 3])

    with col1:
        ticker = st.text_input(f"Stock {i+1}", defaults[i], key=f"ticker_{i}")

    with col2:
        weight = st.slider(
            "Allocation",
            0.0, 1.0,
            1.0/3,
            key=f"weight_{i}"
        )

    if ticker.strip():
        tickers.append(ticker.strip().upper())
        weights.append(weight)

# Remove duplicates safely
unique_tickers = []
unique_weights = []

for t, w in zip(tickers, weights):
    if t not in unique_tickers:
        unique_tickers.append(t)
        unique_weights.append(w)

tickers = unique_tickers
weights = np.array(unique_weights)

# Validation
if len(tickers) == 0:
    st.error("Please enter at least one ticker.")
    st.stop()

if weights.sum() == 0:
    st.error("At least one allocation must be greater than zero.")
    st.stop()

# Normalize weights
weights = weights / weights.sum()

st.markdown("**Normalized Allocation:**")
for t, w in zip(tickers, weights):
    st.write(f"{t}: {w:.2%}")

# =========================
# SETTINGS
# =========================
st.subheader("Time Horizon")

period = st.selectbox(
    "Select how much historical data to analyze",
    ["1y", "2y", "5y"],
    index=2
)

st.caption("More data generally provides more stable estimates, but may include older market conditions.")

confidence_level = st.selectbox(
    "Select confidence level",
    [0.95, 0.99]
)

# =========================
# DATA FETCH
# =========================
with st.spinner("Fetching market data..."):
    data = yf.download(tickers, period=period)["Close"]

if data.isna().all().any():
    st.error("Some tickers failed to load. Please check the symbols.")
    st.stop()

returns = data.pct_change().dropna()
portfolio_returns = returns.dot(weights)

# =========================
# MONTHLY RETURNS (COMPOUNDED)
# =========================
monthly_returns = (1 + portfolio_returns).rolling(21).apply(np.prod, raw=True) - 1
monthly_returns = monthly_returns.dropna()

# =========================
# RISK CALCULATION
# =========================
var_1m = np.percentile(monthly_returns, (1 - confidence_level) * 100)
cvar_1m = monthly_returns[monthly_returns <= var_1m].mean()

# =========================
# RESULTS LAYOUT (LEFT + RIGHT)
# =========================
st.subheader("Results")

left, right = st.columns([1, 1])

# LEFT SIDE → TEXT
with left:
    st.subheader("Risk Interpretation")

    confidence_pct = int(confidence_level * 100)
    tail_pct = int((1 - confidence_level) * 100)

    st.write(
        f"There is approximately a **{tail_pct}% chance** that the portfolio could "
        f"lose more than **{abs(var_1m):.2%}** over a one-month period."
    )

    st.write(
        f"In those scenarios, the **average loss** is around **{abs(cvar_1m):.2%}**."
    )

# RIGHT SIDE → CHART
with right:
    st.subheader("Return Distribution")

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.hist(monthly_returns, bins=100, alpha=0.7)

    ax.axvline(var_1m, color='red', label='Loss threshold')
    ax.axvline(cvar_1m, color='black', linestyle='--', label='Average extreme loss')

    ymax = ax.get_ylim()[1]
    x_range = monthly_returns.max() - monthly_returns.min()
    offset = 0.05 * x_range

    # VaR annotation
    ax.annotate(
        f"{var_1m:.2%}",
        xy=(var_1m, ymax * 0.6),
        xytext=(var_1m - offset, ymax * 0.85),
        arrowprops=dict(facecolor='red', arrowstyle='->'),
        color='red',
        ha='right'
    )

    # CVaR annotation
    ax.annotate(
        f"{cvar_1m:.2%}",
        xy=(cvar_1m, ymax * 0.5),
        xytext=(cvar_1m - offset, ymax * 0.65),
        arrowprops=dict(facecolor='black', arrowstyle='->'),
        color='black',
        ha='right'
    )

    ax.set_title("Monthly Returns Distribution")
    ax.set_xlabel("Returns")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)