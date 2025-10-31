# stock_app_advanced_pro.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import BollingerBands
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import plotly.graph_objects as go
from joblib import dump
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Pro Stock Predictor", layout="wide")
st.title("📊 Pro Stock Market Predictor")

# --------------------------- Helpers ---------------------------
@st.cache_data(ttl=3600)
def fetch_data(symbol, period="5y", interval="1d"):
    data = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [c[0] for c in data.columns]
    return data

def add_indicators(df):
    df = df.copy()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(20).std()

    df["RSI"] = RSIIndicator(df["Close"], window=14).rsi()
    macd = MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()

    bb = BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()

    df.dropna(inplace=True)
    return df

def time_series_split(X, y, n_splits=5):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    train_idx, test_idx = list(tscv.split(X))[-1]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

# --------------------------- Inputs ---------------------------
col1, col2, col3 = st.columns([2,1,1])
with col1:
    query = st.text_input("Search company name or symbol", "RELIANCE.NS")
with col2:
    period = st.selectbox("Data period", ["1y","2y","5y","10y"], index=2)
with col3:
    interval = st.selectbox("Interval", ["1d","1wk"], index=0)

if st.button("Run Analysis"):
    symbol = query.strip().upper()
    st.info(f"Fetching data for {symbol}...")
    data = fetch_data(symbol, period, interval)

    if data.empty:
        st.error("No data found for that symbol.")
        st.stop()

    st.success("Data fetched successfully ✅")
    data = add_indicators(data)
    st.dataframe(data.tail(10))

    # --------------------------- Chart ---------------------------
    st.subheader("📈 Price with Moving Averages")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data["Close"], name="Close", line=dict(color="blue")))
    fig.add_trace(go.Scatter(x=data.index, y=data["MA10"], name="MA10", line=dict(color="orange")))
    fig.add_trace(go.Scatter(x=data.index, y=data["MA20"], name="MA20", line=dict(color="green")))
    fig.update_layout(height=450, xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)

    # --------------------------- Features ---------------------------
    features = ["Close","MA10","MA20","RSI","MACD","MACD_signal","Volatility"]
    X = data[features]
    y = (data["Close"].shift(-1) > data["Close"]).astype(int)
    X, y = X.iloc[:-1], y.iloc[:-1]   # align lengths

    X_train, X_test, y_train, y_test = time_series_split(X, y)
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    st.metric("Model Accuracy", f"{acc*100:.2f}%")
    st.write(pd.DataFrame(confusion_matrix(y_test,preds),
                          index=["Actual 0","Actual 1"],
                          columns=["Pred 0","Pred 1"]))

    # --------------------------- Tomorrow prediction ---------------------------
    latest_pred = model.predict(X.tail(1))[0]
    if latest_pred == 1:
        st.success("📈 Model predicts the price will go **UP** tomorrow.")
    else:
        st.error("📉 Model predicts the price will go **DOWN** tomorrow.")

    # --------------------------- Backtest ---------------------------
    st.subheader("📊 Backtest (Strategy vs Buy & Hold)")
    back = data.iloc[-len(y_test):].copy()
    back["signal"] = preds
    back["strategy_ret"] = back["Return"] * back["signal"]
    back["strategy_equity"] = (1 + back["strategy_ret"].fillna(0)).cumprod()
    back["buy_hold_equity"] = (1 + back["Return"].fillna(0)).cumprod()

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=back.index, y=back["strategy_equity"], name="Strategy", line=dict(color="gold")))
    fig2.add_trace(go.Scatter(x=back.index, y=back["buy_hold_equity"], name="Buy & Hold", line=dict(color="blue")))
    fig2.update_layout(height=450)
    st.plotly_chart(fig2, use_container_width=True)

    strat_ret = back["strategy_equity"].iloc[-1] - 1
    bh_ret = back["buy_hold_equity"].iloc[-1] - 1
    st.write(f"Strategy return: {strat_ret:.2%}")
    st.write(f"Buy & Hold return: {bh_ret:.2%}")

    # --------------------------- Save model ---------------------------
    dump(model, f"model_{symbol.replace('.', '_')}.joblib")
    st.success(f"Model saved as model_{symbol.replace('.', '_')}.joblib")
