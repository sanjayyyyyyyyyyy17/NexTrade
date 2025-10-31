# stock_app_advanced.py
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
from joblib import dump, load
import plotly.express as px
import plotly.graph_objects as go

# Optional SHAP
try:
    import shap
    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

# ---------------------------
# Helpers (cached)
# ---------------------------
st.set_page_config(page_title="Advanced Stock Predictor", layout="wide")
st.title("Advanced Stock Predictor — technicals, model, backtest")

@st.cache_data(ttl=3600)
def yf_search(query):
    """Use yfinance search. Returns symbol or None."""
    try:
        res = yf.search(query)
        if res and "quotes" in res and len(res["quotes"]) > 0:
            # return top result symbol
            return res["quotes"][0]["symbol"]
    except Exception:
        pass
    return None

@st.cache_data(ttl=3600)
def fetch_data(symbol, period="5y", interval="1d"):
    """Download and clean data; flatten multiindex if present."""
    data = yf.download(symbol, period=period, interval=interval, progress=False, threads=False, auto_adjust=True)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [c[0] for c in data.columns]
    return data

def add_technical_indicators(df):
    """Add MA, RSI, MACD, Bollinger, vol, returns"""
    df = df.copy()
    df["MA10"] = df["Close"].rolling(10).mean()
    df["MA20"] = df["Close"].rolling(20).mean()
    df["Return"] = df["Close"].pct_change()
    df["Volatility"] = df["Return"].rolling(20).std()

    # RSI
    df["RSI"] = RSIIndicator(df["Close"], window=14).rsi()

    # MACD
    macd = MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()

    # Bollinger Bands
    bb = BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_high"] = bb.bollinger_hband()
    df["BB_low"] = bb.bollinger_lband()
    df.dropna(inplace=True)
    return df

def create_features(df):
    """Pick columns for modeling."""
    feats = ["Close", "MA10", "MA20", "RSI", "MACD", "MACD_signal", "Volatility"]
    return df[feats].copy()

def time_series_train_test_split(X, y, n_splits=5):
    """Return last split as train/test respecting time order."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    splits = list(tscv.split(X))
    train_idx, test_idx = splits[-1]
    return X.iloc[train_idx], X.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]

# ---------------------------
# UI Inputs
# ---------------------------
col1, col2, col3 = st.columns([2,1,1])
with col1:
    query = st.text_input("Search company name or symbol", "RELIANCE")
with col2:
    period = st.selectbox("Data period", ["1y", "2y", "5y", "10y"], index=2)
with col3:
    interval = st.selectbox("Interval", ["1d", "1wk"], index=0)

# find symbol
symbol_auto = yf_search(query)
symbol = st.text_input("Resolved symbol (edit if needed)", symbol_auto or query.upper())

if st.button("Run analysis"):
    if not symbol:
        st.error("Provide a symbol.")
        st.stop()

    st.info(f"Fetching data for {symbol}...")
    data = fetch_data(symbol, period=period, interval=interval)
    if data.empty:
        st.error("No data returned. Try a different symbol or period.")
        st.stop()

    st.success("Data fetched. Computing indicators...")
    data = add_technical_indicators(data)

    st.subheader(f"Data preview — {symbol}")
    st.dataframe(data.tail(10))

    # interactive price chart
    st.subheader("Price chart (interactive)")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data.index, y=data["Close"], mode="lines", name="Close"))
    fig.add_trace(go.Scatter(x=data.index, y=data["MA20"], mode="lines", name="MA20"))
    fig.add_trace(go.Scatter(x=data.index, y=data["MA10"], mode="lines", name="MA10"))
    fig.update_layout(height=450, xaxis_rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)

    # Prepare dataset
    df_features = create_features(data)
    # target: next day return > 0
    target = (data["Close"].shift(-1) > data["Close"]).astype(int).iloc[len(data)-len(df_features):]
    X = df_features
    y = target

    # train/test split (time series aware)
    X_train, X_test, y_train, y_test = time_series_train_test_split(X, y, n_splits=5)

    st.write("Training RandomForest baseline (time-series split)...")
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # evaluation
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm = confusion_matrix(y_test, preds)
    st.subheader("Model evaluation")
    st.metric("Accuracy", f"{acc:.3f}")
    st.write("Confusion matrix (rows: actual, cols: predicted)")
    st.write(pd.DataFrame(cm, index=["Actual 0","Actual 1"], columns=["Pred 0","Pred 1"]))
    st.text(classification_report(y_test, preds, digits=3))

    # Predict latest
    latest_feats = X.tail(1)
    latest_pred = model.predict(latest_feats)[0]
    st.subheader("Tomorrow prediction")
    st.write("Prediction:", "UP 📈" if latest_pred==1 else "DOWN 📉")

    # SHAP explainability (optional)
    if SHAP_AVAILABLE:
        try:
            st.subheader("Model explanation (SHAP)")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_test)
            # summary plot to streamlit as matplotlib
            fig_shap = shap.summary_plot(shap_values, X_test, show=False)
            st.pyplot(bbox_inches="tight")
        except Exception as e:
            st.warning(f"SHAP failed: {e}")
    else:
        st.info("Install `shap` to see model explainability (optional).")

    # Simple backtest of a long-only signal from model
    st.subheader("Backtest: simple strategy using model signal")
    back = data.copy().iloc[len(data)-len(y_test):].copy()  # align with test period
    back["signal"] = preds  # predicted direction for test period
    # strategy: go long next day if prediction == 1 else cash
    back["strategy_return"] = back["Return"].shift(-0) * back["signal"]  # signal applies that day
    back["strategy_equity"] = (1 + back["strategy_return"].fillna(0)).cumprod()
    back["buy_hold_equity"] = (1 + back["Return"].fillna(0)).cumprod()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=back.index, y=back["strategy_equity"], mode="lines", name="Strategy"))
    fig2.add_trace(go.Scatter(x=back.index, y=back["buy_hold_equity"], mode="lines", name="Buy & Hold"))
    fig2.update_layout(title="Strategy vs Buy & Hold (test period)", height=450)
    st.plotly_chart(fig2, use_container_width=True)

    # summary metrics
    strat_ret = back["strategy_equity"].iloc[-1] - 1
    bh_ret = back["buy_hold_equity"].iloc[-1] - 1
    st.write(f"Strategy return (test period): {strat_ret:.2%}")
    st.write(f"Buy & Hold return (test period): {bh_ret:.2%}")

    # Save model (optional)
    dump(model, f"model_{symbol.replace('.', '_')}.joblib")
    st.success(f"Model trained and saved as model_{symbol.replace('.', '_')}.joblib")
