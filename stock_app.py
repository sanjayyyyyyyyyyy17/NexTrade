import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Streamlit UI Setup
# -------------------------------
st.set_page_config(page_title="Stock Predictor", layout="wide")
st.title("📊 Stock Market Prediction App")

st.write("Enter any listed stock symbol (like **INFY.NS**, **TCS.NS**, **RELIANCE.NS**, or **AAPL**) to see trends and tomorrow’s prediction.")

col1, col2, col3 = st.columns(3)
with col1:
    ticker = st.text_input("Enter Stock Symbol:", "INFY.NS")
with col2:
    start_date = st.date_input("Start Date", pd.to_datetime("2024-01-01"))
with col3:
    end_date = st.date_input("End Date", pd.to_datetime("today"))

# -------------------------------
# Data Fetching
# -------------------------------
if st.button("Fetch & Predict"):
    with st.spinner("Fetching data and building model..."):
        try:
            data = yf.download(ticker, start=start_date, end=end_date, progress=False)

            if data.empty:
                st.error("No data found for that ticker or date range.")
            else:
                # Flatten multi-index columns
                if isinstance(data.columns, pd.MultiIndex):
                    data.columns = [col[0] for col in data.columns]

                # Compute Moving Averages
                data["MA5"] = data["Close"].rolling(window=5).mean()
                data["MA20"] = data["Close"].rolling(window=20).mean()

                # Drop NaN values created by rolling
                data.dropna(inplace=True)

                # Create features and target
                data["Target"] = np.where(data["Close"].shift(-1) > data["Close"], 1, 0)
                X = data[["Close", "MA5", "MA20"]]
                y = data["Target"]

                # Split data
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

                # Train model
                model = RandomForestClassifier(n_estimators=100, random_state=42)
                model.fit(X_train, y_train)
                accuracy = model.score(X_test, y_test)

                # Make prediction for next day
                last_row = X.tail(1)
                prediction = model.predict(last_row)[0]

                # -------------------------------
                # Display Data and Results
                # -------------------------------
                st.subheader(f"📈 Historical Data for {ticker}")
                st.dataframe(data.tail(10))

                st.subheader("📊 Price Chart (with Moving Averages)")
                st.line_chart(data[["Close", "MA5", "MA20"]])

                st.subheader("🧮 Model Performance")
                st.write(f"**Accuracy:** {accuracy:.2f}")

                st.subheader("🔮 Tomorrow’s Prediction")
                if prediction == 1:
                    st.success(f"Tomorrow’s Prediction for {ticker}: **UP 📈**")
                else:
                    st.error(f"Tomorrow’s Prediction for {ticker}: **DOWN 📉**")

        except Exception as e:
            st.error(f"Error: {e}")
