import yfinance as yf
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def get_valid_ticker(query):
    """Try to find a valid ticker from user input."""
    query = query.upper().strip()
    possible_symbols = [query, f"{query}.NS", f"{query}.BO"]  # NSE, BSE, global
    for symbol in possible_symbols:
        try:
            data = yf.download(symbol, period="1mo", interval="1d", progress=False)
            if not data.empty:
                return symbol
        except:
            continue
    return None

user_input = input("Enter the company name or stock symbol: ").strip()
ticker = get_valid_ticker(user_input)

if not ticker:
    print(f"❌ Could not find valid stock data for '{user_input}'. Try using the official symbol.")
    exit()

print(f"\nFetching data for {ticker}...\n")

try:
    data = yf.download(ticker, period="6mo", interval="1d", progress=False)
    if data.empty:
        print(f"❌ No data found for {ticker}.")
        exit()

    # Feature Engineering
    data['MA5'] = data['Close'].rolling(window=5).mean()
    data['MA20'] = data['Close'].rolling(window=20).mean()
    data['Return'] = data['Close'].pct_change()
    data.dropna(inplace=True)

    # Target: 1 if next day's return is positive
    data['Target'] = (data['Return'].shift(-1) > 0).astype(int)

    features = ['Close', 'High', 'Low', 'Open', 'Volume', 'MA5', 'MA20', 'Return']
    X = data[features][:-1]
    y = data['Target'][:-1]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Model Accuracy: {accuracy:.2f}")

    # Predict tomorrow’s direction
    latest_data = data[features].iloc[-1].values.reshape(1, -1)
    tomorrow_pred = model.predict(latest_data)[0]

    direction = "UP 📈" if tomorrow_pred == 1 else "DOWN 📉"
    print(f"\nTomorrow's Prediction for {ticker}: {direction}")

except Exception as e:
    print(f"⚠️ Error fetching data for {ticker}: {e}")
