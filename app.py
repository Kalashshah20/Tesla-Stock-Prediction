import os
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import load_model

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(page_title="Tesla Stock Predictor", layout="wide")
st.title("Tesla Stock Price Prediction")
st.markdown("Uses trained SimpleRNN and LSTM models to forecast Tesla's closing price.")

# ── Sidebar Controls ─────────────────────────────────────────
st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox("Select Model", ["LSTM", "SimpleRNN"])
n_days = st.sidebar.slider("Forecast Horizon (days)", min_value=1, max_value=10, value=5, key="forecast_days")
# ── File Upload ───────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload TSLA.csv", type=["csv"])

if uploaded_file is not None:

    # ── Load & Display Raw Data ───────────────────────────────
    df = pd.read_csv(uploaded_file, parse_dates=['Date'], index_col='Date')
    
    st.subheader("Raw Dataset")
    st.dataframe(df.tail(10))
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Records", len(df))
    col2.metric("Latest Close Price", f"${df['Adj Close'].iloc[-1]:.2f}")
    col3.metric("All Time High", f"${df['Adj Close'].max():.2f}")

    # ── Historical Price Chart ────────────────────────────────
    st.subheader("Historical Closing Price")
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(df.index, df['Adj Close'], color='steelblue', linewidth=1)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Adj Close Price (USD)")
    ax1.set_title("Tesla Adj Close Price Over Time")
    st.pyplot(fig1)

    # ── Preprocessing ─────────────────────────────────────────
    data = df[['Adj Close']].values
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    WINDOW_SIZE = 60

    # ── Load Selected Model ───────────────────────────────────

    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_name = "best_lstm.keras" if model_choice == "LSTM" else "best_rnn.keras"
    model_path = os.path.join(BASE_DIR, "models", model_name)    
    try:
        model = load_model(model_path)
        st.success(f"{model_choice} model loaded successfully.")
    except Exception as e:
        st.error(f"Could not load model: {e}. Make sure the .keras files are in the models/ folder.")
        st.stop()

    # ── Test Set Prediction ───────────────────────────────────
    # Rebuild sequences for test set
    def create_sequences(data, window):
        X, y = [], []
        for i in range(window, len(data)):
            X.append(data[i-window:i, 0])
            y.append(data[i, 0])
        return np.array(X), np.array(y)

    X_all, y_all = create_sequences(scaled_data, WINDOW_SIZE)
    split = int(len(X_all) * 0.8)
    X_test = X_all[split:].reshape(-1, WINDOW_SIZE, 1)
    y_test = y_all[split:]

    test_preds_scaled = model.predict(X_test, verbose=0)
    test_preds = scaler.inverse_transform(test_preds_scaled)
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

    # ── Actual vs Predicted Chart ─────────────────────────────
    st.subheader(f"Actual vs Predicted — {model_choice}")
    fig2, ax2 = plt.subplots(figsize=(12, 4))
    ax2.plot(actual_prices, label="Actual Price", color='blue', linewidth=1)
    ax2.plot(test_preds, label="Predicted Price", color='red', linestyle='--', linewidth=1)
    ax2.set_xlabel("Days (Test Set)")
    ax2.set_ylabel("Price (USD)")
    ax2.legend()
    st.pyplot(fig2)

    # ── RMSE Display ──────────────────────────────────────────
    from sklearn.metrics import mean_squared_error
    rmse = np.sqrt(mean_squared_error(actual_prices, test_preds))
    st.info(f"RMSE on Test Set ({model_choice}): **${rmse:.2f}**")

    # ── Future Forecast ───────────────────────────────────────
    st.subheader(f"{n_days}-Day Future Forecast — {model_choice}")

    last_sequence = scaled_data[-WINDOW_SIZE:].copy()
    future_preds = []

    for _ in range(n_days):
        input_seq = last_sequence.reshape(1, WINDOW_SIZE, 1)
        pred = model.predict(input_seq, verbose=0)
        future_preds.append(pred[0][0])
        last_sequence = np.append(last_sequence[1:], pred).reshape(WINDOW_SIZE, 1)

    future_prices = scaler.inverse_transform(np.array(future_preds).reshape(-1, 1))

    # Forecast Chart
    fig3, ax3 = plt.subplots(figsize=(8, 4))
    ax3.plot(range(1, n_days + 1), future_prices, marker='o', color='green', linewidth=2)
    ax3.set_xlabel("Days Ahead")
    ax3.set_ylabel("Predicted Price (USD)")
    ax3.set_title(f"Next {n_days} Day(s) Forecast")
    ax3.set_xticks(range(1, n_days + 1))
    st.pyplot(fig3)

    # Forecast Table
    forecast_df = pd.DataFrame({
        "Day": [f"Day +{i+1}" for i in range(n_days)],
        "Predicted Price (USD)": [f"${p[0]:.2f}" for p in future_prices]
    })
    st.table(forecast_df)

else:
    st.info("Please upload the TSLA.csv file to get started.")