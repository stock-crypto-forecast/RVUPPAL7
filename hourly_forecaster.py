
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import Dense, LSTM
import yfinance as yf
import plotly.graph_objects as go

st.title("⏱️ Intraday Forecast: Hourly Stock & Crypto Predictor")

# User input for ticker
ticker = st.text_input("Enter a ticker symbol (e.g., AAPL, BTC-USD):")
interval = st.selectbox("Select interval", ["1h", "30m", "15m"])
lookback = st.slider("Lookback window (hours)", 24, 120, 48)
future_steps = st.slider("Forecast horizon (hours)", 1, 48, 12)

if ticker:
    period = "60d" if interval != "1d" else "1y"
    df = yf.download(ticker, period=period, interval=interval)
    df = df[['Close']]
    df.dropna(inplace=True)

    if df.empty or len(df) < (lookback + future_steps):
        st.error("⚠️ Not enough data available for the selected interval. Try a longer interval or more common ticker.")
        st.stop()

    st.line_chart(df['Close'])

    # Prepare data
    close_data = df['Close'].values.reshape(-1, 1)
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(close_data)

    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Build LSTM model
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(LSTM(50))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)

    # Forecast
    input_data = scaled_data[-lookback:]
    predictions = []
    for _ in range(future_steps):
        pred = model.predict(input_data.reshape(1, lookback, 1), verbose=0)
        predictions.append(pred[0][0])
        input_data = np.append(input_data[1:], pred, axis=0)

    future_prices = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))
    future_times = pd.date_range(df.index[-1] + pd.Timedelta(hours=1), periods=future_steps, freq="H")

    st.subheader("📈 Hourly Forecast")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Close'], mode='lines+markers', name='Actual Price'))
    fig.add_trace(go.Scatter(x=future_times, y=future_prices.flatten(), mode='lines+markers', name='Forecast', line=dict(dash='dot')))
    st.plotly_chart(fig)

    st.success("Forecast complete.")
else:
    st.info("Enter a valid ticker symbol to start.")
