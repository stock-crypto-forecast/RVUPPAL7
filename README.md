# ⏱️ Hourly Stock & Crypto Price Forecaster

This Streamlit app forecasts short-term intraday price movements using LSTM neural networks and Yahoo Finance data.

## Features
- Choose interval: 1h, 30m, or 15m
- Customize lookback window and forecast horizon
- View real-time interactive price chart with predicted values

## Example Tickers
- Stocks: `AAPL`, `TSLA`
- Crypto: `BTC-USD`, `ETH-USD`

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run hourly_forecaster.py
```

## How to Deploy
1. Upload all files to GitHub
2. Go to [https://streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your GitHub and deploy `hourly_forecaster.py`
