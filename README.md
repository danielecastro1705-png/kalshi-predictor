# Kalshi 15-Minute Predictor — V7

Live Streamlit dashboard for Kalshi's 15-minute BTC/ETH up-or-down markets.

- Trains and tests on real Kalshi settlement results and minute-by-minute Kalshi prices
- Scores itself against Kalshi's own price (not a coin flip), after fees
- Settlement-aware model (60-second BRTI average), Coinbase-to-index correction
- Paper trading only — never places orders

Open the **Backtest** tab first and train, then leave the **Live** tab open.
