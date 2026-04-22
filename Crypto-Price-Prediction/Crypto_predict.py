import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier  
import joblib


modle=joblib.load("./Crypto-Price-Prediction/Models/Crypto_modle.pkl")
scaler=joblib.load("./Crypto-Price-Prediction/Models/Crypto_scaler.pkl")

data = pd.DataFrame([
    {
        "open": 7180.50,
        "high": 7195.20,
        "low": 7175.10,
        "close": 7188.30,
        "volume": 120.45,
        "quote_volume": 865000.25,
        "num_trades": 210,
        "taker_buy_base_vol": 65.30,
        "taker_buy_quote_vol": 468000.10,
        "timestamp_utc": 1609459200000,
        "taker_sell_base_vol": 55.15,
        "taker_sell_quote_vol": 397000.15,
        "mark_open": 7181.00,
        "mark_high": 7196.00,
        "mark_low": 7174.00,
        "mark_close": 7189.00,
        "index_open": 7180.80,
        "index_high": 7195.50,
        "index_low": 7175.20,
        "index_close": 7188.50
    },
    {
        "open": 7182.10,
        "high": 7200.00,
        "low": 7178.00,
        "close": 7192.50,
        "volume": 130.20,
        "quote_volume": 870000.00,
        "num_trades": 220,
        "taker_buy_base_vol": 70.10,
        "taker_buy_quote_vol": 475000.00,
        "timestamp_utc": 1609459260000,
        "taker_sell_base_vol": 60.10,
        "taker_sell_quote_vol": 395000.00,
        "mark_open": 7183.00,
        "mark_high": 7201.00,
        "mark_low": 7176.00,
        "mark_close": 7193.00,
        "index_open": 7182.50,
        "index_high": 7200.50,
        "index_low": 7177.00,
        "index_close": 7192.80
    },
    {
        "open": 7190.00,
        "high": 7210.00,
        "low": 7185.00,
        "close": 7205.00,
        "volume": 150.00,
        "quote_volume": 900000.00,
        "num_trades": 250,
        "taker_buy_base_vol": 80.00,
        "taker_buy_quote_vol": 500000.00,
        "timestamp_utc": 1609459320000,
        "taker_sell_base_vol": 70.00,
        "taker_sell_quote_vol": 400000.00,
        "mark_open": 7191.00,
        "mark_high": 7211.00,
        "mark_low": 7184.00,
        "mark_close": 7206.00,
        "index_open": 7190.50,
        "index_high": 7210.50,
        "index_low": 7185.50,
        "index_close": 7205.50
    },
    {
        "open": 7200.00,
        "high": 7220.00,
        "low": 7190.00,
        "close": 7215.00,
        "volume": 140.00,
        "quote_volume": 880000.00,
        "num_trades": 240,
        "taker_buy_base_vol": 75.00,
        "taker_buy_quote_vol": 490000.00,
        "timestamp_utc": 1609459380000,
        "taker_sell_base_vol": 65.00,
        "taker_sell_quote_vol": 390000.00,
        "mark_open": 7201.00,
        "mark_high": 7221.00,
        "mark_low": 7189.00,
        "mark_close": 7216.00,
        "index_open": 7200.50,
        "index_high": 7220.50,
        "index_low": 7190.50,
        "index_close": 7215.50
    },
    {
        "open": 7210.00,
        "high": 7230.00,
        "low": 7200.00,
        "close": 7225.00,
        "volume": 160.00,
        "quote_volume": 910000.00,
        "num_trades": 260,
        "taker_buy_base_vol": 85.00,
        "taker_buy_quote_vol": 510000.00,
        "timestamp_utc": 1609459440000,
        "taker_sell_base_vol": 75.00,
        "taker_sell_quote_vol": 410000.00,
        "mark_open": 7211.00,
        "mark_high": 7231.00,
        "mark_low": 7199.00,
        "mark_close": 7226.00,
        "index_open": 7210.50,
        "index_high": 7230.50,
        "index_low": 7200.50,
        "index_close": 7225.50
    }
])


dt = pd.to_datetime(data["timestamp_utc"], unit="ms")
data["year"] = dt.dt.year
data["month"] = dt.dt.month
data["day"] = dt.dt.day
data["hour"] = dt.dt.hour

data["close_lag1"] = data["close"].shift(1)
data["close_lag2"] = data["close"].shift(2)
data["return"]=data["close"].pct_change()
data["ma_5"]=data["close"].rolling(5).mean()
data["volatility"]=data["close"].rolling(5).std()
data=data.dropna()

cols_to_drop = [
    'mark_open','mark_high','mark_low','mark_close',
    'index_open','index_high','index_low','index_close',
    "close","timestamp_utc","hour","day","month","year"
]

data_processed = data.drop(columns=cols_to_drop)

data_processed=scaler.transform(data_processed)

prediction=modle.predict(data_processed)

print("🔮 Predicted price (after 15 steps):", prediction[0])
