# 📈 Crypto Price Prediction using Machine Learning

## 📌 Overview

This project focuses on predicting cryptocurrency prices (BTC/USDT) using Machine Learning models. The goal is to explore how well different models can forecast future prices based on historical market data.

---

## 🧠 Problem Statement

Financial markets, especially cryptocurrencies, are highly volatile and influenced by many factors.
This project aims to answer:

> How accurately can we predict future prices using historical data?

---

## 📊 Dataset

The dataset includes historical market data such as:

* Open, High, Low, Close prices
* Volume and trade activity
* Taker buy/sell volumes
* Timestamp (converted into time features)

---

## ⚙️ Feature Engineering

To improve model performance, several features were created:

* Lag features:

  * `close_lag1`, `close_lag2`
* Statistical features:

  * Moving Average (`ma_5`)
  * Volatility (`rolling std`)
* Returns:

  * Percentage change (`return`)
* Time-based features:

  * Year, Month, Day, Hour

---

## 🧪 Models Used

The following regression models were tested:

* Linear Regression
* K-Nearest Neighbors Regressor
* Decision Tree Regressor
* Random Forest Regressor
* Gradient Boosting Regressor

---

## 📏 Evaluation Metrics

Models were evaluated using:

* MAE (Mean Absolute Error)
* RMSE (Root Mean Squared Error)
* R² Score

A baseline model was also used:

> Baseline = Current close price (adjusted to match prediction horizon)

---

## 📉 Experiments & Results

### 🔹 1-Step Ahead Prediction

* Very high accuracy
* Strong autocorrelation in price data
* Model closely follows actual prices

### 🔹 5-Step Ahead Prediction

* Performance decreases
* Still better than baseline
* Indicates some predictive power

### 🔹 15-Step Ahead Prediction

* Performance significantly drops
* Still **outperforms baseline by a clear margin**
* Indicates increased randomness in the market

> The model reduces RMSE from ~28 (baseline) to ~19.8 in 15-step prediction.

---

## 🧠 Key Insights

* Financial time series exhibit strong short-term autocorrelation
* Models perform well for short-term predictions
* Prediction accuracy decreases as forecasting horizon increases
* Long-term prediction becomes increasingly difficult and unreliable

> The model shows strong tracking ability but may suffer from lag in capturing sudden market movements.

> As the prediction horizon increases, the model's performance degrades and approaches baseline performance, which reflects the inherent uncertainty of financial markets.

---

## 📊 Visualization

### 🔹 Real vs Predicted
![Prediction](images/prediction.png)

### 🔹 Error Distribution
![Errors](images/errors.png)

These plots show:

* Predictions are centered around actual values
* Errors are mostly small but include outliers during high volatility
* Slight lag behavior due to reliance on historical price patterns

---

## ⚠️ Limitations

* The model relies heavily on past price behavior
* Sudden market movements (news/events) are not captured
* Performance decreases with longer prediction horizons
* Not suitable for direct trading without further validation

---

## 🚀 Future Work

* Add technical indicators (RSI, MACD)
* Try advanced models (XGBoost, LSTM)
* Backtesting trading strategies
* Use rolling window retraining
* Experiment with longer and adaptive horizons

---

## 🧾 Conclusion

This project demonstrates that:

* Short-term price prediction is feasible
* Model performance degrades as prediction horizon increases
* Even at longer horizons, the model can outperform naive baselines
* Financial markets contain both predictable structure and randomness

---

## 🛠️ Tech Stack

* Python
* Pandas, NumPy
* Scikit-learn
* Matplotlib, Seaborn

---

## 📬 Author

Developed by yanal 👨‍💻
