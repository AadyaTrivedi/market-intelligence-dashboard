# 📊 Market Intelligence Dashboard

🔗 **Live Demo:** https://market-intelligence-dashboard-dcqngc7ukjbugpmgpgqqgz.streamlit.app/

---

## 🚀 Overview

An interactive financial analytics dashboard that provides **market insights, risk analysis, and portfolio evaluation** using real-time stock data.

This project demonstrates the ability to:

* analyze financial data
* build interactive dashboards
* generate actionable insights from raw data

---

## ✨ Features

### 📈 Market Overview

* Multi-stock price comparison
* Candlestick charts
* Daily & cumulative returns
* Benchmark comparison (NIFTY 50 / S&P 500/ NASDAQ)
* KPI metrics: Return, Volatility, Sharpe Ratio

---

### 📉 Risk Analysis

* Volatility calculation
* Risk vs Return scatter plot
* Sharpe ratio comparison
* Identification of best risk-adjusted stock

---

### 🔗 Correlation & Diversification

* Correlation heatmap
* Identification of highly correlated assets
* Diversification insights

---

### 📊 Trend Analysis

* Moving averages (20-day, 50-day)
* Golden Cross / Death Cross signals
* Buy/Sell markers on charts

---

### 🧠 Portfolio Simulator

* Custom weight allocation
* Portfolio return, volatility, Sharpe ratio
* Benchmark comparison

---

### 🤖 Smart Insights

* Automated text-based insights
* Highlights risk, return, and diversification patterns

---

## 🛠️ Tech Stack

* **Python**
* **Pandas, NumPy** (data processing)
* **Matplotlib, Seaborn** (visualization)
* **Plotly** (interactive charts)
* **Streamlit** (dashboard UI)
* **yfinance** (data source)

---

## 📂 Project Structure

```
market-intelligence-dashboard/
│
├── src/
│   ├── data_loader.py
│   ├── analysis.py
│   ├── visualization.py
│   ├── portfolio.py
│
├── app.py
├── requirements.txt
├── README.md
```

---

## ⚙️ Run Locally

```bash
git clone https://github.com/AadyaTrivedi/market-intelligence-dashboard.git
cd market-intelligence-dashboard

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## 💡 Key Learnings

* Financial data analysis using Python
* Building interactive dashboards with Streamlit
* Risk-return modeling and portfolio analytics
* Translating data into business insights

---

## 📌 Future Improvements

* Add news sentiment analysis
* Implement portfolio optimization (efficient frontier)
* Enhance UI/UX with advanced styling
* Add export/download reports


