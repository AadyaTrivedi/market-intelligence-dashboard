# 📊 Market Intelligence Dashboard

A production-quality stock market analysis dashboard built with **Python + Streamlit**.  
Analyse individual stocks, assess portfolio risk, and uncover diversification opportunities — all in an interactive dark-mode UI.

---

## 🚀 Features

| Module | What it does |
|---|---|
| **Market Overview** | Price trends, candlesticks, daily/cumulative returns, benchmark comparison, KPI cards |
| **Risk Analysis** | Volatility, Sharpe ratio, max drawdown, risk-vs-return scatter, drawdown timeline |
| **Correlation & Diversification** | Seaborn heatmap, high-correlation pairs, automated diversification insights |
| **Trend Analysis** | MA 20 / MA 50 overlays, Golden Cross & Death Cross detection with signal markers |
| **Portfolio Simulator** | Weight sliders, portfolio KPIs, benchmark comparison, Monte Carlo efficient frontier |
| **Smart Insights** | Automated text insights summarising risk, diversification, and performance |

---

## 🗂️ Project Structure

```
market-intelligence-dashboard/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # yfinance fetching, derived series
│   ├── analysis.py         # financial computations (metrics, signals, insights)
│   ├── visualization.py    # Plotly & Seaborn chart builders
│   └── portfolio.py        # weight helpers, Monte Carlo
│
├── app.py                  # Streamlit entry point
├── requirements.txt
└── README.md
```

---

## ⚙️ Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/market-intelligence-dashboard.git
cd market-intelligence-dashboard
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the dashboard
```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

---

## 🎮 Usage

1. **Enter tickers** in the sidebar (comma-separated, e.g. `AAPL, MSFT, INFY.NS`)
2. **Choose time period** (1 Month → 5 Years)
3. **Select benchmark** (S&P 500, NIFTY 50, NASDAQ)
4. Click **🔄 Fetch Data**
5. Explore the six analysis tabs

> **Indian stocks**: append `.NS` for NSE (e.g. `RELIANCE.NS`, `TCS.NS`, `INFY.NS`)

---

## 📐 Financial Formulas Used

| Metric | Formula |
|---|---|
| Annualised Volatility | `σ_daily × √252` |
| Sharpe Ratio | `(R_p - R_f) / σ_p × √252` |
| Max Drawdown | `min((P_t - peak_t) / peak_t)` |
| Portfolio Return | `Σ w_i × R_i` |
| Cumulative Return | `∏(1 + r_t) - 1` |

---

## 🛠️ Tech Stack

- **Data**: `yfinance`, `pandas`, `numpy`
- **Charts**: `plotly`, `seaborn`, `matplotlib`
- **UI**: `streamlit`

---

## 📄 Disclaimer

This dashboard is for **educational and portfolio-demonstration purposes only**.  
It is **not** financial advice. Always consult a qualified financial advisor before making investment decisions.

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

## 📝 License

MIT