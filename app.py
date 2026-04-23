"""
app.py
------
Market Intelligence Dashboard — Streamlit entry point.

Run with:
    streamlit run app.py
"""

import sys
import os

# Allow `from src.xxx import yyy` when running from the project root
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ── Local modules ─────────────────────────────────────────────────────────────
from src.data_loader import (
    fetch_stock_data,
    fetch_benchmark,
    compute_close_prices,
    compute_daily_returns,
    compute_cumulative_returns,
    BENCHMARK_TICKERS,
    DEFAULT_TICKERS,
)
from src.analysis import (
    compute_stock_metrics,
    metrics_to_dataframe,
    compute_correlation_matrix,
    identify_high_correlations,
    suggest_diversification,
    compute_moving_averages,
    detect_crossover_signals,
    compute_portfolio_metrics,
    compute_portfolio_timeseries,
    generate_smart_insights,
    TRADING_DAYS,
)
from src.visualization import (
    plot_price_trend,
    plot_candlestick,
    plot_daily_returns,
    plot_cumulative_returns,
    plot_risk_return_scatter,
    plot_correlation_heatmap,
    plot_moving_averages,
    plot_portfolio_vs_benchmark,
)
from src.portfolio import (
    equal_weight_portfolio,
    from_slider_values,
    monte_carlo_portfolios,
    get_max_sharpe_portfolio,
    get_min_vol_portfolio,
)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Market Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — dark, modern, card-based layout
st.markdown("""
<style>
/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1a1d2e 0%, #12151f 100%);
    border: 1px solid #2a2d3e;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
}
[data-testid="metric-container"] label {
    color: #8892a4 !important;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
    font-weight: 700;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0d0f1a;
    border-right: 1px solid #1e2130;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 1rem;
}

/* ── Headings ── */
h1, h2, h3 { letter-spacing: -0.02em; }
h2 { border-bottom: 2px solid #1e2130; padding-bottom: 0.4rem; margin-top: 1.5rem; }

/* ── Tabs ── */
[data-testid="stTabs"] button {
    font-weight: 600;
    font-size: 0.85rem;
    letter-spacing: 0.04em;
}

/* ── Insight cards ── */
.insight-card {
    background: linear-gradient(135deg, #1a1d2e, #12151f);
    border-left: 4px solid #26a69a;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 8px 0;
    font-size: 0.92rem;
    line-height: 1.6;
    color: #d0d8e4;
}

/* ── Signal badges ── */
.badge-buy  { background:#1b4332; color:#52c41a; padding:3px 10px; border-radius:20px; font-weight:700; font-size:0.8rem; }
.badge-sell { background:#4b1a1a; color:#ff4d4f; padding:3px 10px; border-radius:20px; font-weight:700; font-size:0.8rem; }
.badge-hold { background:#2d2f3e; color:#faad14; padding:3px 10px; border-radius:20px; font-weight:700; font-size:0.8rem; }

/* ── Divider ── */
hr { border-color: #1e2130; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Global controls
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 📊 Market Intelligence")
    st.markdown("---")

    # Ticker input
    st.markdown("### 🔍 Stock Selection")
    ticker_input = st.text_input(
        "Enter tickers (comma-separated)",
        value="AAPL, MSFT, GOOGL, AMZN, TSLA",
        help="Use valid Yahoo Finance symbols, e.g. AAPL, RELIANCE.NS",
    )
    tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

    # Period
    st.markdown("### 📅 Time Period")
    period_map = {
        "1 Month": "1mo",
        "3 Months": "3mo",
        "6 Months": "6mo",
        "1 Year": "1y",
        "2 Years": "2y",
        "5 Years": "5y",
    }
    selected_period_label = st.selectbox("Select period", list(period_map.keys()), index=3)
    period = period_map[selected_period_label]

    # Benchmark
    st.markdown("### 🏦 Benchmark")
    benchmark_name = st.selectbox("Compare against", list(BENCHMARK_TICKERS.keys()), index=0)

    # Risk-free rate
    st.markdown("### ⚙️ Settings")
    risk_free = st.slider("Risk-free rate (%)", 0.0, 10.0, 5.0, 0.25) / 100

    st.markdown("---")
    fetch_btn = st.button("🔄  Fetch Data", use_container_width=True, type="primary")

    st.markdown("""
    <br>
    <small style='color:#555;'>
    Data via <b>yfinance</b>. For educational use only.<br>
    Not financial advice.
    </small>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING  (cached per unique combination of inputs)
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=300, show_spinner="Fetching market data…")
def load_all_data(tickers: tuple, period: str, benchmark: str):
    """Fetch everything and return raw + derived objects."""
    stock_data = fetch_stock_data(list(tickers), period=period)
    bench_data = fetch_benchmark(benchmark, period=period)

    close_prices = compute_close_prices(stock_data)
    daily_returns = compute_daily_returns(close_prices)
    cumulative_returns = compute_cumulative_returns(daily_returns)

    bench_close, bench_returns, bench_cum = None, None, None
    if bench_data is not None and "Close" in bench_data.columns:
        bench_close = bench_data["Close"]
        bench_returns = bench_close.pct_change().dropna()
        bench_cum = (1 + bench_returns).cumprod() - 1

    return (
        stock_data,
        close_prices,
        daily_returns,
        cumulative_returns,
        bench_close,
        bench_returns,
        bench_cum,
    )


# Initialise session state
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False

if fetch_btn or not st.session_state.data_loaded:
    if not tickers:
        st.error("Please enter at least one ticker symbol.")
        st.stop()

    with st.spinner("Loading market data…"):
        (
            stock_data,
            close_prices,
            daily_returns,
            cumulative_returns,
            bench_close,
            bench_returns,
            bench_cum,
        ) = load_all_data(tuple(tickers), period, benchmark_name)

    if close_prices.empty:
        st.error("No valid data returned. Please check your ticker symbols.")
        st.stop()

    st.session_state.update(dict(
        stock_data=stock_data,
        close_prices=close_prices,
        daily_returns=daily_returns,
        cumulative_returns=cumulative_returns,
        bench_close=bench_close,
        bench_returns=bench_returns,
        bench_cum=bench_cum,
        tickers=list(close_prices.columns),
        data_loaded=True,
    ))

elif not st.session_state.data_loaded:
    st.info("👈 Enter tickers in the sidebar and click **Fetch Data** to begin.")
    st.stop()

# Pull from session state
stock_data       = st.session_state.stock_data
close_prices     = st.session_state.close_prices
daily_returns    = st.session_state.daily_returns
cumulative_returns = st.session_state.cumulative_returns
bench_close      = st.session_state.bench_close
bench_returns    = st.session_state.bench_returns
bench_cum        = st.session_state.bench_cum
active_tickers   = st.session_state.tickers

# Pre-compute metrics (cheap, no network)
metrics_list = compute_stock_metrics(daily_returns, risk_free_rate=risk_free)
metrics_df   = metrics_to_dataframe(metrics_list)
corr_matrix  = compute_correlation_matrix(daily_returns)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN HEADER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("# 📊 Market Intelligence Dashboard")
st.caption(
    f"Showing **{', '.join(active_tickers)}** · Period: **{selected_period_label}** · "
    f"Benchmark: **{benchmark_name}**"
)


# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════

tabs = st.tabs([
    "🏠 Overview",
    "⚖️ Risk Analysis",
    "🔗 Correlation",
    "📉 Trend Analysis",
    "💼 Portfolio",
    "💡 Smart Insights",
])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 — MARKET OVERVIEW
# ──────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    st.markdown("## Market Overview")

    # ── KPI row ──────────────────────────────────────────────────────────────
    top_gainer = max(metrics_list, key=lambda m: m.total_return)
    worst_perf  = min(metrics_list, key=lambda m: m.total_return)
    best_sharpe = max(metrics_list, key=lambda m: m.sharpe_ratio)

    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        st.metric(
            "🏆 Top Gainer",
            top_gainer.ticker,
            f"{top_gainer.total_return:+.1%}",
        )
    with kpi_cols[1]:
        st.metric(
            "📉 Worst Performer",
            worst_perf.ticker,
            f"{worst_perf.total_return:+.1%}",
            delta_color="inverse",
        )
    with kpi_cols[2]:
        st.metric(
            "⚡ Highest Volatility",
            max(metrics_list, key=lambda m: m.volatility).ticker,
            f"{max(metrics_list, key=lambda m: m.volatility).volatility:.1%} ann.",
        )
    with kpi_cols[3]:
        st.metric(
            "📐 Best Sharpe",
            best_sharpe.ticker,
            f"{best_sharpe.sharpe_ratio:.2f}",
        )

    st.markdown("---")

    # ── Price trend ───────────────────────────────────────────────────────────
    st.plotly_chart(
        plot_price_trend(close_prices, bench_close, benchmark_name),
        use_container_width=True,
    )

    col_l, col_r = st.columns(2)

    # ── Cumulative returns ────────────────────────────────────────────────────
    with col_l:
        st.plotly_chart(
            plot_cumulative_returns(cumulative_returns, bench_cum, benchmark_name),
            use_container_width=True,
        )

    # ── Candlestick for one ticker ────────────────────────────────────────────
    with col_r:
        cs_ticker = st.selectbox("Candlestick — Select ticker", active_tickers, key="cs_sel")
        if cs_ticker in stock_data:
            st.plotly_chart(
                plot_candlestick(stock_data[cs_ticker], cs_ticker),
                use_container_width=True,
            )

    # ── Daily returns ─────────────────────────────────────────────────────────
    with st.expander("📊 Daily Returns (expand)", expanded=False):
        st.plotly_chart(
            plot_daily_returns(daily_returns),
            use_container_width=True,
        )

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.markdown("### 📋 Key Metrics Summary")
    display_df = metrics_df[["total_return", "annualized_return", "volatility",
                              "sharpe_ratio", "max_drawdown", "win_rate"]].copy()
    display_df.columns = ["Total Return", "Ann. Return", "Volatility",
                          "Sharpe", "Max Drawdown", "Win Rate"]

    st.dataframe(
        display_df.style
            .format({
                "Total Return": "{:.2%}",
                "Ann. Return": "{:.2%}",
                "Volatility": "{:.2%}",
                "Sharpe": "{:.2f}",
                "Max Drawdown": "{:.2%}",
                "Win Rate": "{:.2%}",
            })
            .background_gradient(subset=["Sharpe"], cmap="RdYlGn")
            .background_gradient(subset=["Total Return"], cmap="RdYlGn"),
        use_container_width=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 — RISK ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.markdown("## Risk Analysis")

    # Per-stock KPI metrics
    ra_cols = st.columns(len(active_tickers))
    for col, m in zip(ra_cols, metrics_list):
        with col:
            st.metric(f"{m.ticker} — Sharpe", f"{m.sharpe_ratio:.2f}")
            st.metric("Volatility", f"{m.volatility:.1%}")
            st.metric("Max Drawdown", f"{m.max_drawdown:.1%}", delta_color="inverse")

    st.markdown("---")

    # Risk vs Return scatter
    st.plotly_chart(
        plot_risk_return_scatter(metrics_df),
        use_container_width=True,
    )

    # Drawdown chart
    st.markdown("### 📉 Drawdown Over Time")
    dd_fig = go.Figure()
    for i, ticker in enumerate(active_tickers):
        if ticker not in daily_returns.columns:
            continue
        cum = (1 + daily_returns[ticker]).cumprod()
        rolling_max = cum.cummax()
        dd = (cum - rolling_max) / rolling_max
        dd_fig.add_trace(go.Scatter(
            x=dd.index,
            y=dd,
            fill="tozeroy",
            name=ticker,
            line=dict(color=px.colors.qualitative.Bold[i % 10], width=1),
            fillcolor=f"rgba({','.join(str(int(c*255)) for c in px.colors.unconvert_from_PDF_string(px.colors.qualitative.Bold[i % 10])[1:])},0.2)"
            if False else None,   # skip complex alpha; keep line fill
            hovertemplate=f"<b>{ticker}</b> %{{x|%b %d}}: %{{y:.1%}}<extra></extra>",
        ))

    dd_fig.update_layout(
        title="Drawdown from Peak",
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="#e0e0e0"),
        xaxis=dict(gridcolor="#2a2d3e"),
        yaxis=dict(gridcolor="#2a2d3e", tickformat=".0%"),
        hovermode="x unified",
    )
    dd_fig.add_hline(y=0, line_color="#444", line_width=1)
    st.plotly_chart(dd_fig, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 — CORRELATION & DIVERSIFICATION
# ──────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.markdown("## Correlation & Diversification")

    if len(active_tickers) < 2:
        st.warning("Add at least 2 tickers to see correlation analysis.")
    else:
        col_heat, col_ins = st.columns([3, 2])

        with col_heat:
            heatmap_fig = plot_correlation_heatmap(corr_matrix)
            st.pyplot(heatmap_fig, use_container_width=True)

        with col_ins:
            st.markdown("### 🧠 Diversification Insights")
            insights = suggest_diversification(corr_matrix)
            for ins in insights:
                st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)

        st.markdown("### 📊 Correlation Table")
        st.dataframe(
            corr_matrix.style
                .background_gradient(cmap="coolwarm", vmin=-1, vmax=1)
                .format("{:.2f}"),
            use_container_width=True,
        )

        # High-correlation pairs
        high_pairs = identify_high_correlations(corr_matrix, 0.75)
        if high_pairs:
            st.markdown("### ⚠️ Highly Correlated Pairs (≥ 0.75)")
            pairs_df = pd.DataFrame(high_pairs, columns=["Stock A", "Stock B", "Correlation"])
            st.dataframe(pairs_df.style.background_gradient(subset=["Correlation"],
                                                             cmap="Reds"), use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 — TREND ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
with tabs[3]:
    st.markdown("## Trend Analysis — Moving Averages & Signals")

    ta_ticker = st.selectbox("Select ticker for trend analysis", active_tickers, key="ta_sel")

    if ta_ticker in stock_data and "Close" in stock_data[ta_ticker]:
        close_series = stock_data[ta_ticker]["Close"]
        ma_df = compute_moving_averages(close_series, 20, 50)
        signals_df = detect_crossover_signals(ma_df, 20, 50)

        # Summary signal counts
        n_golden = signals_df["golden_cross"].sum()
        n_death  = signals_df["death_cross"].sum()

        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.metric("🟢 Golden Crosses", int(n_golden), help="Short MA crossed above Long MA (buy signal)")
        with sc2:
            st.metric("🔴 Death Crosses", int(n_death), help="Short MA crossed below Long MA (sell signal)")
        with sc3:
            latest_close = float(close_series.iloc[-1])
            ma20_latest = float(ma_df["MA_20"].iloc[-1]) if not ma_df["MA_20"].isna().all() else None
            ma50_latest = float(ma_df["MA_50"].iloc[-1]) if not ma_df["MA_50"].isna().all() else None
            if ma20_latest and ma50_latest:
                signal_text = "🟢 Bullish" if ma20_latest > ma50_latest else "🔴 Bearish"
                st.metric("Current Signal", signal_text)

        st.plotly_chart(
            plot_moving_averages(signals_df, ta_ticker),
            use_container_width=True,
        )

        # Signal log
        golden_dates = signals_df[signals_df["golden_cross"]].index.strftime("%Y-%m-%d").tolist()
        death_dates  = signals_df[signals_df["death_cross"]].index.strftime("%Y-%m-%d").tolist()

        if golden_dates or death_dates:
            st.markdown("### 📅 Signal Log")
            sig_col1, sig_col2 = st.columns(2)
            with sig_col1:
                st.markdown("**🟢 Golden Cross dates (Buy)**")
                for d in golden_dates:
                    st.markdown(f'<span class="badge-buy">BUY  {d}</span><br>', unsafe_allow_html=True)
            with sig_col2:
                st.markdown("**🔴 Death Cross dates (Sell)**")
                for d in death_dates:
                    st.markdown(f'<span class="badge-sell">SELL  {d}</span><br>', unsafe_allow_html=True)
    else:
        st.warning(f"No data available for {ta_ticker}.")


# ──────────────────────────────────────────────────────────────────────────────
# TAB 5 — PORTFOLIO SIMULATOR
# ──────────────────────────────────────────────────────────────────────────────
with tabs[4]:
    st.markdown("## Portfolio Simulator")

    st.info(
        "Adjust the weight sliders below. Weights are automatically normalised to sum to 100%.",
        icon="💡",
    )

    # Weight sliders
    raw_weights = {}
    slider_cols = st.columns(min(len(active_tickers), 5))
    for i, ticker in enumerate(active_tickers):
        col = slider_cols[i % len(slider_cols)]
        with col:
            raw_weights[ticker] = st.slider(
                ticker,
                min_value=0,
                max_value=100,
                value=round(100 // len(active_tickers)),
                step=5,
                key=f"w_{ticker}",
            )

    # Build normalised portfolio
    portfolio = from_slider_values(active_tickers, [raw_weights[t] for t in active_tickers])
    norm_weights = portfolio.weights

    # Show normalised allocation pie
    pie_col, kpi_col = st.columns([2, 3])
    with pie_col:
        pie_fig = px.pie(
            names=list(norm_weights.keys()),
            values=list(norm_weights.values()),
            title="Portfolio Allocation",
            color_discrete_sequence=px.colors.qualitative.Bold,
            hole=0.4,
        )
        pie_fig.update_layout(
            paper_bgcolor="#0f1117",
            font=dict(color="#e0e0e0"),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with kpi_col:
        port_metrics = compute_portfolio_metrics(
            daily_returns, norm_weights,
            benchmark_returns=bench_returns,
            risk_free_rate=risk_free,
        )

        pm1, pm2, pm3 = st.columns(3)
        with pm1:
            st.metric(
                "📈 Ann. Return",
                f"{port_metrics.portfolio_return:.2%}",
                delta=f"vs bench: {port_metrics.excess_return:+.2%}" if port_metrics.excess_return else None,
            )
        with pm2:
            st.metric("📊 Volatility", f"{port_metrics.portfolio_volatility:.2%}")
        with pm3:
            st.metric("📐 Sharpe Ratio", f"{port_metrics.portfolio_sharpe:.2f}")

        if port_metrics.benchmark_return is not None:
            st.metric("🏦 Benchmark Return", f"{port_metrics.benchmark_return:.2%}")

    # Portfolio vs benchmark chart
    port_cum = compute_portfolio_timeseries(daily_returns, norm_weights)
    st.plotly_chart(
        plot_portfolio_vs_benchmark(port_cum, bench_cum, benchmark_name),
        use_container_width=True,
    )

    # ── Monte Carlo efficient frontier ────────────────────────────────────────
    with st.expander("🎲 Efficient Frontier (Monte Carlo)", expanded=False):
        n_sims = st.slider("Number of simulations", 500, 5000, 2000, 500)
        if st.button("Run Monte Carlo"):
            with st.spinner("Simulating portfolios…"):
                mc_df = monte_carlo_portfolios(
                    daily_returns, n_sims, risk_free_rate=risk_free
                )

            mc_fig = px.scatter(
                mc_df,
                x="Volatility",
                y="Return",
                color="Sharpe",
                color_continuous_scale="Viridis",
                labels={"Volatility": "Annualised Volatility", "Return": "Annualised Return"},
                title="Monte Carlo Efficient Frontier",
                opacity=0.6,
            )

            # Mark current portfolio
            mc_fig.add_trace(go.Scatter(
                x=[port_metrics.portfolio_volatility],
                y=[port_metrics.portfolio_return],
                mode="markers",
                name="Your Portfolio",
                marker=dict(size=14, color="#ff5722", symbol="star",
                            line=dict(width=2, color="#fff")),
            ))

            mc_fig.update_layout(
                paper_bgcolor="#0f1117",
                plot_bgcolor="#0f1117",
                font=dict(color="#e0e0e0"),
                xaxis=dict(gridcolor="#2a2d3e", tickformat=".0%"),
                yaxis=dict(gridcolor="#2a2d3e", tickformat=".0%"),
            )
            st.plotly_chart(mc_fig, use_container_width=True)

            # Show optimal allocations
            max_sharpe_w = get_max_sharpe_portfolio(mc_df, active_tickers)
            min_vol_w    = get_min_vol_portfolio(mc_df, active_tickers)

            oc1, oc2 = st.columns(2)
            with oc1:
                st.markdown("**🎯 Max Sharpe Weights**")
                st.dataframe(
                    pd.Series(max_sharpe_w, name="Weight").to_frame()
                    .style.format("{:.1%}"),
                    use_container_width=True,
                )
            with oc2:
                st.markdown("**🛡️ Min Volatility Weights**")
                st.dataframe(
                    pd.Series(min_vol_w, name="Weight").to_frame()
                    .style.format("{:.1%}"),
                    use_container_width=True,
                )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 6 — SMART INSIGHTS
# ──────────────────────────────────────────────────────────────────────────────
with tabs[5]:
    st.markdown("## 💡 Smart Insights Panel")

    # Build portfolio metrics for insights
    default_weights = equal_weight_portfolio(active_tickers).weights
    port_m_for_insights = compute_portfolio_metrics(
        daily_returns, default_weights,
        benchmark_returns=bench_returns,
        risk_free_rate=risk_free,
    )

    insights = generate_smart_insights(metrics_list, corr_matrix, port_m_for_insights)

    for insight in insights:
        st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)

    # ── Detailed stats table ──────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Full Statistics Table")

    full_df = metrics_df.copy()
    full_df.columns = [c.replace("_", " ").title() for c in full_df.columns]
    pct_cols = ["Total Return", "Annualized Return", "Volatility", "Max Drawdown", "Win Rate"]
    fmt_dict = {c: "{:.2%}" for c in pct_cols if c in full_df.columns}
    fmt_dict["Sharpe Ratio"] = "{:.2f}"

    st.dataframe(
        full_df.style
            .format(fmt_dict)
            .background_gradient(subset=["Sharpe Ratio"], cmap="RdYlGn")
            .background_gradient(subset=["Total Return"], cmap="RdYlGn")
            .background_gradient(subset=["Max Drawdown"], cmap="RdYlGn_r"),
        use_container_width=True,
    )

    # ── Return distribution (violin) ─────────────────────────────────────────
    st.markdown("### 📊 Return Distribution")
    violin_data = daily_returns.melt(var_name="Ticker", value_name="Daily Return")
    violin_fig = px.violin(
        violin_data,
        x="Ticker",
        y="Daily Return",
        color="Ticker",
        box=True,
        points="outliers",
        color_discrete_sequence=px.colors.qualitative.Bold,
        title="Daily Return Distribution per Stock",
    )
    violin_fig.update_layout(
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="#e0e0e0"),
        yaxis=dict(gridcolor="#2a2d3e", tickformat=".1%"),
        xaxis=dict(gridcolor="#2a2d3e"),
        showlegend=False,
    )
    st.plotly_chart(violin_fig, use_container_width=True)

    # ── Rolling Sharpe ────────────────────────────────────────────────────────
    st.markdown("### 📐 Rolling 30-Day Sharpe Ratio")
    roll_sharpe_fig = go.Figure()
    daily_rf = risk_free / TRADING_DAYS
    for i, ticker in enumerate(active_tickers):
        if ticker not in daily_returns.columns:
            continue
        ret = daily_returns[ticker]
        roll_mean = (ret - daily_rf).rolling(30).mean()
        roll_std  = ret.rolling(30).std()
        roll_sharpe = (roll_mean / roll_std) * np.sqrt(TRADING_DAYS)
        roll_sharpe_fig.add_trace(go.Scatter(
            x=roll_sharpe.index,
            y=roll_sharpe,
            name=ticker,
            line=dict(color=px.colors.qualitative.Bold[i % 10], width=1.5),
        ))

    roll_sharpe_fig.update_layout(
        paper_bgcolor="#0f1117",
        plot_bgcolor="#0f1117",
        font=dict(color="#e0e0e0"),
        xaxis=dict(gridcolor="#2a2d3e"),
        yaxis=dict(gridcolor="#2a2d3e"),
        hovermode="x unified",
    )
    roll_sharpe_fig.add_hline(y=1, line_color="#26a69a", line_dash="dot",
                               annotation_text="Sharpe = 1", annotation_font_color="#26a69a")
    st.plotly_chart(roll_sharpe_fig, use_container_width=True)