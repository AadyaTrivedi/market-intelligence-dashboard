"""
visualization.py
----------------
All chart-building functions.  Each function returns a Plotly Figure or a
Matplotlib / Seaborn Figure — nothing is rendered here.  The Streamlit app
calls st.plotly_chart() or st.pyplot() on the returned objects.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

# ── Shared colour palette ────────────────────────────────────────────────────
PALETTE = px.colors.qualitative.Bold          # vibrant, distinct colours
BG_COLOR = "#0f1117"                          # dark background (matches Streamlit dark)
PAPER_BG = "#0f1117"
GRID_COLOR = "#2a2d3e"
FONT_COLOR = "#e0e0e0"

PLOTLY_LAYOUT = dict(
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=BG_COLOR,
    font=dict(color=FONT_COLOR, family="Inter, sans-serif", size=12),
    xaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
    yaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID_COLOR, borderwidth=1),
    margin=dict(l=10, r=10, t=50, b=10),
    hovermode="x unified",
)


def _apply_layout(fig: go.Figure, title: str = "", **overrides) -> go.Figure:
    """Apply the shared dark layout to any Plotly figure."""
    layout = {**PLOTLY_LAYOUT, "title": dict(text=title, font=dict(size=16))}
    layout.update(overrides)
    fig.update_layout(**layout)
    return fig


# ── 1. Price trend ────────────────────────────────────────────────────────────

def plot_price_trend(
    close_prices: pd.DataFrame,
    benchmark_close: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> go.Figure:
    """
    Interactive multi-line chart of closing prices.

    Optionally overlays the benchmark on a secondary y-axis so scale
    differences don't crush stock lines.
    """
    fig = go.Figure()

    for i, ticker in enumerate(close_prices.columns):
        color = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=close_prices.index,
            y=close_prices[ticker],
            name=ticker,
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{ticker}</b><br>%{{x|%b %d, %Y}}<br>Price: $%{{y:.2f}}<extra></extra>",
        ))

    if benchmark_close is not None:
        fig.add_trace(go.Scatter(
            x=benchmark_close.index,
            y=benchmark_close,
            name=benchmark_name,
            line=dict(color="#888888", width=1.5, dash="dot"),
            yaxis="y2",
            hovertemplate=f"<b>{benchmark_name}</b><br>%{{x|%b %d, %Y}}<br>%{{y:,.0f}}<extra></extra>",
        ))
        fig.update_layout(
            yaxis2=dict(
                overlaying="y",
                side="right",
                showgrid=False,
                tickfont=dict(color="#888888"),
                title=dict(text=benchmark_name, font=dict(color="#888888")),
            )
        )

    _apply_layout(fig, "📈 Stock Price Trends")
    fig.update_yaxes(tickprefix="$")
    return fig


# ── 2. Candlestick chart ──────────────────────────────────────────────────────

def plot_candlestick(ohlcv: pd.DataFrame, ticker: str) -> go.Figure:
    """
    OHLCV candlestick chart with volume bars on a secondary axis.
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=ohlcv.index,
        open=ohlcv["Open"],
        high=ohlcv["High"],
        low=ohlcv["Low"],
        close=ohlcv["Close"],
        name=ticker,
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ), row=1, col=1)

    # Volume bars
    colors = [
        "#26a69a" if c >= o else "#ef5350"
        for c, o in zip(ohlcv["Close"], ohlcv["Open"])
    ]
    fig.add_trace(go.Bar(
        x=ohlcv.index,
        y=ohlcv["Volume"],
        name="Volume",
        marker_color=colors,
        opacity=0.7,
    ), row=2, col=1)

    fig.update_layout(
        title=dict(text=f"🕯 {ticker} Candlestick Chart", font=dict(size=16)),
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=BG_COLOR,
        font=dict(color=FONT_COLOR),
        xaxis_rangeslider_visible=False,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, showgrid=True)
    fig.update_yaxes(gridcolor=GRID_COLOR, showgrid=True)
    return fig


# ── 3. Returns ────────────────────────────────────────────────────────────────

def plot_daily_returns(daily_returns: pd.DataFrame) -> go.Figure:
    """Bar chart of daily returns per ticker (one subplot each)."""
    n = len(daily_returns.columns)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.04)

    for i, ticker in enumerate(daily_returns.columns):
        color = PALETTE[i % len(PALETTE)]
        ret = daily_returns[ticker]
        bar_colors = [
            "#26a69a" if v >= 0 else "#ef5350"
            for v in ret
        ]
        fig.add_trace(go.Bar(
            x=ret.index,
            y=ret,
            name=ticker,
            marker_color=bar_colors,
            hovertemplate=f"<b>{ticker}</b> %{{x|%b %d}}: %{{y:.2%}}<extra></extra>",
        ), row=i + 1, col=1)

        fig.update_yaxes(
            title_text=ticker,
            tickformat=".1%",
            row=i + 1, col=1,
            gridcolor=GRID_COLOR,
        )

    _apply_layout(fig, "📊 Daily Returns")
    fig.update_layout(
        height=max(300, n * 160),
        showlegend=False,
    )
    return fig


def plot_cumulative_returns(
    cumulative_returns: pd.DataFrame,
    benchmark_cum: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> go.Figure:
    """Line chart of cumulative returns vs benchmark."""
    fig = go.Figure()

    for i, ticker in enumerate(cumulative_returns.columns):
        color = PALETTE[i % len(PALETTE)]
        fig.add_trace(go.Scatter(
            x=cumulative_returns.index,
            y=cumulative_returns[ticker],
            name=ticker,
            line=dict(color=color, width=2),
            hovertemplate=f"<b>{ticker}</b> %{{x|%b %d, %Y}}: %{{y:.1%}}<extra></extra>",
        ))

    if benchmark_cum is not None:
        fig.add_trace(go.Scatter(
            x=benchmark_cum.index,
            y=benchmark_cum,
            name=benchmark_name,
            line=dict(color="#888888", width=1.5, dash="dot"),
            hovertemplate=f"<b>{benchmark_name}</b> %{{x|%b %d, %Y}}: %{{y:.1%}}<extra></extra>",
        ))

    fig.add_hline(y=0, line_color="#555555", line_width=1)
    _apply_layout(fig, "📈 Cumulative Returns")
    fig.update_yaxes(tickformat=".0%")
    return fig


# ── 4. Risk vs Return scatter ─────────────────────────────────────────────────

def plot_risk_return_scatter(metrics_df: pd.DataFrame) -> go.Figure:
    """
    Plotly scatter: x=Volatility, y=Annualised Return.
    Marker size = Sharpe ratio, colour = Sharpe ratio heatmap.
    """
    df = metrics_df.copy()
    df["ticker"] = df.index
    df["sharpe_size"] = (df["sharpe_ratio"].clip(lower=0) + 0.5) * 20

    fig = px.scatter(
        df,
        x="volatility",
        y="annualized_return",
        size="sharpe_size",
        color="sharpe_ratio",
        text="ticker",
        hover_data={
            "ticker": True,
            "total_return": ":.2%",
            "annualized_return": ":.2%",
            "volatility": ":.2%",
            "sharpe_ratio": ":.2f",
            "max_drawdown": ":.2%",
            "sharpe_size": False,
        },
        color_continuous_scale="RdYlGn",
        labels={
            "volatility": "Annualised Volatility",
            "annualized_return": "Annualised Return",
            "sharpe_ratio": "Sharpe",
        },
    )

    fig.update_traces(
        textposition="top center",
        marker=dict(line=dict(width=1, color="#000")),
    )

    _apply_layout(fig, "⚖️ Risk vs Return (bubble size = Sharpe ratio)")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    fig.update_coloraxes(colorbar=dict(tickformat=".1f"))
    return fig


# ── 5. Correlation heatmap (Seaborn / Matplotlib) ─────────────────────────────

def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> plt.Figure:
    """
    Seaborn annotated heatmap of the correlation matrix.

    Returns a Matplotlib Figure (use st.pyplot(fig) in the app).
    """
    fig, ax = plt.subplots(figsize=(max(6, len(corr_matrix) * 1.2),
                                    max(5, len(corr_matrix) * 1.0)))
    fig.patch.set_facecolor("#0f1117")
    ax.set_facecolor("#0f1117")

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)   # hide upper triangle

    sns.heatmap(
        corr_matrix,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        linecolor="#1e2130",
        mask=mask,
        annot_kws={"size": 10, "color": "white"},
        cbar_kws={"shrink": 0.8},
    )

    ax.set_title("🔗 Correlation Matrix", color="#e0e0e0", fontsize=14, pad=12)
    ax.tick_params(colors="#e0e0e0")
    ax.xaxis.label.set_color("#e0e0e0")
    ax.yaxis.label.set_color("#e0e0e0")

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color="#e0e0e0")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#e0e0e0")

    plt.tight_layout()
    return fig


# ── 6. Moving averages & signals ──────────────────────────────────────────────

def plot_moving_averages(ma_signals_df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Plot closing price with MA20 / MA50 overlay and cross signals.

    *ma_signals_df* must be the output of analysis.detect_crossover_signals().
    """
    short_col = [c for c in ma_signals_df.columns if c.startswith("MA_") and "20" in c]
    long_col = [c for c in ma_signals_df.columns if c.startswith("MA_") and "50" in c]
    short_col = short_col[0] if short_col else None
    long_col = long_col[0] if long_col else None

    fig = go.Figure()

    # Closing price
    fig.add_trace(go.Scatter(
        x=ma_signals_df.index,
        y=ma_signals_df["Close"],
        name="Price",
        line=dict(color="#e0e0e0", width=1.5),
        hovertemplate="<b>Price</b> %{x|%b %d}: $%{y:.2f}<extra></extra>",
    ))

    if short_col:
        fig.add_trace(go.Scatter(
            x=ma_signals_df.index,
            y=ma_signals_df[short_col],
            name="MA 20",
            line=dict(color="#ffa726", width=1.5, dash="dash"),
        ))

    if long_col:
        fig.add_trace(go.Scatter(
            x=ma_signals_df.index,
            y=ma_signals_df[long_col],
            name="MA 50",
            line=dict(color="#42a5f5", width=1.5, dash="dash"),
        ))

    # Golden Cross markers
    golden = ma_signals_df[ma_signals_df["golden_cross"]]
    if not golden.empty:
        fig.add_trace(go.Scatter(
            x=golden.index,
            y=golden["Close"],
            mode="markers",
            name="Golden Cross 🟢",
            marker=dict(symbol="triangle-up", size=14, color="#26a69a",
                        line=dict(width=1, color="#fff")),
            hovertemplate="<b>Golden Cross</b><br>%{x|%b %d}: $%{y:.2f}<extra></extra>",
        ))

    # Death Cross markers
    death = ma_signals_df[ma_signals_df["death_cross"]]
    if not death.empty:
        fig.add_trace(go.Scatter(
            x=death.index,
            y=death["Close"],
            mode="markers",
            name="Death Cross 🔴",
            marker=dict(symbol="triangle-down", size=14, color="#ef5350",
                        line=dict(width=1, color="#fff")),
            hovertemplate="<b>Death Cross</b><br>%{x|%b %d}: $%{y:.2f}<extra></extra>",
        ))

    _apply_layout(fig, f"📉 {ticker} — Moving Averages & Signals")
    fig.update_yaxes(tickprefix="$")
    return fig


# ── 7. Portfolio comparison ───────────────────────────────────────────────────

def plot_portfolio_vs_benchmark(
    portfolio_cum: pd.Series,
    benchmark_cum: pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> go.Figure:
    """Cumulative return comparison: portfolio vs benchmark."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=portfolio_cum.index,
        y=portfolio_cum,
        name="My Portfolio",
        fill="tozeroy",
        fillcolor="rgba(38,166,154,0.15)",
        line=dict(color="#26a69a", width=2.5),
        hovertemplate="<b>Portfolio</b> %{x|%b %d, %Y}: %{y:.1%}<extra></extra>",
    ))

    if benchmark_cum is not None:
        fig.add_trace(go.Scatter(
            x=benchmark_cum.index,
            y=benchmark_cum,
            name=benchmark_name,
            line=dict(color="#ef9a9a", width=1.5, dash="dot"),
            hovertemplate=f"<b>{benchmark_name}</b> %{{x|%b %d, %Y}}: %{{y:.1%}}<extra></extra>",
        ))

    fig.add_hline(y=0, line_color="#555555", line_width=1)
    _apply_layout(fig, "💼 Portfolio vs Benchmark")
    fig.update_yaxes(tickformat=".0%")
    return fig