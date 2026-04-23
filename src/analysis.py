"""
analysis.py
-----------
Pure financial computation layer.
All functions are stateless: they take DataFrames / Series and return results.
No Streamlit or plotting code lives here.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


# ── Data containers ───────────────────────────────────────────────────────────

@dataclass
class StockMetrics:
    """Holds per-ticker risk/return KPIs."""
    ticker: str
    total_return: float        # decimal (0.12 = 12 %)
    annualized_return: float
    volatility: float          # annualised std dev of returns
    sharpe_ratio: float
    max_drawdown: float
    win_rate: float            # fraction of positive-return days


@dataclass
class PortfolioMetrics:
    """Holds aggregate portfolio KPIs."""
    portfolio_return: float
    portfolio_volatility: float
    portfolio_sharpe: float
    benchmark_return: float | None
    excess_return: float | None


# ── Per-stock metrics ─────────────────────────────────────────────────────────

TRADING_DAYS = 252          # standard annualisation factor
RISK_FREE_RATE = 0.05       # 5 % annual risk-free rate assumption


def compute_stock_metrics(
    daily_returns: pd.DataFrame,
    risk_free_rate: float = RISK_FREE_RATE,
) -> list[StockMetrics]:
    """
    Compute risk/return metrics for every ticker column in *daily_returns*.

    Args:
        daily_returns:   DataFrame of daily pct returns (rows=dates, cols=tickers).
        risk_free_rate:  Annual risk-free rate used for Sharpe calculation.

    Returns:
        List of StockMetrics, one per ticker.
    """
    metrics = []
    daily_rf = risk_free_rate / TRADING_DAYS

    for ticker in daily_returns.columns:
        ret = daily_returns[ticker].dropna()

        if ret.empty:
            continue

        # Annualised total return (CAGR proxy)
        total_ret = (1 + ret).prod() - 1
        n_years = len(ret) / TRADING_DAYS
        ann_ret = (1 + total_ret) ** (1 / max(n_years, 1e-6)) - 1

        # Annualised volatility
        vol = ret.std() * np.sqrt(TRADING_DAYS)

        # Sharpe ratio (annualised)
        excess_daily = ret - daily_rf
        sharpe = (excess_daily.mean() / ret.std() * np.sqrt(TRADING_DAYS)
                  if ret.std() > 0 else 0.0)

        # Maximum drawdown
        cum = (1 + ret).cumprod()
        rolling_max = cum.cummax()
        drawdown = (cum - rolling_max) / rolling_max
        max_dd = drawdown.min()

        # Win rate
        win_rate = (ret > 0).mean()

        metrics.append(StockMetrics(
            ticker=ticker,
            total_return=round(float(total_ret), 6),
            annualized_return=round(float(ann_ret), 6),
            volatility=round(float(vol), 6),
            sharpe_ratio=round(float(sharpe), 4),
            max_drawdown=round(float(max_dd), 6),
            win_rate=round(float(win_rate), 4),
        ))

    return metrics


def metrics_to_dataframe(metrics: list[StockMetrics]) -> pd.DataFrame:
    """Convert a list of StockMetrics to a tidy DataFrame for display."""
    rows = [vars(m) for m in metrics]
    df = pd.DataFrame(rows).set_index("ticker")
    return df


# ── Correlation & diversification ─────────────────────────────────────────────

def compute_correlation_matrix(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation matrix of daily returns."""
    return daily_returns.corr()


def identify_high_correlations(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.80,
) -> list[tuple[str, str, float]]:
    """
    Find stock pairs whose correlation exceeds *threshold*.

    Returns:
        List of (ticker_a, ticker_b, correlation) tuples (upper triangle only).
    """
    pairs = []
    tickers = corr_matrix.columns.tolist()
    for i, a in enumerate(tickers):
        for b in tickers[i + 1:]:
            corr_val = corr_matrix.loc[a, b]
            if abs(corr_val) >= threshold:
                pairs.append((a, b, round(float(corr_val), 4)))
    return pairs


def suggest_diversification(
    corr_matrix: pd.DataFrame,
    high_threshold: float = 0.80,
) -> list[str]:
    """
    Return plain-English diversification insights based on correlations.

    Returns:
        List of insight strings.
    """
    insights: list[str] = []
    high_pairs = identify_high_correlations(corr_matrix, high_threshold)

    if not high_pairs:
        insights.append(
            "✅ Your portfolio shows good diversification — no stock pairs "
            f"exceed a {high_threshold:.0%} correlation threshold."
        )
    else:
        for a, b, val in high_pairs:
            insights.append(
                f"⚠️ {a} and {b} are highly correlated ({val:.2f}). "
                "Consider replacing one with an asset from a different sector."
            )

    avg_corr = (corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape, dtype=bool), k=1))
        .stack().mean())
    if avg_corr > 0.6:
        insights.append(
            f"📊 Average pairwise correlation is {avg_corr:.2f} — the portfolio "
            "is heavily concentrated. Adding bonds, commodities, or international "
            "equities could reduce overall risk."
        )
    elif avg_corr < 0.3:
        insights.append(
            f"📊 Average pairwise correlation is {avg_corr:.2f} — excellent "
            "diversification across your holdings."
        )

    return insights


# ── Moving averages & signals ─────────────────────────────────────────────────

def compute_moving_averages(
    close_series: pd.Series,
    short_window: int = 20,
    long_window: int = 50,
) -> pd.DataFrame:
    """
    Compute short and long simple moving averages.

    Returns:
        DataFrame with columns: Close, MA_short, MA_long.
    """
    df = close_series.to_frame(name="Close")
    df[f"MA_{short_window}"] = df["Close"].rolling(short_window).mean()
    df[f"MA_{long_window}"] = df["Close"].rolling(long_window).mean()
    return df


def detect_crossover_signals(
    ma_df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50,
) -> pd.DataFrame:
    """
    Detect Golden Cross (buy) and Death Cross (sell) events.

    A Golden Cross occurs when the short MA crosses above the long MA.
    A Death Cross occurs when the short MA crosses below the long MA.

    Returns:
        DataFrame with two boolean columns: golden_cross, death_cross.
    """
    short_col = f"MA_{short_window}"
    long_col = f"MA_{long_window}"

    df = ma_df.copy()
    df["signal"] = np.where(df[short_col] > df[long_col], 1, 0)
    df["signal_change"] = df["signal"].diff()

    df["golden_cross"] = df["signal_change"] == 1   # short crosses above long
    df["death_cross"] = df["signal_change"] == -1   # short crosses below long
    return df


# ── Portfolio ─────────────────────────────────────────────────────────────────

def compute_portfolio_metrics(
    daily_returns: pd.DataFrame,
    weights: dict[str, float],
    benchmark_returns: pd.Series | None = None,
    risk_free_rate: float = RISK_FREE_RATE,
) -> PortfolioMetrics:
    """
    Calculate portfolio-level return, volatility, and Sharpe ratio.

    Args:
        daily_returns:      DataFrame of per-ticker daily returns.
        weights:            {ticker: weight} dict; values should sum to 1.
        benchmark_returns:  Optional benchmark return series for comparison.
        risk_free_rate:     Annual risk-free rate.

    Returns:
        PortfolioMetrics dataclass.
    """
    # Align weights with available tickers
    tickers = [t for t in weights if t in daily_returns.columns]
    w = np.array([weights[t] for t in tickers])
    w = w / w.sum()                        # normalise so weights sum to 1

    port_returns = daily_returns[tickers].dropna() @ w

    # Annualised return
    total_ret = (1 + port_returns).prod() - 1
    n_years = len(port_returns) / TRADING_DAYS
    ann_ret = (1 + total_ret) ** (1 / max(n_years, 1e-6)) - 1

    # Annualised volatility
    port_vol = port_returns.std() * np.sqrt(TRADING_DAYS)

    # Sharpe ratio
    daily_rf = risk_free_rate / TRADING_DAYS
    excess = port_returns - daily_rf
    sharpe = (excess.mean() / port_returns.std() * np.sqrt(TRADING_DAYS)
              if port_returns.std() > 0 else 0.0)

    # Benchmark comparison
    bench_ret, excess_ret = None, None
    if benchmark_returns is not None:
        aligned = benchmark_returns.reindex(port_returns.index).dropna()
        bench_total = (1 + aligned).prod() - 1
        bench_years = len(aligned) / TRADING_DAYS
        bench_ret = (1 + bench_total) ** (1 / max(bench_years, 1e-6)) - 1
        excess_ret = ann_ret - bench_ret

    return PortfolioMetrics(
        portfolio_return=round(float(ann_ret), 6),
        portfolio_volatility=round(float(port_vol), 6),
        portfolio_sharpe=round(float(sharpe), 4),
        benchmark_return=round(float(bench_ret), 6) if bench_ret is not None else None,
        excess_return=round(float(excess_ret), 6) if excess_ret is not None else None,
    )


def compute_portfolio_timeseries(
    daily_returns: pd.DataFrame,
    weights: dict[str, float],
) -> pd.Series:
    """
    Return a daily cumulative-return series for the weighted portfolio.

    Returns:
        pd.Series indexed by date, representing growth of $1.
    """
    tickers = [t for t in weights if t in daily_returns.columns]
    w = np.array([weights[t] for t in tickers])
    w = w / w.sum()

    port_returns = daily_returns[tickers].dropna() @ w
    return (1 + port_returns).cumprod() - 1


# ── Smart insights ────────────────────────────────────────────────────────────

def generate_smart_insights(
    metrics_list: list[StockMetrics],
    corr_matrix: pd.DataFrame,
    portfolio_metrics: PortfolioMetrics | None = None,
) -> list[str]:
    """
    Produce plain-English investment insights from computed metrics.

    Returns:
        List of insight strings ready to display in the UI.
    """
    insights: list[str] = []

    if not metrics_list:
        return ["No data available for insights."]

    # Sort by Sharpe
    sorted_by_sharpe = sorted(metrics_list, key=lambda m: m.sharpe_ratio, reverse=True)
    best = sorted_by_sharpe[0]
    worst_sharpe = sorted_by_sharpe[-1]

    sorted_by_return = sorted(metrics_list, key=lambda m: m.total_return, reverse=True)
    top_gainer = sorted_by_return[0]
    worst_performer = sorted_by_return[-1]

    insights.append(
        f"🏆 **Best risk-adjusted pick**: {best.ticker} with a Sharpe ratio of "
        f"{best.sharpe_ratio:.2f} — it delivers the most return per unit of risk."
    )

    if top_gainer.ticker != best.ticker:
        insights.append(
            f"📈 **Top gainer**: {top_gainer.ticker} returned "
            f"{top_gainer.total_return:.1%} over the period, but carries "
            f"{'high' if top_gainer.volatility > 0.35 else 'moderate'} volatility "
            f"({top_gainer.volatility:.1%} annualised)."
        )

    if worst_performer.total_return < 0:
        insights.append(
            f"📉 **Worst performer**: {worst_performer.ticker} lost "
            f"{abs(worst_performer.total_return):.1%}. Review fundamentals before "
            "holding further."
        )

    # Volatility flags
    high_vol = [m for m in metrics_list if m.volatility > 0.40]
    if high_vol:
        names = ", ".join(m.ticker for m in high_vol)
        insights.append(
            f"⚡ **High-volatility alert**: {names} show annualised volatility "
            f"above 40% — suitable only for high risk-tolerance investors."
        )

    # Correlation insights
    div_insights = suggest_diversification(corr_matrix)
    insights.extend(div_insights)

    # Portfolio-level insight
    if portfolio_metrics:
        if portfolio_metrics.portfolio_sharpe > 1.0:
            insights.append(
                f"✅ **Portfolio Sharpe of {portfolio_metrics.portfolio_sharpe:.2f}** "
                "is above 1.0 — this is considered a good risk-adjusted return."
            )
        elif portfolio_metrics.portfolio_sharpe < 0.5:
            insights.append(
                f"⚠️ **Portfolio Sharpe of {portfolio_metrics.portfolio_sharpe:.2f}** "
                "is below 0.5 — consider rebalancing towards higher-quality stocks."
            )

        if portfolio_metrics.excess_return is not None:
            direction = "outperformed" if portfolio_metrics.excess_return > 0 else "underperformed"
            insights.append(
                f"📊 Your portfolio has **{direction} the benchmark** by "
                f"{abs(portfolio_metrics.excess_return):.1%} on an annualised basis."
            )

    return insights