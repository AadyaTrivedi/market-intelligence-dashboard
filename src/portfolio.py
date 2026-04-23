"""
portfolio.py
------------
Portfolio construction helpers: weight normalisation, equal-weight defaults,
efficient-frontier sampling (Monte Carlo), and weight serialisation utilities.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class Portfolio:
    """Represents a user-defined portfolio allocation."""
    tickers: list[str]
    weights: dict[str, float]   # {ticker: decimal weight}, should sum to 1

    @property
    def weight_series(self) -> pd.Series:
        return pd.Series(self.weights)

    def is_valid(self, tolerance: float = 0.01) -> bool:
        """Return True if weights sum to approximately 1."""
        total = sum(self.weights.values())
        return abs(total - 1.0) <= tolerance

    def normalise(self) -> "Portfolio":
        """Return a new Portfolio with weights re-normalised to sum to 1."""
        total = sum(self.weights.values())
        if total == 0:
            eq_w = 1 / len(self.tickers)
            normed = {t: eq_w for t in self.tickers}
        else:
            normed = {t: w / total for t, w in self.weights.items()}
        return Portfolio(tickers=self.tickers, weights=normed)


# ── Factory helpers ───────────────────────────────────────────────────────────

def equal_weight_portfolio(tickers: list[str]) -> Portfolio:
    """Create an equal-weight portfolio for the given tickers."""
    w = 1 / len(tickers)
    return Portfolio(tickers=tickers, weights={t: w for t in tickers})


def from_slider_values(
    tickers: list[str],
    raw_weights: list[float],
) -> Portfolio:
    """
    Build a Portfolio from raw slider values (not necessarily summing to 1).

    The weights are normalised automatically.
    """
    weight_dict = {t: max(w, 0.0) for t, w in zip(tickers, raw_weights)}
    portfolio = Portfolio(tickers=tickers, weights=weight_dict)
    return portfolio.normalise()


# ── Monte Carlo efficient frontier ───────────────────────────────────────────

def monte_carlo_portfolios(
    daily_returns: pd.DataFrame,
    n_portfolios: int = 3000,
    risk_free_rate: float = 0.05,
    trading_days: int = 252,
) -> pd.DataFrame:
    """
    Generate random portfolio allocations to approximate the efficient frontier.

    Args:
        daily_returns:  DataFrame of per-ticker daily returns.
        n_portfolios:   Number of random portfolios to simulate.
        risk_free_rate: Annual risk-free rate for Sharpe computation.
        trading_days:   Annualisation factor.

    Returns:
        DataFrame with columns: Return, Volatility, Sharpe, and one weight
        column per ticker.
    """
    tickers = daily_returns.columns.tolist()
    n_assets = len(tickers)
    daily_rf = risk_free_rate / trading_days

    results = []
    for _ in range(n_portfolios):
        # Random weights
        w = np.random.dirichlet(np.ones(n_assets))   # sums to 1 by construction
        port_ret = daily_returns @ w

        ann_ret = port_ret.mean() * trading_days
        ann_vol = port_ret.std() * np.sqrt(trading_days)
        excess = port_ret - daily_rf
        sharpe = excess.mean() / port_ret.std() * np.sqrt(trading_days) if port_ret.std() > 0 else 0

        row = {"Return": ann_ret, "Volatility": ann_vol, "Sharpe": sharpe}
        row.update({f"w_{t}": round(float(wi), 4) for t, wi in zip(tickers, w)})
        results.append(row)

    return pd.DataFrame(results)


def get_max_sharpe_portfolio(mc_df: pd.DataFrame, tickers: list[str]) -> dict[str, float]:
    """
    Extract weights of the max-Sharpe portfolio from Monte Carlo results.

    Returns:
        {ticker: weight} dict.
    """
    best = mc_df.loc[mc_df["Sharpe"].idxmax()]
    return {t: float(best[f"w_{t}"]) for t in tickers}


def get_min_vol_portfolio(mc_df: pd.DataFrame, tickers: list[str]) -> dict[str, float]:
    """
    Extract weights of the minimum-volatility portfolio from Monte Carlo results.

    Returns:
        {ticker: weight} dict.
    """
    best = mc_df.loc[mc_df["Volatility"].idxmin()]
    return {t: float(best[f"w_{t}"]) for t in tickers}