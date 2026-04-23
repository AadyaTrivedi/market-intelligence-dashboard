"""
data_loader.py
--------------
Handles all data fetching and preprocessing using yfinance.
Provides clean, normalized DataFrames for downstream analysis.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta


# ── Constants ────────────────────────────────────────────────────────────────
BENCHMARK_TICKERS = {
    "S&P 500": "^GSPC",
    "NIFTY 50": "^NSEI",
    "NASDAQ": "^IXIC",
}

DEFAULT_TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]


# ── Core fetch functions ──────────────────────────────────────────────────────

def fetch_stock_data(
    tickers: list[str],
    period: str = "1y",
    interval: str = "1d",
) -> dict[str, pd.DataFrame]:
    """
    Download OHLCV data for a list of tickers.

    Args:
        tickers:  List of ticker symbols (e.g. ["AAPL", "MSFT"]).
        period:   yfinance period string ("1mo", "3mo", "6mo", "1y", "2y", "5y").
        interval: Data frequency ("1d", "1wk", "1mo").

    Returns:
        Dictionary mapping ticker → cleaned OHLCV DataFrame.
    """
    result: dict[str, pd.DataFrame] = {}

    for ticker in tickers:
        try:
            raw = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )

            if raw.empty:
                continue

            # Flatten multi-level columns that yfinance sometimes returns
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            raw.index = pd.to_datetime(raw.index)
            raw.sort_index(inplace=True)
            result[ticker] = raw

        except Exception as exc:
            print(f"[data_loader] Warning: could not fetch {ticker} – {exc}")

    return result


def fetch_benchmark(
    benchmark_name: str = "S&P 500",
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame | None:
    """
    Download benchmark index data.

    Args:
        benchmark_name: One of the keys in BENCHMARK_TICKERS.
        period:         yfinance period string.
        interval:       Data frequency.

    Returns:
        Cleaned OHLCV DataFrame or None on failure.
    """
    ticker_symbol = BENCHMARK_TICKERS.get(benchmark_name, "^GSPC")
    data = fetch_stock_data([ticker_symbol], period=period, interval=interval)
    return data.get(ticker_symbol)


# ── Derived series ────────────────────────────────────────────────────────────

def compute_close_prices(stock_data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Combine closing prices for all tickers into a single aligned DataFrame.

    Returns:
        DataFrame with dates as index and tickers as columns.
    """
    closes: dict[str, pd.Series] = {}
    for ticker, df in stock_data.items():
        if "Close" in df.columns:
            closes[ticker] = df["Close"]

    if not closes:
        return pd.DataFrame()

    combined = pd.DataFrame(closes)
    combined.dropna(how="all", inplace=True)
    return combined


def compute_daily_returns(close_prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute percentage daily returns from a close-price DataFrame.

    Returns:
        DataFrame of daily returns (NaN on first row dropped).
    """
    returns = close_prices.pct_change().dropna()
    return returns


def compute_cumulative_returns(daily_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative returns from daily returns.

    Returns:
        DataFrame where each cell represents growth of $1 invested.
    """
    return (1 + daily_returns).cumprod() - 1


# ── Validation helpers ────────────────────────────────────────────────────────

def validate_tickers(tickers: list[str]) -> tuple[list[str], list[str]]:
    """
    Quick validation: try to fetch minimal data and classify tickers.

    Returns:
        (valid_tickers, invalid_tickers) tuple.
    """
    valid, invalid = [], []
    for ticker in tickers:
        try:
            info = yf.Ticker(ticker).fast_info
            # A ticker is valid if it has a last price
            if getattr(info, "last_price", None) is not None:
                valid.append(ticker)
            else:
                invalid.append(ticker)
        except Exception:
            invalid.append(ticker)
    return valid, invalid


def get_stock_info(ticker: str) -> dict:
    """
    Fetch basic company info (name, sector, market cap) for a ticker.

    Returns:
        Dictionary with info fields (empty dict on failure).
    """
    try:
        info = yf.Ticker(ticker).info
        return {
            "name": info.get("longName", ticker),
            "sector": info.get("sector", "N/A"),
            "market_cap": info.get("marketCap"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
        }
    except Exception:
        return {"name": ticker, "sector": "N/A", "market_cap": None, "currency": "USD", "exchange": "N/A"}