"""Stock universe and price data.

Prices are split- and dividend-adjusted daily closes from Yahoo Finance
(via the `yfinance` package), cached to data/prices.csv.

NOTE ON SURVIVORSHIP BIAS: the universe below is today's large, well-known
companies. Stocks that went bankrupt or were acquired are missing, which
flatters any backtest a little. This is discussed in RESEARCH.md.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# 8 sectors x 8 stocks. Pairs are only formed WITHIN a sector, because
# companies with the same economic drivers are the ones expected to co-move.
UNIVERSE: dict[str, list[str]] = {
    "consumer_staples": ["KO", "PEP", "PG", "CL", "KMB", "GIS", "CLX", "HSY"],
    "energy": ["XOM", "CVX", "COP", "OXY", "EOG", "SLB", "HAL", "VLO"],
    "banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC", "GS", "MS"],
    "technology": ["AAPL", "MSFT", "ORCL", "IBM", "INTC", "CSCO", "QCOM", "TXN"],
    "utilities": ["DUK", "SO", "AEP", "D", "EXC", "XEL", "ED", "PEG"],
    "retail": ["WMT", "TGT", "COST", "HD", "LOW", "TJX", "ROST", "DG"],
    "healthcare": ["JNJ", "PFE", "MRK", "ABT", "BMY", "LLY", "AMGN", "MDT"],
    "industrials": ["CAT", "DE", "HON", "MMM", "UNP", "CSX", "NSC", "EMR"],
}
BENCHMARK = "SPY"


def all_tickers() -> list[str]:
    return [t for tickers in UNIVERSE.values() for t in tickers]


def sector_of(ticker: str) -> str:
    for sector, tickers in UNIVERSE.items():
        if ticker in tickers:
            return sector
    raise KeyError(ticker)


def load_prices(start: str, end: str, cache_dir: str | Path = "data",
                refresh: bool = False) -> pd.DataFrame:
    """Return a DataFrame of adjusted closes (rows = dates, columns = tickers)."""
    path = Path(cache_dir) / "prices.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, index_col=0, parse_dates=True)

    import yfinance as yf  # imported lazily so tests never need the network

    tickers = all_tickers() + [BENCHMARK]
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    prices = raw["Close"][tickers].sort_index()
    prices = prices.dropna(how="all")
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path)
    return prices
