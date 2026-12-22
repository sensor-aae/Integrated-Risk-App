"""Daily price sources for the Streamlit market-risk workflow."""

from datetime import date

import numpy as np
import pandas as pd

from risklib.data import to_returns

YAHOO_TICKERS = ("AAPL", "MSFT", "SPY", "QQQ", "TLT", "IEF", "AGG")
DEMO_BOND = "Demo Treasury ETF"


def demo_prices() -> pd.DataFrame:
    """Generate a reproducible, fictional portfolio with equity and rate exposure."""
    dates = pd.bdate_range(end="2024-12-31", periods=1258, name="Date")
    rng = np.random.default_rng(42)
    equity, rates, company_a, company_b = rng.standard_normal((4, len(dates)))
    daily_log_returns = {
        "Demo Equity A": 0.0003 + 0.013 * equity + 0.008 * company_a,
        "Demo Equity B": 0.0002 + 0.011 * equity + 0.007 * company_b,
        DEMO_BOND: 0.0001 - 0.002 * equity + 0.008 * rates,
    }
    return 100 * np.exp(pd.DataFrame(daily_log_returns, index=dates).cumsum())


def download_yahoo_prices(tickers: tuple[str, ...], years: int, end: date) -> pd.DataFrame:
    """Fetch daily adjusted closes for US-listed instruments before the end date."""
    if not tickers or len(set(tickers)) != len(tickers) or set(tickers).difference(YAHOO_TICKERS):
        raise ValueError("Choose one or more distinct tickers from the list.")
    if years not in (2, 5):
        raise ValueError("Choose 2 or 5 years of history.")

    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise ValueError("Install the optional Yahoo Finance dependency first.") from exc

    start = pd.Timestamp(end) - pd.DateOffset(years=years)
    try:
        history = yf.download(
            list(tickers),
            start=start.date().isoformat(),
            end=end.isoformat(),
            interval="1d",
            auto_adjust=True,
            group_by="column",
            multi_level_index=True,
            ignore_tz=True,
            progress=False,
            timeout=10,
        )
    except Exception as exc:
        raise ValueError("Yahoo Finance is temporarily unavailable. Try again later.") from exc

    if history is None or history.empty or "Close" not in history.columns.get_level_values(0):
        raise ValueError("Yahoo Finance returned no adjusted daily prices. Try again later.")

    prices = history["Close"].reindex(columns=list(tickers)).sort_index()
    prices = prices.loc[(prices.index >= start) & (prices.index < pd.Timestamp(end))]
    prices = prices.loc[~prices.index.duplicated()]
    prices = prices.where(np.isfinite(prices) & prices.gt(0))
    missing = prices.columns[prices.count() < 2]
    if len(missing):
        raise ValueError("Insufficient adjusted close history for " + ", ".join(missing) + ".")
    return prices


def yahoo_returns(prices: pd.DataFrame, method: str) -> pd.DataFrame:
    """Keep only returns supported by consecutive bars for every selected ticker."""
    consecutive = prices.notna() & prices.shift(1).notna()
    # Compute simple returns directly to avoid pandas forward-filling missing closes.
    if method == "simple":
        returns = prices.div(prices.shift(1)).sub(1)
    else:
        returns = to_returns(prices, method=method)
    returns = returns.reindex(columns=prices.columns).where(consecutive).dropna(how="any")
    if len(returns) < 2:
        raise ValueError("The selected tickers have fewer than two complete daily returns.")
    return returns
