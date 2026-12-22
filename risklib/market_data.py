"""Daily price sources for the Streamlit market-risk workflow."""

from datetime import date

import numpy as np
import pandas as pd

from risklib.data import to_returns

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


# Search and Lookup can return different labels for the same U.S. exchange.
US_EXCHANGES = frozenset({
    "NYQ", "NMS", "NGM", "NCM", "ASE", "PCX", "BTS", "BATS", "NAS",
    "NYSE", "NYSEARCA", "NYSEAMERICAN", "NYSEMKT", "AMEX", "ARCA",
    "NASDAQ", "NASDAQGS", "NASDAQGM", "NASDAQCM", "NASDQ",
    "NASDAQGLOBALSELECT", "NASDAQGLOBALMARKET", "NASDAQCAPITALMARKET",
    "CBOEBZX", "CBOEBZXEXCHANGE",
})


def _us_exchange(*names: object) -> bool:
    return any(
        "".join(c for c in name.upper() if c.isalnum()) in US_EXCHANGES
        for name in names if isinstance(name, str)
    )


def _yahoo():
    try:
        import yfinance as yf
    except ModuleNotFoundError as exc:
        raise ValueError("Yahoo Finance requires yfinance. Install the app dependencies and restart.") from exc
    return yf


def _search_matches(quotes) -> dict[str, str]:
    matches = {}
    for quote in quotes:
        symbol = quote.get("symbol")
        exchange = quote.get("exchange")
        display_exchange = quote.get("exchDisp") or quote.get("exchangeName")
        kind = quote.get("quoteType") or quote.get("typeDisp")
        currency = quote.get("currency")
        if not isinstance(symbol, str) or not symbol:
            continue
        if not _us_exchange(exchange, display_exchange) or str(kind).upper() not in {"EQUITY", "ETF", "STOCK"}:
            continue
        if isinstance(currency, str) and currency and currency.upper() != "USD":
            continue
        name = quote.get("longname") or quote.get("longName") or quote.get("shortname") or quote.get("shortName")
        matches[symbol] = f"{symbol} · {name or symbol} · {display_exchange or exchange}"
    return matches


def search_yahoo_tickers(query: str) -> dict[str, str]:
    """Search Yahoo Finance for supported tickers or issuer names via yfinance."""
    query = query.strip()
    if not 1 <= len(query) <= 80:
        raise ValueError("Enter a ticker or company name up to 80 characters.")
    yf = _yahoo()
    try:
        results = _search_matches(yf.Search(
            query, max_results=20, news_count=0, lists_count=0,
            timeout=8, enable_fuzzy_query=True, raise_errors=True,
        ).quotes)
    except Exception:
        results = {}

    if not results:
        try:
            listings = yf.Lookup(query, timeout=8, raise_errors=True).get_all(count=20)
            results = _search_matches(listings.reset_index().fillna("").to_dict("records"))
        except Exception as exc:
            raise ValueError("Yahoo Finance search is temporarily unavailable. Try again shortly.") from exc

    exact_symbol = query.upper()
    if exact_symbol in results:
        return {exact_symbol: results[exact_symbol], **results}
    return results


def latest_yahoo_quotes(tickers: tuple[str, ...]) -> pd.DataFrame:
    """Get regular-session quotes with provider timestamps and verify USD listings."""
    yf = _yahoo()
    records = []
    for symbol in tickers:
        try:
            ticker = yf.Ticker(symbol)
            ticker.history(period="5d", auto_adjust=False, timeout=8)
            quote = ticker.get_history_metadata()
            price = float(quote["regularMarketPrice"])
            timestamp = pd.to_datetime(quote["regularMarketTime"], unit="s", utc=True)
        except Exception as exc:
            raise ValueError(f"Could not load the latest quote for {symbol}.") from exc
        if (quote.get("currency") != "USD" or not _us_exchange(quote.get("exchangeName"), quote.get("fullExchangeName"))
                or quote.get("instrumentType") not in {"EQUITY", "ETF"}):
            raise ValueError(f"{symbol} is outside the supported U.S. stock and ETF universe.")
        if not np.isfinite(price) or price <= 0 or pd.isna(timestamp):
            raise ValueError(f"No dated regular-session quote is available for {symbol}.")
        records.append((symbol, price, timestamp))
    frame = pd.DataFrame(records, columns=["Ticker", "Price", "Quote time"])
    return frame.set_index("Ticker")


def yahoo_portfolio_history(
    tickers: tuple[str, ...], start: date, end: date,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return split-adjusted closes and dividend-adjusted closes through end, inclusive."""
    yf = _yahoo()
    try:
        history = yf.download(
            list(tickers), start=start.isoformat(),
            end=(pd.Timestamp(end) + pd.Timedelta(days=1)).date().isoformat(),
            interval="1d", auto_adjust=False, group_by="column",
            multi_level_index=True, ignore_tz=True, progress=False, timeout=10,
        )
    except Exception as exc:
        raise ValueError("Daily prices are temporarily unavailable. Try again later.") from exc
    if history is None or history.empty or not isinstance(history.columns, pd.MultiIndex):
        raise ValueError("No daily prices were returned for the selected holdings.")
    if not {"Close", "Adj Close"}.issubset(history.columns.get_level_values(0)):
        raise ValueError("The feed did not return both close and adjusted close prices.")

    history = history.sort_index()
    history = history.loc[~history.index.duplicated()]
    history = history.loc[pd.Timestamp(start):pd.Timestamp(end)]

    frames = []
    for field in ("Close", "Adj Close"):
        prices = history[field].reindex(columns=list(tickers))
        prices = prices.where(np.isfinite(prices) & prices.gt(0))
        missing = prices.columns[prices.count() < 2]
        if len(missing):
            raise ValueError("Insufficient daily history for " + ", ".join(missing) + ".")
        frames.append(prices)
    return frames[0], frames[1]


def value_holdings(shares: dict[str, float], quotes: pd.DataFrame) -> pd.DataFrame:
    """Value long positions in insertion order and calculate their portfolio weights."""
    quantities = pd.Series(shares, dtype=float)
    if quantities.empty or not np.isfinite(quantities).all() or quantities.le(0).any():
        raise ValueError("Enter a positive share count for every holding.")
    positions = quotes.reindex(quantities.index).copy()
    positions.index.name = "Ticker"
    positions.insert(0, "Shares", quantities)
    if not np.isfinite(positions["Price"]).all() or positions["Price"].le(0).any():
        raise ValueError("A valid valuation price is required for every holding.")
    positions["Value"] = quantities * positions["Price"]
    total = positions["Value"].sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("The portfolio value must be positive and finite.")
    positions["Weight"] = positions["Value"] / total
    return positions


def historical_valuation(
    shares: dict[str, float], closes: pd.DataFrame, adjusted: pd.DataFrame,
    as_of: date, return_method: str,
) -> tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]:
    """Value on the last common close on or before as_of and align its return history."""
    common = closes.loc[:pd.Timestamp(as_of), list(shares)].dropna(how="any")
    if common.empty:
        raise ValueError("No common closing prices are available by the selected date.")
    valuation_date = common.index[-1]
    if (pd.Timestamp(as_of) - valuation_date).days > 7:
        raise ValueError("No recent common close was found by the selected date.")
    positions = value_holdings(shares, common.iloc[-1].rename("Price").to_frame())
    returns = yahoo_returns(adjusted.loc[:valuation_date, list(shares)], return_method)
    return valuation_date, positions, returns


def demo_credit_exposures() -> pd.DataFrame:
    """Return fictional credit exposures for the interactive demo."""
    return pd.DataFrame({
        "Segment": ["Retail", "Retail", "Corporate", "Corporate"],
        "PD": [0.015, 0.045, 0.008, 0.025],
        "LGD": [0.40, 0.50, 0.35, 0.45],
        "EAD": [100_000, 150_000, 200_000, 250_000],
    })
