"""Twelve Data quotes and daily history for U.S. holdings."""

import json
import os
from datetime import date
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd


def _api_error(code) -> str:
    return {
        401: "Twelve Data rejected the API key. Check TWELVE_DATA_API_KEY.",
        403: "The Twelve Data key does not have access to this data.",
        429: "Twelve Data's request limit was reached. Wait a minute and retry.",
    }.get(code, "Twelve Data could not complete the market-data request.")


def _get(endpoint: str, **params) -> dict:
    key = os.environ.get("TWELVE_DATA_API_KEY", "").strip()
    if not key:
        raise ValueError("Set TWELVE_DATA_API_KEY to use Twelve Data.")
    query = urlencode(dict(params, apikey=key))
    try:
        with urlopen(f"https://api.twelvedata.com/{endpoint}?{query}", timeout=10) as response:
            payload = json.load(response)
    except HTTPError as exc:
        raise ValueError(_api_error(exc.code)) from None
    except (URLError, TimeoutError, ValueError):
        raise ValueError("Twelve Data is temporarily unavailable. Try again shortly.") from None

    if not isinstance(payload, dict):
        raise ValueError("Twelve Data returned an invalid response.")
    if payload.get("status") == "error":
        raise ValueError(_api_error(payload.get("code")))
    return payload


def search_tickers(query: str) -> dict[str, tuple[str, str]]:
    """Return a display label and exchange identifier for each supported symbol."""
    query = query.strip()
    if not 1 <= len(query) <= 80:
        raise ValueError("Enter a ticker or company name up to 80 characters.")
    listings = _get("symbol_search", symbol=query, outputsize=50).get("data")
    if not isinstance(listings, list):
        raise ValueError("Twelve Data did not return a list of matching instruments.")
    matches = {}
    for listing in listings:
        symbol = listing.get("symbol")
        mic = listing.get("mic_code")
        if (
            isinstance(symbol, str) and symbol and isinstance(mic, str) and mic
            and listing.get("country") == "United States"
            and listing.get("currency") == "USD"
            and listing.get("instrument_type") in {"Common Stock", "ETF"}
        ):
            name = listing.get("instrument_name") or symbol
            exchange = listing.get("exchange") or mic
            matches.setdefault(symbol, (f"{symbol} · {name} · {exchange}", mic))

    exact = query.upper()
    if exact in matches:
        return {exact: matches[exact], **matches}
    return matches


def _check_listing(metadata: dict, symbol: str, mic: str) -> None:
    if (metadata.get("symbol"), metadata.get("mic_code"), metadata.get("currency")) != (symbol, mic, "USD"):
        raise ValueError(f"Twelve Data returned a different listing for {symbol}. Search and add it again.")


def latest_quotes(listings: tuple[tuple[str, str], ...]) -> pd.DataFrame:
    records = []
    for symbol, mic in listings:
        quote = _get("quote", symbol=symbol, mic_code=mic)
        _check_listing(quote, symbol, mic)
        price = pd.to_numeric(quote.get("close"), errors="coerce")
        timestamp = pd.to_datetime(quote.get("last_quote_at"), unit="s", utc=True, errors="coerce")
        if not np.isfinite(price) or price <= 0 or pd.isna(timestamp):
            raise ValueError(f"No dated regular-session quote is available for {symbol}.")
        records.append((symbol, price, timestamp))
    return pd.DataFrame(records, columns=["Ticker", "Price", "Quote time"]).set_index("Ticker")


def daily_closes(
    listings: tuple[tuple[str, str], ...], start: date, end: date, adjustment: str,
) -> pd.DataFrame:
    """Load aligned daily closes on the selected share or total-return basis."""
    series = {}
    for symbol, mic in listings:
        payload = _get(
            "time_series", symbol=symbol, mic_code=mic, interval="1day",
            start_date=start.isoformat(), end_date=end.isoformat(), adjust=adjustment,
            outputsize=5000,
        )
        _check_listing(payload.get("meta") or {}, symbol, mic)
        bars = pd.DataFrame(payload.get("values"))
        if not {"datetime", "close"}.issubset(bars.columns):
            raise ValueError(f"Insufficient daily history for {symbol}.")
        dates = pd.to_datetime(bars["datetime"], format="%Y-%m-%d", errors="coerce")
        prices = pd.Series(pd.to_numeric(bars["close"], errors="coerce").to_numpy(), index=dates)
        prices = prices.loc[prices.index.notna() & ~prices.index.duplicated()].sort_index()
        prices = prices.loc[pd.Timestamp(start):pd.Timestamp(end)]
        prices = prices.where(np.isfinite(prices) & prices.gt(0))
        if prices.count() < 2:
            raise ValueError(f"Insufficient daily history for {symbol}.")
        series[symbol] = prices
    return pd.DataFrame(series).sort_index().rename_axis("Date")
