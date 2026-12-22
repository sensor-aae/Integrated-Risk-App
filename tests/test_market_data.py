"""Regression tests for the holdings workflow without using the network."""

from datetime import date
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from risklib.market_data import (
    historical_valuation,
    latest_yahoo_quotes,
    search_yahoo_tickers,
    value_holdings,
    yahoo_portfolio_history,
    yahoo_returns,
)


class MarketDataTests(TestCase):
    def test_search_filters_to_us_stocks_and_etfs(self):
        results = [
            {"symbol": "AAPL", "longname": "Apple", "exchange": "NMS", "quoteType": "EQUITY"},
            {"symbol": "TLT", "longname": "Treasury ETF", "exchange": "PCX", "quoteType": "ETF"},
            {"symbol": "AAPL.MX", "exchange": "MEX", "quoteType": "EQUITY"},
            {"symbol": "^GSPC", "exchange": "NYQ", "quoteType": "INDEX"},
        ]
        search = Mock(return_value=SimpleNamespace(quotes=results))
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(Search=search)}):
            matches = search_yahoo_tickers("Apple")
        self.assertEqual(list(matches), ["AAPL", "TLT"])
        self.assertIn("Apple", matches["AAPL"])
        self.assertEqual(search.call_args.args, ("Apple",))

    def test_search_uses_display_exchange_and_puts_exact_symbol_first(self):
        results = [
            {"symbol": "APLE", "longname": "Apple Hospitality", "exchDisp": "NYSE", "quoteType": "EQUITY"},
            {"symbol": "AAPL", "longname": "Apple", "exchDisp": "NasdaqGS", "quoteType": "EQUITY", "currency": None},
            {"symbol": "AAPL.NE", "exchange": "NEO", "quoteType": "EQUITY", "currency": "CAD"},
        ]
        search = Mock(return_value=SimpleNamespace(quotes=results))
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(Search=search)}):
            matches = search_yahoo_tickers("aapl")
        self.assertEqual(list(matches), ["AAPL", "APLE"])

    def test_search_uses_yahoo_lookup_when_search_endpoint_errors(self):
        listings = pd.DataFrame(
            {"shortName": ["Apple Inc.", "Apple CDR"], "exchange": ["NMS", "NEO"],
             "quoteType": ["EQUITY", "EQUITY"], "currency": ["USD", "CAD"]},
            index=pd.Index(["AAPL", "AAPL.NE"], name="symbol"),
        )
        lookup = Mock(return_value=SimpleNamespace(get_all=Mock(return_value=listings)))
        yahoo = SimpleNamespace(Search=Mock(side_effect=RuntimeError("temporary error")), Lookup=lookup)
        with patch.dict(sys.modules, {"yfinance": yahoo}):
            self.assertEqual(search_yahoo_tickers("Apple"), {"AAPL": "AAPL · Apple Inc. · NMS"})
        lookup.assert_called_once_with("Apple", timeout=8, raise_errors=True)

    def test_search_reports_provider_failure_separately_from_no_matches(self):
        lookup = Mock(return_value=SimpleNamespace(get_all=Mock(return_value=pd.DataFrame())))
        yahoo = SimpleNamespace(Search=Mock(return_value=SimpleNamespace(quotes=[])), Lookup=lookup)
        with patch.dict(sys.modules, {"yfinance": yahoo}):
            self.assertEqual(search_yahoo_tickers("No such ticker"), {})
            lookup.side_effect = RuntimeError("temporary error")
            with self.assertRaisesRegex(ValueError, "temporarily unavailable"):
                search_yahoo_tickers("No such ticker")

    def test_quote_uses_provider_price_and_timestamp(self):
        quote = {"regularMarketPrice": 200, "regularMarketTime": 1_800_000_000,
                 "currency": "USD", "exchangeName": "NMS", "instrumentType": "EQUITY"}
        ticker = Mock()
        ticker.get_history_metadata.return_value = quote
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(Ticker=Mock(return_value=ticker))}):
            prices = latest_yahoo_quotes(("AAPL",))
            self.assertEqual(prices.at["AAPL", "Price"], 200)
            self.assertEqual(prices.at["AAPL", "Quote time"], pd.to_datetime(1_800_000_000, unit="s", utc=True))
            quote["currency"] = "CAD"
            with self.assertRaisesRegex(ValueError, "outside"):
                latest_yahoo_quotes(("AAPL",))

    def test_history_preserves_selection_order_and_excludes_later_prices(self):
        dates = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-21"])
        columns = pd.MultiIndex.from_product([["Close", "Adj Close"], ["AAPL", "TLT"]])
        history = pd.DataFrame(
            [[100, 50, 99, 49], [102, 48, 101, 47], [105, 49, 104, 48]], index=dates, columns=columns,
        )
        download = Mock(return_value=history)
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(download=download)}):
            closes, adjusted = yahoo_portfolio_history(("TLT", "AAPL"), date(2026, 12, 17), date(2026, 12, 20))
            with self.assertRaisesRegex(ValueError, "MSFT"):
                yahoo_portfolio_history(("MSFT", "AAPL"), date(2026, 12, 17), date(2026, 12, 20))
        self.assertEqual(list(closes.columns), ["TLT", "AAPL"])
        pd.testing.assert_index_equal(closes.index, dates[:2])
        self.assertEqual(closes.iloc[0].tolist(), [50, 100])
        self.assertEqual(adjusted.iloc[0].tolist(), [49, 99])
        self.assertEqual(download.call_args.kwargs["end"], "2026-12-21")

    def test_missing_close_does_not_create_zero_or_multiday_returns(self):
        dates = pd.bdate_range("2026-12-07", periods=5)
        prices = pd.DataFrame(
            {"AAPL": [100, 102, np.nan, 110, 115], "TLT": [98, 99, 100, 101, 102]},
            index=dates,
        )
        for method, expected in [("simple", 0.02), ("log", np.log(1.02))]:
            with self.subTest(method=method):
                daily = yahoo_returns(prices, method)
                pd.testing.assert_index_equal(daily.index, dates[[1, 4]])
                self.assertAlmostEqual(daily.iloc[0]["AAPL"], expected)

    def test_value_uses_share_counts_in_holdings_order(self):
        prices = pd.DataFrame({"Price": [80, 200]}, index=["TLT", "AAPL"])
        positions = value_holdings({"AAPL": 10.5, "TLT": 25}, prices)
        self.assertEqual(positions.index.tolist(), ["AAPL", "TLT"])
        self.assertEqual(positions["Value"].tolist(), [2100, 2000])
        self.assertAlmostEqual(positions.at["AAPL", "Weight"], 2100 / 4100)
        with self.assertRaisesRegex(ValueError, "every holding"):
            value_holdings({"AAPL": 10, "MSFT": 2}, prices)

    def test_historical_valuation_uses_last_common_close_and_no_future_data(self):
        dates = pd.bdate_range("2026-12-16", periods=4)
        closes = pd.DataFrame({"AAPL": [150, 155, 160, 200], "TLT": [78, 79, 80, 90]}, index=dates)
        adjusted = closes * 0.95
        as_of = date(2026, 12, 20)
        valuation_date, positions, returns = historical_valuation(
            {"AAPL": 10, "TLT": 25}, closes, adjusted, as_of, "simple",
        )
        self.assertEqual(valuation_date, dates[2])
        self.assertEqual(returns.index.max(), dates[2])
        self.assertEqual(positions["Value"].tolist(), [1600, 2000])
        self.assertAlmostEqual(positions.at["AAPL", "Weight"], 1600 / 3600)
