"""Regression coverage for ingesting daily closes without a network call."""

from datetime import date
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from risklib.market_data import download_yahoo_prices, yahoo_returns


class YahooPricesTests(TestCase):
    def test_download_preserves_selection_order_and_excludes_current_bar(self):
        dates = pd.DatetimeIndex(["2026-12-17", "2026-12-18", "2026-12-21"])
        columns = pd.MultiIndex.from_tuples([("Open", "AAPL"), ("Close", "AAPL"), ("Close", "TLT")])
        history = pd.DataFrame([[98, 100, 50], [99, 101, 49], [97, 98, 54]], index=dates, columns=columns)
        download = Mock(return_value=history)
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(download=download)}):
            prices = download_yahoo_prices(("TLT", "AAPL"), 2, date(2026, 12, 21))

        self.assertEqual(list(prices.columns), ["TLT", "AAPL"])
        pd.testing.assert_index_equal(prices.index, dates[:2])
        self.assertEqual(prices.iloc[0].tolist(), [50, 100])
        self.assertTrue(download.call_args.kwargs["auto_adjust"])
        self.assertEqual(download.call_args.kwargs["end"], "2026-12-21")

    def test_download_rejects_partial_provider_response(self):
        columns = pd.MultiIndex.from_tuples([("Close", "AAPL")])
        history = pd.DataFrame([100, 102], index=pd.date_range("2026-12-17", periods=2), columns=columns)
        with patch.dict(sys.modules, {"yfinance": SimpleNamespace(download=Mock(return_value=history))}):
            with self.assertRaisesRegex(ValueError, "TLT"):
                download_yahoo_prices(("AAPL", "TLT"), 2, date(2026, 12, 21))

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
