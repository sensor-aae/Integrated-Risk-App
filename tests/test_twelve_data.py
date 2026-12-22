"""Twelve Data response parsing and holdings integration without an API key."""

from datetime import date
from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

from risklib import twelve_data
from risklib.market_data import historical_valuation, value_holdings

APPLE = {"symbol": "AAPL", "mic_code": "XNGS", "currency": "USD"}


class TwelveDataTests(TestCase):
    def test_search_preserves_us_listing_for_duplicate_symbol(self):
        foreign = dict(APPLE, country="Colombia", mic_code="XBOG", currency="COP")
        domestic = dict(
            APPLE, country="United States", instrument_type="Common Stock",
            instrument_name="Apple Inc.", exchange="NASDAQ",
        )
        with patch.object(twelve_data, "_get", return_value={"data": [foreign, domestic]}):
            self.assertEqual(
                twelve_data.search_tickers("Apple"),
                {"AAPL": ("AAPL · Apple Inc. · NASDAQ", "XNGS")},
            )

    def test_quotes_value_fractional_shares_and_reject_wrong_exchange(self):
        quote = dict(APPLE, close="342.010010", last_quote_at=1797886740)
        with patch.object(twelve_data, "_get", return_value=quote) as get:
            quotes = twelve_data.latest_quotes((("AAPL", "XNGS"),))
            self.assertAlmostEqual(value_holdings({"AAPL": 1.05}, quotes).loc["AAPL", "Value"], 359.1105105)
            get.assert_called_once_with("quote", symbol="AAPL", mic_code="XNGS")
        with patch.object(twelve_data, "_get", return_value=dict(quote, mic_code="XBOG")):
            with self.assertRaisesRegex(ValueError, "different listing"):
                twelve_data.latest_quotes((("AAPL", "XNGS"),))

    def test_historical_valuation_has_separate_price_basis_and_cutoff(self):
        bars = [
            {"datetime": f"2026-12-{day}", "close": str(price)}
            for day, price in [(21, 200), (18, 110), (17, 105), (16, 100)]
        ]
        adjusted_bars = [dict(bar, close=str(float(bar["close"]) - 10)) for bar in bars]
        responses = [{"meta": APPLE, "values": bars}, {"meta": APPLE, "values": adjusted_bars}]
        with patch.object(twelve_data, "_get", side_effect=responses) as get:
            args = ((("AAPL", "XNGS"),), date(2026, 12, 16), date(2026, 12, 19))
            closes = twelve_data.daily_closes(*args, "splits")
            adjusted = twelve_data.daily_closes(*args, "all")
            self.assertEqual([call.kwargs["adjust"] for call in get.call_args_list], ["splits", "all"])

        day, positions, returns = historical_valuation(
            {"AAPL": 1.05}, closes, adjusted, date(2026, 12, 19), "simple",
        )
        self.assertEqual(day.date(), date(2026, 12, 18))
        self.assertAlmostEqual(positions.loc["AAPL", "Value"], 115.5)
        self.assertAlmostEqual(returns.iloc[-1, 0], 100 / 95 - 1)

    def test_api_auth_uses_query_parameter_and_safe_error(self):
        response = BytesIO(b'{"code":401,"status":"error","message":"private-test-key"}')
        with patch.dict("os.environ", {"TWELVE_DATA_API_KEY": "private-test-key"}):
            with patch.object(twelve_data, "urlopen", return_value=response) as request:
                with self.assertRaisesRegex(ValueError, "^Twelve Data rejected the API key"):
                    twelve_data.search_tickers("Apple")
        self.assertIn("apikey=private-test-key", request.call_args.args[0])
