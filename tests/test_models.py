"""Tests for data.models — pure computation functions (no network calls)."""

import math
import numpy as np
import pandas as pd
import pytest

from data.models import historical_return


# ── historical_return ─────────────────────────────────────────────────────────

class TestHistoricalReturn:
    def _make_series(self, values, start="2020-01-01", freq="B"):
        idx = pd.bdate_range(start, periods=len(values), freq=freq)
        return pd.Series(values, index=idx)

    def test_flat_price_returns_zero(self):
        s = self._make_series([100.0] * 252)
        assert historical_return(s) == pytest.approx(0.0, abs=1e-6)

    def test_doubled_in_one_year(self):
        # Price goes from 100 to 200 over ~1 year (252 trading days)
        # 252 business days ≈ 348 calendar days, so annualised return is slightly > 100%
        prices = np.linspace(100, 200, 252)
        s = self._make_series(prices)
        ret = historical_return(s)
        assert ret == pytest.approx(100.0, rel=0.1)

    def test_halved_in_one_year(self):
        prices = np.linspace(100, 50, 252)
        s = self._make_series(prices)
        ret = historical_return(s)
        assert ret < 0
        assert ret == pytest.approx(-50.0, rel=0.05)

    def test_two_year_period(self):
        # 100 → 121 over 2 years = 10% annualised
        prices = np.linspace(100, 121, 504)
        s = self._make_series(prices)
        ret = historical_return(s)
        assert ret == pytest.approx(10.0, rel=0.1)

    def test_single_price_returns_nan(self):
        s = self._make_series([100.0])
        assert math.isnan(historical_return(s))

    def test_empty_series_returns_nan(self):
        s = pd.Series(dtype=float)
        assert math.isnan(historical_return(s))

    def test_same_date_returns_nan(self):
        idx = pd.DatetimeIndex(["2020-01-01", "2020-01-01"])
        s = pd.Series([100.0, 110.0], index=idx)
        assert math.isnan(historical_return(s))
