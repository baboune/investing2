"""Tests for technical indicator computations in the analysis tab."""

import numpy as np
import pandas as pd
import pytest

# Import the private functions directly from the module
from views.analysis_tab import _compute_rsi, _compute_macd, _rsi_analysis, _macd_analysis


def _make_close(values, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


# ── RSI computation ───────────────────────────────────────────────────────────

class TestComputeRSI:
    def test_all_gains_gives_100(self):
        # Monotonically increasing prices → RSI should approach 100
        prices = list(range(100, 200))
        rsi = _compute_rsi(_make_close(prices), window=14)
        last = rsi.dropna().iloc[-1]
        assert last > 95

    def test_all_losses_gives_near_zero(self):
        # Monotonically decreasing prices → RSI should approach 0
        prices = list(range(200, 100, -1))
        rsi = _compute_rsi(_make_close(prices), window=14)
        last = rsi.dropna().iloc[-1]
        assert last < 5

    def test_flat_price_gives_nan(self):
        # No price change → gain and loss are both 0 → 0/0 → NaN
        prices = [100.0] * 50
        rsi = _compute_rsi(_make_close(prices), window=14)
        # All values after warmup should be NaN (0/0)
        assert rsi.dropna().empty or all(np.isnan(rsi.dropna()))

    def test_rsi_bounds(self):
        # Random walk — RSI should stay between 0 and 100
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(200))
        prices = np.maximum(prices, 1)  # keep positive
        rsi = _compute_rsi(_make_close(prices), window=14).dropna()
        assert (rsi >= 0).all()
        assert (rsi <= 100).all()

    def test_window_parameter(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100))
        prices = np.maximum(prices, 1)
        rsi_7 = _compute_rsi(_make_close(prices), window=7)
        rsi_21 = _compute_rsi(_make_close(prices), window=21)
        # Shorter window should have fewer NaN values at the start
        assert rsi_7.first_valid_index() < rsi_21.first_valid_index()


# ── MACD computation ──────────────────────────────────────────────────────────

class TestComputeMACD:
    def test_output_lengths_match(self):
        prices = list(range(100, 200))
        close = _make_close(prices)
        macd, signal, hist = _compute_macd(close)
        assert len(macd) == len(close)
        assert len(signal) == len(close)
        assert len(hist) == len(close)

    def test_histogram_is_macd_minus_signal(self):
        np.random.seed(42)
        prices = 100 + np.cumsum(np.random.randn(100))
        close = _make_close(prices)
        macd, signal, hist = _compute_macd(close)
        diff = (macd - signal).round(10)
        assert (diff == hist.round(10)).all()

    def test_uptrend_gives_positive_macd(self):
        # Strong uptrend → short EMA > long EMA → MACD > 0
        prices = np.linspace(100, 300, 100)
        close = _make_close(prices)
        macd, signal, hist = _compute_macd(close)
        # After warmup, MACD should be positive
        assert macd.iloc[-1] > 0

    def test_downtrend_gives_negative_macd(self):
        prices = np.linspace(300, 100, 100)
        close = _make_close(prices)
        macd, signal, hist = _compute_macd(close)
        assert macd.iloc[-1] < 0

    def test_flat_price_gives_zero_macd(self):
        prices = [100.0] * 100
        close = _make_close(prices)
        macd, signal, hist = _compute_macd(close)
        assert abs(macd.iloc[-1]) < 1e-10
        assert abs(hist.iloc[-1]) < 1e-10


# ── RSI analysis interpretation ───────────────────────────────────────────────

class TestRSIAnalysis:
    def _rsi_at(self, value):
        """Create a minimal RSI series ending at the given value."""
        return pd.Series([50.0, value])

    def test_overbought(self):
        label, method, _ = _rsi_analysis(self._rsi_at(75))
        assert "Overbought" in label
        assert method == "error"

    def test_approaching_overbought(self):
        label, method, _ = _rsi_analysis(self._rsi_at(65))
        assert "Approaching overbought" in label
        assert method == "warning"

    def test_oversold(self):
        label, method, _ = _rsi_analysis(self._rsi_at(25))
        assert "Oversold" in label
        assert method == "success"

    def test_approaching_oversold(self):
        label, method, _ = _rsi_analysis(self._rsi_at(35))
        assert "Approaching oversold" in label
        assert method == "warning"

    def test_neutral(self):
        label, method, _ = _rsi_analysis(self._rsi_at(50))
        assert "Neutral" in label
        assert method == "info"

    def test_boundary_70_is_overbought(self):
        label, _, _ = _rsi_analysis(self._rsi_at(70))
        assert "Overbought" in label

    def test_boundary_30_is_oversold(self):
        label, _, _ = _rsi_analysis(self._rsi_at(30))
        assert "Oversold" in label


# ── MACD analysis interpretation ──────────────────────────────────────────────

class TestMACDAnalysis:
    def _series(self, values):
        return pd.Series(values, dtype=float)

    def test_bullish_expanding(self):
        macd = self._series([1.0, 2.0, 3.0])
        signal = self._series([0.5, 1.0, 1.5])
        hist = macd - signal
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bullish"
        assert method == "success"
        assert "expanding" in rec.lower()

    def test_bullish_contracting(self):
        macd = self._series([3.0, 2.5, 2.0])
        signal = self._series([1.0, 1.5, 1.8])
        hist = macd - signal
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bullish"
        assert "contracting" in rec.lower()

    def test_bearish_expanding(self):
        macd = self._series([-1.0, -2.0, -3.0])
        signal = self._series([-0.5, -1.0, -1.5])
        hist = macd - signal
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bearish"
        assert method == "error"
        assert "expanding" in rec.lower()

    def test_bearish_contracting(self):
        macd = self._series([-3.0, -2.5, -2.0])
        signal = self._series([-1.0, -1.5, -1.8])
        hist = macd - signal
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bearish"
        assert "contracting" in rec.lower()

    def test_bullish_crossover(self):
        # Histogram goes from negative to positive = bullish crossover
        macd = self._series([0.8, 1.0, 1.5])
        signal = self._series([1.0, 1.1, 1.0])
        hist = macd - signal  # [-0.2, -0.1, 0.5]
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bullish"
        assert "crossover" in rec.lower()

    def test_bearish_crossover(self):
        # Histogram goes from positive to negative = bearish crossover
        macd = self._series([1.5, 1.0, 0.8])
        signal = self._series([1.0, 1.1, 1.0])
        hist = macd - signal  # [0.5, -0.1, -0.2]
        trend, method, rec = _macd_analysis(macd, signal, hist)
        assert trend == "Bearish"
        assert "crossover" in rec.lower()
