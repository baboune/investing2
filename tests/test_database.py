"""Tests for db.database — CRUD operations against a temporary SQLite DB."""

import pytest
import db.database as database


@pytest.fixture(autouse=True)
def use_temp_db(tmp_path, monkeypatch):
    """Redirect DB_PATH to a temporary file for every test."""
    db_path = str(tmp_path / "test.db")
    monkeypatch.setattr(database, "DB_PATH", db_path)
    database.init_db()


# ── Portfolio tickers ─────────────────────────────────────────────────────────

class TestPortfolioTickers:
    def test_add_and_list(self):
        database.add_portfolio_ticker("aapl")
        assert "AAPL" in database.get_portfolio_tickers()

    def test_add_duplicate_is_ignored(self):
        database.add_portfolio_ticker("MSFT")
        database.add_portfolio_ticker("msft")
        tickers = database.get_portfolio_tickers()
        assert tickers.count("MSFT") == 1

    def test_remove(self):
        database.add_portfolio_ticker("GOOG")
        database.remove_portfolio_ticker("GOOG")
        assert "GOOG" not in database.get_portfolio_tickers()

    def test_remove_nonexistent_is_noop(self):
        database.remove_portfolio_ticker("DOESNOTEXIST")  # should not raise

    def test_empty_on_init(self):
        assert database.get_portfolio_tickers() == []

    def test_uppercased(self):
        database.add_portfolio_ticker("spy")
        assert database.get_portfolio_tickers() == ["SPY"]


# ── Allocation tickers ────────────────────────────────────────────────────────

class TestAllocationTickers:
    def test_add_and_list(self):
        database.add_allocation_ticker("VTI", 200.0, 50.0)
        rows = database.get_allocation_tickers()
        assert len(rows) == 1
        assert rows[0]["ticker"] == "VTI"
        assert rows[0]["entry_price"] == 200.0
        assert rows[0]["target_pct"] == 50.0

    def test_update_existing(self):
        database.add_allocation_ticker("VTI", 200.0, 50.0)
        database.add_allocation_ticker("VTI", 210.0, 40.0)
        rows = database.get_allocation_tickers()
        assert len(rows) == 1
        assert rows[0]["entry_price"] == 210.0
        assert rows[0]["target_pct"] == 40.0

    def test_remove(self):
        database.add_allocation_ticker("BND", 80.0, 30.0)
        database.remove_allocation_ticker("BND")
        assert len(database.get_allocation_tickers()) == 0

    def test_multiple_tickers(self):
        database.add_allocation_ticker("VTI", 200.0, 60.0)
        database.add_allocation_ticker("BND", 80.0, 40.0)
        rows = database.get_allocation_tickers()
        assert len(rows) == 2
        tickers = {r["ticker"] for r in rows}
        assert tickers == {"VTI", "BND"}

    def test_uppercased(self):
        database.add_allocation_ticker("vti", 100.0, 50.0)
        assert database.get_allocation_tickers()[0]["ticker"] == "VTI"


# ── Price cache ───────────────────────────────────────────────────────────────

class TestPriceCache:
    def test_cache_prices(self):
        import pandas as pd
        series = pd.Series(
            [100.0, 101.0],
            index=pd.to_datetime(["2024-01-01", "2024-01-02"]),
        )
        database.cache_prices("AAPL", series)

        with database.get_conn() as conn:
            rows = conn.execute(
                "SELECT date, close FROM price_cache WHERE ticker='AAPL' ORDER BY date"
            ).fetchall()
        assert len(rows) == 2
        assert rows[0] == ("2024-01-01", 100.0)
        assert rows[1] == ("2024-01-02", 101.0)

    def test_cache_upsert(self):
        import pandas as pd
        s1 = pd.Series([100.0], index=pd.to_datetime(["2024-01-01"]))
        s2 = pd.Series([105.0], index=pd.to_datetime(["2024-01-01"]))
        database.cache_prices("AAPL", s1)
        database.cache_prices("AAPL", s2)

        with database.get_conn() as conn:
            rows = conn.execute(
                "SELECT close FROM price_cache WHERE ticker='AAPL'"
            ).fetchall()
        assert len(rows) == 1
        assert rows[0][0] == 105.0
