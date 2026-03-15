import sqlite3

DB_PATH = "investing.db"


def get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_tickers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT UNIQUE NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS allocation_tickers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ticker TEXT UNIQUE NOT NULL,
                name TEXT DEFAULT '',
                entry_price REAL,
                target_pct REAL
            )
        """)
        # Migrate: add name column if missing (existing DBs)
        try:
            conn.execute("ALTER TABLE allocation_tickers ADD COLUMN name TEXT DEFAULT ''")
        except Exception:
            pass  # column already exists
        conn.execute("""
            CREATE TABLE IF NOT EXISTS price_cache (
                ticker TEXT NOT NULL,
                date TEXT NOT NULL,
                close REAL,
                PRIMARY KEY (ticker, date)
            )
        """)
        conn.commit()


# ── Portfolio tickers ──────────────────────────────────────────────────────────

def get_portfolio_tickers() -> list[str]:
    with get_conn() as conn:
        rows = conn.execute("SELECT ticker FROM portfolio_tickers").fetchall()
    return [r[0] for r in rows]


def add_portfolio_ticker(ticker: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO portfolio_tickers (ticker) VALUES (?)",
            (ticker.upper(),),
        )
        conn.commit()


def remove_portfolio_ticker(ticker: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM portfolio_tickers WHERE ticker=?", (ticker.upper(),))
        conn.commit()


# ── Allocation tickers ─────────────────────────────────────────────────────────

def get_allocation_tickers() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT ticker, name, entry_price, target_pct FROM allocation_tickers"
        ).fetchall()
    return [{"ticker": r[0], "name": r[1] or "", "entry_price": r[2], "target_pct": r[3]} for r in rows]


def add_allocation_ticker(ticker: str, entry_price: float, target_pct: float, name: str = ""):
    with get_conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO allocation_tickers (ticker, name, entry_price, target_pct) VALUES (?,?,?,?)",
            (ticker.upper(), name, entry_price, target_pct),
        )
        conn.commit()


def remove_allocation_ticker(ticker: str):
    with get_conn() as conn:
        conn.execute("DELETE FROM allocation_tickers WHERE ticker=?", (ticker.upper(),))
        conn.commit()


# ── Price cache ────────────────────────────────────────────────────────────────

def cache_prices(ticker: str, series):
    records = [(ticker, str(d.date()), float(p)) for d, p in series.items()]
    with get_conn() as conn:
        conn.executemany(
            "INSERT OR REPLACE INTO price_cache (ticker, date, close) VALUES (?,?,?)",
            records,
        )
