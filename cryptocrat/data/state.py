"""SQLite state — positions, trades, daily PnL, kill-switch events."""
from __future__ import annotations
import sqlite3
import json
import os
import threading
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta as _timedelta
from contextlib import contextmanager


# Seconds to wait on a locked database before raising. The trading loop and the
# cron jobs (digest/scanners) can all touch state.db at the same time; WAL allows
# many readers but only one writer, so a real cross-process collision should
# wait rather than fail.
DB_TIMEOUT = 30.0

# Path -> inode of the DB file for which this process has already created the
# schema. Avoids a write lock (executescript) on every single connection.
_SCHEMA_INODE: dict[str, int] = {}


def _retry_busy(fn, attempts: int = 5):
    """Run ``fn``, retrying while SQLite reports the database as locked."""
    for i in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                raise
            if i == attempts - 1:
                raise
            time.sleep(0.2 * (i + 1))


SCHEMA = """
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,                  -- 'long' | 'short'
    entry_price REAL NOT NULL,
    size_usd REAL NOT NULL,
    stop_loss REAL,
    entry_at TIMESTAMP NOT NULL,
    exit_price REAL,
    exit_at TIMESTAMP,
    pnl_usd REAL,
    status TEXT NOT NULL DEFAULT 'open', -- 'open' | 'closed' | 'stopped'
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS pos_status ON positions(status);
CREATE INDEX IF NOT EXISTS pos_strategy ON positions(strategy);

CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TIMESTAMP NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    action TEXT NOT NULL,                -- 'open' | 'close' | 'stop'
    price REAL NOT NULL,
    size_usd REAL NOT NULL,
    pnl_usd REAL DEFAULT 0,
    reason TEXT,
    metadata TEXT
);
CREATE INDEX IF NOT EXISTS trades_ts ON trades(ts);

CREATE TABLE IF NOT EXISTS daily_pnl (
    date TEXT PRIMARY KEY,               -- 'YYYY-MM-DD'
    starting_equity REAL NOT NULL,
    ending_equity REAL NOT NULL,
    pnl_usd REAL NOT NULL,
    pnl_pct REAL NOT NULL,
    n_trades INTEGER NOT NULL,
    n_wins INTEGER NOT NULL,
    digest_sent INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS kill_switch_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TIMESTAMP NOT NULL,
    reason TEXT NOT NULL,
    details TEXT
);

CREATE TABLE IF NOT EXISTS state_kv (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE TABLE IF NOT EXISTS reflections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TIMESTAMP NOT NULL,
    pos_id INTEGER NOT NULL,
    strategy TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    pnl_usd REAL NOT NULL,
    pnl_pct REAL NOT NULL,
    reason TEXT NOT NULL,
    lesson TEXT NOT NULL,
    streak_before INTEGER DEFAULT 0,
    FOREIGN KEY (pos_id) REFERENCES positions(id)
);
CREATE INDEX IF NOT EXISTS reflections_pos ON reflections(pos_id);
CREATE INDEX IF NOT EXISTS reflections_ts ON reflections(ts);
"""



class StateDB:
    def __init__(self, path: str = "state.db"):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Tracks the connection in use by THIS thread so nested ``with self._conn()``
        # blocks reuse it instead of opening a second writer (see _conn).
        self._local = threading.local()
        self._init_schema()

    def _init_schema(self):
        with self._conn() as c:
            c.executescript(SCHEMA)
            # Lock down permissions (Linux only)
            try:
                Path(self.path).chmod(0o600)
            except OSError:
                pass

    def _ensure_wal(self, c) -> None:
        """Switch the DB to WAL once; skip it when another process already did.

        ``PRAGMA journal_mode=WAL`` needs an exclusive lock and does **not**
        honour the busy timeout, so running it on every connect makes concurrent
        openers fail with 'database is locked'.
        """
        try:
            mode = c.execute("PRAGMA journal_mode").fetchone()[0]
        except sqlite3.OperationalError:
            mode = None
        if mode and str(mode).lower() == "wal":
            return
        _retry_busy(lambda: c.execute("PRAGMA journal_mode=WAL"))

    def _ensure_schema(self, c) -> None:
        """Create tables once per DB file per process (again if the file is replaced).

        ``executescript`` takes a write lock, so doing it on every connect turned
        every read into a potential lock collision between the trading loop and
        the cron jobs.
        """
        key = str(Path(self.path).resolve())
        try:
            inode = os.stat(self.path).st_ino
        except OSError:
            inode = 0
        if _SCHEMA_INODE.get(key) == inode:
            return
        _retry_busy(lambda: c.executescript(SCHEMA))
        try:
            _SCHEMA_INODE[key] = os.stat(self.path).st_ino
        except OSError:
            _SCHEMA_INODE.pop(key, None)

    @contextmanager
    def _conn(self):
        """Yield a connection; re-entrant per thread.

        SQLite allows exactly one writer at a time, so a method that opens a
        second connection while an outer one is mid-transaction deadlocks
        against itself (“database is locked”). Nested calls therefore reuse the
        outer connection, and only the outermost frame commits/closes it —
        which also makes the whole nested call atomic.
        """
        outer = getattr(self._local, "conn", None)
        if outer is not None:
            try:
                yield outer
            except BaseException:
                # Let the outermost frame decide rollback vs commit.
                raise
            return

        c = sqlite3.connect(self.path, timeout=DB_TIMEOUT)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA foreign_keys=ON")
        self._ensure_wal(c)
        # Ensure the schema exists — but only once per DB file per process, and
        # again if the file was replaced underneath us (e.g. git clean -fdx).
        # Doing executescript() on every connect took a write lock on every read,
        # which is what made concurrent processes collide.
        self._ensure_schema(c)
        self._local.conn = c
        try:
            yield c
            c.commit()
        except BaseException:
            c.rollback()
            raise
        finally:
            self._local.conn = None
            c.close()

    def open_position(self, strategy: str, symbol: str, side: str,
                      entry_price: float, size_usd: float, stop_loss: float | None,
                      metadata: dict | None = None) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO positions
                   (strategy, symbol, side, entry_price, size_usd, stop_loss, entry_at, status, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
                (strategy, symbol, side, entry_price, size_usd, stop_loss, ts,
                 json.dumps(metadata or {}))
            )
            pos_id = cur.lastrowid
            c.execute(
                """INSERT INTO trades
                   (ts, strategy, symbol, side, action, price, size_usd, reason, metadata)
                   VALUES (?, ?, ?, ?, 'open', ?, ?, ?, ?)""",
                (ts, strategy, symbol, side, entry_price, size_usd,
                 f"open_{side}", json.dumps({"pos_id": pos_id, "stop": stop_loss}))
            )
            return pos_id

    def close_position(self, pos_id: int, exit_price: float,
                       pnl_usd: float, reason: str = "close") -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as c:
            row = c.execute("SELECT * FROM positions WHERE id = ?", (pos_id,)).fetchone()
            if not row:
                return
            c.execute(
                """UPDATE positions SET exit_price=?, exit_at=?, pnl_usd=?, status=?
                   WHERE id = ?""",
                (exit_price, ts, pnl_usd, "closed", pos_id)
            )
            c.execute(
                """INSERT INTO trades
                   (ts, strategy, symbol, side, action, price, size_usd, pnl_usd, reason)
                   VALUES (?, ?, ?, ?, 'close', ?, ?, ?, ?)""",
                (ts, row["strategy"], row["symbol"], row["side"],
                 exit_price, row["size_usd"], pnl_usd, reason)
            )

    def get_open_positions(self) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM positions WHERE status = 'open'").fetchall()
            return [dict(r) for r in rows]

    def has_open_position(self, strategy: str, symbol: str) -> bool:
        with self._conn() as c:
            row = c.execute(
                """SELECT 1 FROM positions
                   WHERE status='open' AND strategy=? AND symbol=?""",
                (strategy, symbol)
            ).fetchone()
            return row is not None

    def get_open_position(self, strategy: str, symbol: str) -> dict | None:
        with self._conn() as c:
            row = c.execute(
                """SELECT * FROM positions
                   WHERE status='open' AND strategy=? AND symbol=?""",
                (strategy, symbol)
            ).fetchone()
            return dict(row) if row else None

    def get_today_pnl(self) -> float:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._conn() as c:
            row = c.execute(
                """SELECT COALESCE(SUM(pnl_usd), 0) AS pnl
                   FROM trades
                   WHERE action='close' AND date(ts) = ?""",
                (today,)
            ).fetchone()
            return float(row["pnl"]) if row else 0.0

    def get_today_trade_count(self) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._conn() as c:
            row = c.execute(
                """SELECT COUNT(*) AS n FROM trades WHERE date(ts) = ?""",
                (today,)
            ).fetchone()
            return int(row["n"]) if row else 0

    def get_equity(self, starting: float = 10.0) -> float:
        """Realized PnL from closed trades + unrealized (none, since we mark-to-market on close)."""
        with self._conn() as c:
            row = c.execute(
                "SELECT COALESCE(SUM(pnl_usd), 0) AS pnl FROM positions WHERE status='closed'"
            ).fetchone()
            realized = float(row["pnl"]) if row else 0.0
            return starting + realized

    def record_kill_switch(self, reason: str, details: str = "") -> None:
        with self._conn() as c:
            c.execute(
                """INSERT INTO kill_switch_events (ts, reason, details) VALUES (?, ?, ?)""",
                (datetime.now(timezone.utc).isoformat(), reason, details)
            )

    def is_kill_switched(self) -> bool:
        with self._conn() as c:
            row = c.execute("SELECT value FROM state_kv WHERE key='kill_switch'").fetchone()
            return bool(row and row["value"] == "1")

    def set_kill_switch(self, on: bool, reason: str = "") -> None:
        """Flip the kill switch; when turning on, log the event in the same transaction."""
        with self._conn() as c:
            c.execute(
                """INSERT INTO state_kv (key, value) VALUES ('kill_switch', ?)
                   ON CONFLICT(key) DO UPDATE SET value=excluded.value""",
                ("1" if on else "0",)
            )
            if on:
                c.execute(
                    """INSERT INTO kill_switch_events (ts, reason, details) VALUES (?, ?, ?)""",
                    (datetime.now(timezone.utc).isoformat(), "kill_switch_on", reason)
                )

    def get_recent_reflections(self, limit: int = 20) -> list[dict]:
        """Return recent reflection rows newest-first."""
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM reflections ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_losing_reflections(self, limit: int = 50, days: int | None = None) -> list[dict]:
        """Return recent *losing* reflection rows (pnl_usd < 0), newest-first.

        Used by the batch loss analyzer (``digest --analyze-losses``).  The
        optional ``days`` window restricts to trades closed within the last N
        days; without it the whole history is considered (capped by ``limit``).
        """
        if days is not None:
            cutoff = (datetime.now(timezone.utc) - _timedelta(days=days)).isoformat()
            with self._conn() as c:
                rows = c.execute(
                    """SELECT * FROM reflections
                       WHERE pnl_usd < 0 AND ts >= ?
                       ORDER BY ts DESC LIMIT ?""",
                    (cutoff, limit),
                ).fetchall()
        else:
            with self._conn() as c:
                rows = c.execute(
                    """SELECT * FROM reflections
                       WHERE pnl_usd < 0
                       ORDER BY ts DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def add_reflection(
        self,
        pos_id: int,
        strategy: str,
        symbol: str,
        side: str,
        entry_price: float,
        exit_price: float,
        pnl_usd: float,
        pnl_pct: float,
        reason: str,
        lesson: str,
        streak_before: int = 0,
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO reflections
                   (ts, pos_id, strategy, symbol, side, entry_price, exit_price,
                    pnl_usd, pnl_pct, reason, lesson, streak_before)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (ts, pos_id, strategy, symbol, side, entry_price, exit_price,
                 pnl_usd, pnl_pct, reason, lesson, streak_before),
            )
            return cur.lastrowid

    def get_recent_trades(self, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM trades ORDER BY ts DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]


if __name__ == "__main__":
    db = StateDB("state.db")
    pid = db.open_position("ema_cross", "BTC", "long", 64000.0, 2.0, 63500.0)
    print(f"opened pos #{pid}")
    db.close_position(pid, 64500.0, 0.0156, "ema_cross_down")
    print(f"equity: ${db.get_equity():.4f}")
    print(f"today pnl: ${db.get_today_pnl():.4f}")
    print(f"open positions: {db.get_open_positions()}")
    print(f"recent trades: {db.get_recent_trades(5)}")
    import os
    os.remove("state.db")
    os.remove("state.db-wal") if os.path.exists("state.db-wal") else None
    print("✓ state.db OK (cleaned up)")
