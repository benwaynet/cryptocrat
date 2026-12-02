"""Append-only trade journal for the Robinhood agentic track.

The broker is the source of truth; this journal is a local mirror used for
circuit breakers and the weekly digest. It stores no credentials, no tokens and
no account numbers — only order/proposal/P&L facts.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

__all__ = ["Journal", "Event"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,
    kind      TEXT NOT NULL,      -- proposal | order | fill | halt | snapshot | note
    symbol    TEXT,
    side      TEXT,
    qty       REAL,
    price     REAL,
    notional  REAL,
    pnl_usd   REAL,
    status    TEXT,               -- proposed | placed | filled | rejected | cancelled
    payload   TEXT                -- JSON blob, free-form
);
CREATE INDEX IF NOT EXISTS idx_events_kind_ts ON events(kind, ts);
CREATE INDEX IF NOT EXISTS idx_events_symbol ON events(symbol);
"""


@dataclass(frozen=True)
class Event:
    id: int
    ts: str
    kind: str
    symbol: str | None
    side: str | None
    qty: float | None
    price: float | None
    notional: float | None
    pnl_usd: float | None
    status: str | None
    payload: dict[str, Any]


class Journal:
    """SQLite-backed append-only journal. Safe to open alongside the paper loop."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._conn = sqlite3.connect(self.path, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ---------- writes ----------

    def record(
        self,
        kind: str,
        *,
        symbol: str | None = None,
        side: str | None = None,
        qty: float | None = None,
        price: float | None = None,
        notional: float | None = None,
        pnl_usd: float | None = None,
        status: str | None = None,
        ts: datetime | None = None,
        **payload: Any,
    ) -> int:
        ts = ts or datetime.now(timezone.utc)
        cur = self._conn.execute(
            "INSERT INTO events (ts, kind, symbol, side, qty, price, notional, pnl_usd,"
            " status, payload) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                ts.isoformat(), kind, symbol, side, qty, price, notional, pnl_usd,
                status, json.dumps(payload) if payload else None,
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid or 0)

    def record_proposal(self, symbol: str, side: str, **kw: Any) -> int:
        return self.record("proposal", symbol=symbol, side=side, status="proposed", **kw)

    def record_order(self, symbol: str, side: str, **kw: Any) -> int:
        return self.record("order", symbol=symbol, side=side, **kw)

    def record_fill(self, symbol: str, side: str, **kw: Any) -> int:
        return self.record("fill", symbol=symbol, side=side, status="filled", **kw)

    def record_halt(self, reason: str, **kw: Any) -> int:
        return self.record("halt", status=reason, **kw)

    # ---------- reads ----------

    def events(self, *, kind: str | None = None, limit: int = 500) -> list[Event]:
        sql = "SELECT * FROM events"
        args: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            args.append(kind)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return [self._row_to_event(r) for r in self._conn.execute(sql, args)]

    def open_positions(self) -> dict[str, float]:
        """Symbols with a filled buy that has no matching closed position."""
        opened: dict[str, float] = {}
        for ev in reversed(self.events(limit=10_000)):
            if ev.kind != "fill" or not ev.symbol:
                continue
            if ev.side == "buy":
                opened[ev.symbol] = opened.get(ev.symbol, 0.0) + (ev.qty or 0.0)
            elif ev.side == "sell":
                remaining = opened.get(ev.symbol, 0.0) - (ev.qty or 0.0)
                if remaining <= 0:
                    opened.pop(ev.symbol, None)
                else:
                    opened[ev.symbol] = remaining
        return opened

    def realized_pnl(self, *, since: datetime | None = None) -> float:
        sql = "SELECT COALESCE(SUM(pnl_usd), 0) AS pnl FROM events WHERE kind = 'fill'"
        args: list[Any] = []
        if since:
            sql += " AND ts >= ?"
            args.append(since.isoformat())
        return float(self._conn.execute(sql, args).fetchone()["pnl"])

    def day_trade_orders(self, *, since: datetime) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT symbol, side, ts FROM events WHERE kind = 'fill' AND ts >= ?"
            " ORDER BY ts ASC",
            (since.isoformat(),),
        )
        return [
            {"symbol": r["symbol"], "side": r["side"], "executed_at": r["ts"]}
            for r in rows
        ]

    def consecutive_losses(self) -> int:
        streak = 0
        for ev in self.events(kind="fill", limit=1000):
            if ev.pnl_usd is None:
                continue
            if ev.pnl_usd < 0:
                streak += 1
            else:
                break
        return streak

    def last_halt(self) -> Event | None:
        halts = self.events(kind="halt", limit=1)
        return halts[0] if halts else None

    def weekly_digest(self, *, now: datetime | None = None) -> str:
        now = now or datetime.now(timezone.utc)
        week_ago = now - timedelta(days=7)
        fills = [
            ev for ev in self.events(kind="fill", limit=1000)
            if ev.ts and datetime.fromisoformat(ev.ts) >= week_ago
        ]
        proposals = [
            ev for ev in self.events(kind="proposal", limit=1000)
            if ev.ts and datetime.fromisoformat(ev.ts) >= week_ago
        ]
        fills.sort(key=lambda e: e.ts)
        lines = [
            f"*Robinhood agent — weekly digest ({week_ago.date()} → {now.date()})*",
            "",
            f"Trades this week: {len(fills)}  ·  Proposals: {len(proposals)}",
            f"Realized P&L (all time): ${self.realized_pnl():+.2f}",
            f"Open positions: {self.open_positions() or 'none'}",
            f"Consecutive losses: {self.consecutive_losses()}",
        ]
        halt = self.last_halt()
        if halt:
            lines.append(f"Last halt: {halt.status} at {halt.ts}")
        if fills:
            lines += ["", "Fills:"]
            for ev in fills:
                side_label = (ev.side or "?").upper()
                lines.append(
                    f"  {ev.ts[:10]}  {side_label:4s} {ev.symbol}  "
                    f"{ev.qty or 0:g} @ ${ev.price or 0:.2f}  "
                    f"P&L ${ev.pnl_usd or 0:+.2f}"
                )
        else:
            lines += ["", "No fills this week."]
        return "\n".join(lines)

    def close(self) -> None:
        self._conn.close()

    # ---------- helpers ----------

    @staticmethod
    def _row_to_event(row: sqlite3.Row) -> Event:
        return Event(
            id=row["id"], ts=row["ts"], kind=row["kind"], symbol=row["symbol"],
            side=row["side"], qty=row["qty"], price=row["price"],
            notional=row["notional"], pnl_usd=row["pnl_usd"], status=row["status"],
            payload=json.loads(row["payload"]) if row["payload"] else {},
        )
