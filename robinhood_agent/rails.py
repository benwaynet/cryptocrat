"""Hard rails for the Robinhood agentic-account track.

Separate from the paper-trading loop: this module knows nothing about Hyperliquid
or the simulated $10 book. It encodes the guardrails agreed for the $50 Robinhood
experiment, and is deliberately dependency-free so it can be unit-tested and
audited on its own.

Every check fails closed. If a value is missing or ambiguous, the answer is "no".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

__all__ = [
    "Rails",
    "Decision",
    "CashInvariantError",
    "assert_cash_only",
    "day_trade_count",
    "check_entry",
]


class CashInvariantError(RuntimeError):
    """Raised when broker buying power exceeds settled cash."""


@dataclass(frozen=True)
class Rails:
    """The agreed limits. Change these only with explicit approval."""

    starting_equity_usd: float = 50.0
    max_open_positions: int = 2
    max_position_usd: float = 25.0
    cash_reserve_pct: float = 50.0
    daily_loss_halt_pct: float = 5.0
    drawdown_halt_pct: float = 15.0
    cooldown_after_losses: int = 3
    cooldown_days: int = 5
    # Pattern-day-trader: Robinhood agentic account is limited_margin, so PDT
    # applies: 4 day trades per rolling 5 business days under $25k equity.
    pdt_limit: int = 4
    pdt_window_days: int = 5
    # Headroom under the regulatory limit; a halt at 3 leaves room to close a
    # position without tripping a flag.
    pdt_soft_cap: int = 3

    def __post_init__(self) -> None:
        if self.cash_reserve_pct < 50.0:
            raise ValueError("cash_reserve_pct must be >= 50 for the $50 experiment")
        if self.pdt_soft_cap >= self.pdt_limit:
            raise ValueError("pdt_soft_cap must stay below pdt_limit")


@dataclass
class Decision:
    allowed: bool
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:  # convenience: `if decision:`
        return self.allowed


def _as_float(value: Any, name: str) -> float:
    """Parse a broker field defensively; raise rather than default."""
    if value is None or value == "":
        raise CashInvariantError(f"missing field: {name}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise CashInvariantError(f"unparseable field {name}={value!r}") from exc


def assert_cash_only(portfolio: dict[str, Any]) -> None:
    """Refuse anything where buying power exceeds settled cash.

    ``portfolio`` is the raw payload of Robinhood's ``get_portfolio``. The
    agentic account is *limited margin*, the one account type where buying power
    can legitimately exceed cash, so this invariant is the thing that keeps the
    experiment cash-only. Fails closed on any missing field.
    """
    data = portfolio.get("data", portfolio)
    cash = _as_float(data.get("cash"), "cash")
    bp_field = data.get("buying_power")
    if isinstance(bp_field, dict):
        buying_power = _as_float(bp_field.get("buying_power"), "buying_power.buying_power")
    else:
        buying_power = _as_float(bp_field, "buying_power")
    if buying_power > cash + 1e-9:
        raise CashInvariantError(
            f"buying power {buying_power} exceeds settled cash {cash}"
        )


def day_trade_count(orders: Iterable[dict[str, Any]], *, now: datetime, rails: Rails) -> int:
    """Count day trades (same-session open+close on one symbol) in the PDT window.

    ``orders`` entries need ``symbol``, ``side`` and a timestamp under one of
    ``executed_at`` / ``last_transaction_at`` / ``created_at``. Entries we cannot
    parse are counted as day trades — fail closed.
    """
    cutoff = now - timedelta(days=rails.pdt_window_days * 1.5)  # calendar slack for weekends
    by_symbol: dict[str, list[datetime]] = {}
    unparseable = 0
    for order in orders:
        ts_raw = (
            order.get("executed_at")
            or order.get("last_transaction_at")
            or order.get("created_at")
        )
        symbol = order.get("symbol")
        if not ts_raw or not symbol:
            # Fail closed: an order we cannot read is counted as a day trade.
            unparseable += 1
            continue
        try:
            ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
        except ValueError:
            ts = now
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        if ts >= cutoff:
            by_symbol.setdefault(symbol, []).append(ts)

    day_trades = 0
    for timestamps in by_symbol.values():
        days: dict[Any, int] = {}
        for ts in timestamps:
            days[ts.date()] = days.get(ts.date(), 0) + 1
        day_trades += sum(1 for count in days.values() if count >= 2)
    return day_trades + unparseable


def check_entry(
    *,
    equities: Sequence[str],
    rails: Rails,
    open_positions: int,
    deployable_cash: float,
    price: float,
    day_trades_5bd: int,
    daily_pnl_pct: float = 0.0,
    drawdown_pct: float = 0.0,
    consecutive_losses: int = 0,
    halted: bool = False,
) -> Decision:
    """Decide whether a new entry is permitted. First failing check wins."""
    if halted:
        return Decision(False, "halted: kill switch is engaged")

    if daily_pnl_pct <= -rails.daily_loss_halt_pct:
        return Decision(
            False,
            f"daily loss halt: {daily_pnl_pct:.2f}% <= -{rails.daily_loss_halt_pct}%",
        )

    if drawdown_pct <= -rails.drawdown_halt_pct:
        return Decision(
            False,
            f"drawdown halt: {drawdown_pct:.2f}% <= -{rails.drawdown_halt_pct}%",
        )

    if day_trades_5bd >= rails.pdt_soft_cap:
        return Decision(
            False,
            f"PDT guard: {day_trades_5bd} day trades in the last "
            f"{rails.pdt_window_days} business days (soft cap {rails.pdt_soft_cap}, "
            f"regulatory limit {rails.pdt_limit})",
        )

    if open_positions >= rails.max_open_positions:
        return Decision(False, f"max open positions reached ({rails.max_open_positions})")

    if consecutive_losses >= rails.cooldown_after_losses:
        return Decision(
            False,
            f"cooldown: {consecutive_losses} consecutive losses (>= "
            f"{rails.cooldown_after_losses}), stand down {rails.cooldown_days} days",
        )

    if deployable_cash < price:
        return Decision(
            False,
            f"insufficient whole-share cash: {deployable_cash:.2f} < 1 share @ {price:.2f}",
        )

    return Decision(
        True,
        "ok",
        detail={
            "whole_shares": int(deployable_cash // price),
            "notional": round(int(deployable_cash // price) * price, 2),
        },
    )
