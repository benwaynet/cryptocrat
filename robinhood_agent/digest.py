"""Weekly digest rendering for the Robinhood agentic track.

Rendering is pure: ``render`` returns a string and sends nothing. Delivery is a
separate, explicit step so a digest can be dry-run before anything is posted.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

from .journal import Journal
from .rails import Rails, assert_cash_only

__all__ = ["render", "render_preflight"]


def render(journal: Journal, *, now: datetime | None = None) -> str:
    """Weekly digest text built from the journal."""
    return journal.weekly_digest(now=now)


def render_preflight(
    journal: Journal,
    *,
    portfolio: dict[str, Any],
    rails: Rails,
    day_trades_5bd: int,
    price: float | None = None,
    symbol: str | None = None,
    now: datetime | None = None,
) -> str:
    """Pre-trade summary: rails state, cash invariant, and the entry decision.

    Returns text only — it never places or stages an order.
    """
    from .rails import check_entry

    now = now or datetime.now(timezone.utc)
    data = portfolio.get("data", portfolio)
    cash = float(data.get("cash", 0) or 0)
    bp_field = data.get("buying_power")
    bp = (
        float(bp_field.get("buying_power", 0) or 0)
        if isinstance(bp_field, dict)
        else float(bp_field or 0)
    )
    reserve = cash * rails.cash_reserve_pct / 100.0
    deployable = max(cash - reserve, 0.0)

    lines = [
        f"*Robinhood agent — preflight ({now.date()})*",
        "",
        f"Account cash: ${cash:.2f}  ·  buying power: ${bp:.2f}",
        f"Reserve ({rails.cash_reserve_pct:.0f}%): ${reserve:.2f}  ·  deployable: ${deployable:.2f}",
        f"Open positions: {len(journal.open_positions())}/{rails.max_open_positions}",
        f"Day trades (5bd): {day_trades_5bd} (soft cap {rails.pdt_soft_cap}, limit {rails.pdt_limit})",
        f"Consecutive losses: {journal.consecutive_losses()}",
    ]

    try:
        assert_cash_only(portfolio)
        lines.append("Cash-only invariant: PASS")
    except Exception as exc:  # noqa: BLE001 - surface the reason verbatim
        lines.append(f"Cash-only invariant: FAIL — {exc}")

    if symbol and price:
        decision = check_entry(
            equities=[symbol],
            rails=rails,
            open_positions=len(journal.open_positions()),
            deployable_cash=deployable,
            price=price,
            day_trades_5bd=day_trades_5bd,
            consecutive_losses=journal.consecutive_losses(),
        )
        verdict = "ALLOW" if decision.allowed else "BLOCK"
        lines += ["", f"{symbol} @ ${price:.2f}: {verdict} — {decision.reason}"]
        if decision.detail:
            lines.append(f"  {decision.detail}")

    return "\n".join(lines)
