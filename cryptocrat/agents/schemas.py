"""Structured schemas for cryptocrat — inspired by TradingAgents.

Pydantic models force consistent outputs from strategies and give field-level
instructions to any future LLM layer.  They also make the SQLite layer type-safe.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Rating types
# ---------------------------------------------------------------------------

class PortfolioRating(str, Enum):
    """3-tier rating for crypto perps.  Research tools / digests use this."""

    LONG = "Long"
    NEUTRAL = "Neutral"
    SHORT = "Short"


class TraderAction(str, Enum):
    """3-tier action used by strategies when emitting signals."""

    OPEN_LONG = "Open Long"
    CLOSE = "Close"
    HOLD = "Hold"


# ---------------------------------------------------------------------------
# Strategy Signal
# ---------------------------------------------------------------------------

class Signal(BaseModel):
    """A trading signal emitted by a strategy.

    None / empty values mean "no action this tick".
    The `reason` field is always present for diagnostics.
    """

    action: Optional[TraderAction] = Field(
        default=None,
        description="Exactly one of Open Long / Close / Hold, or None if no signal.",
    )
    side: Optional[Literal["long", "short"]] = Field(
        default=None,
        description="Position side.  Only 'long' for now; 'short' reserved for v0.3.",
    )
    entry_price: Optional[float] = Field(
        default=None,
        description="Entry target in the asset's quote currency (USD).",
    )
    stop_loss: Optional[float] = Field(
        default=None,
        description="Stop-loss price in USD.  Computed from ATR or fixed distance.",
    )
    take_profit: Optional[float] = Field(
        default=None,
        description="Optional take-profit price in USD.  Not used by EMA cross yet.",
    )
    size_usd: Optional[float] = Field(
        default=None,
        description="Position size in USD.  Must be <= max_position_size_usd and <= available equity.",
    )
    rating: Optional[PortfolioRating] = Field(
        default=None,
        description="Overall directional bias this tick.  Filled by signal processor after strategy runs.",
    )
    reason: str = Field(
        default="no_signal",
        description="Machine-readable reason for the signal.  Examples: ema_cross_up, stop_hit, no_signal.",
    )

    def is_no_op(self) -> bool:
        return self.action is None or self.action == TraderAction.HOLD

    def is_entry(self) -> bool:
        return self.action == TraderAction.OPEN_LONG

    def is_exit(self) -> bool:
        return self.action == TraderAction.CLOSE


# ---------------------------------------------------------------------------
# Reflection / Memory
# ---------------------------------------------------------------------------

class Reflection(BaseModel):
    """One reflection entry — generated when a position closes."""

    ts: str = Field(description="ISO-8601 UTC timestamp of the reflection.")
    pos_id: int = Field(description="Foreign key to positions.id.")
    strategy: str = Field(description="Strategy name, e.g. ema_cross.")
    symbol: str = Field(description="Trading pair, e.g. BTC.")
    side: str = Field(description="long | short.")
    entry_price: float = Field(description="Filled entry price.")
    exit_price: float = Field(description="Filled exit price.")
    pnl_usd: float = Field(description="Realized PnL in USD.")
    pnl_pct: float = Field(description="Realized PnL as percent of position size.")
    reason: str = Field(description="Why the position closed: cross_exit, stop_hit, manual.")
    lesson: str = Field(
        description="1-2 sentence reflection: what worked, what didn't, what to watch next time."
    )
    streak_before: int = Field(
        default=0,
        description="Win/loss streak count *before* this trade.  Positive = wins, negative = losses.")

    def to_markdown(self) -> str:
        emoji = "🟢" if self.pnl_usd > 0 else "🔴"
        return (
            f"{emoji} `{self.ts[:16]}` `{self.strategy}` `{self.symbol}` {self.side}\n"
            f"   entry: `{self.entry_price:,.4f}`  exit: `{self.exit_price:,.4f}`  "
            f"pnl: `${self.pnl_usd:+.4f}` ({self.pnl_pct:+.2f}%)\n"
            f"   reason: `{self.reason}`  streak_before: {self.streak_before}\n"
            f"   lesson: _{self.lesson}_"
        )
