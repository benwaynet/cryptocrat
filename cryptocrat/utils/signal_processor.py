"""SignalProcessor — normalizes strategy outputs before they hit risk / execution.

Inspired by TradingAgents' signal_processing.py, but rules-based instead of
LLM-driven.  Adds a `rating` field to every signal and enforces a minimum
conviction threshold after losing streaks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cryptocrat.agents.schemas import Signal, TraderAction, PortfolioRating
from cryptocrat.utils.rating import parse_rating
from cryptocrat.data.state import StateDB


@dataclass
class ProcessedSignal:
    signal: Signal
    rating: str          # Long / Neutral / Short
    blocked: bool        # True if risk-streak logic killed it
    block_reason: str = ""


class SignalProcessor:
    """Wraps a raw strategy signal and adds a deterministic rating + streak guard."""

    def __init__(
        self,
        state: StateDB,
        max_consecutive_losses_before_cooldown: int = 3,
        cooldown_reason: str = "loss_streak_cooldown",
    ):
        self.state = state
        self.max_losses = max_consecutive_losses_before_cooldown
        self.cooldown_reason = cooldown_reason

    def _current_streak(self) -> int:
        """Return win/loss streak.  Positive = consecutive wins, negative = consecutive losses."""
        refs = self.state.get_recent_reflections(20)
        if not refs:
            return 0
        streak = 0
        for r in reversed(refs):
            if r["pnl_usd"] > 0:
                if streak <= 0:
                    streak = 1
                else:
                    streak += 1
            else:
                if streak >= 0:
                    streak = -1
                else:
                    streak -= 1
        return streak

    def process(self, raw: Signal, strategy_name: str, symbol: str) -> ProcessedSignal:
        """Add rating and apply loss-streak cooldown."""
        # Derive rating from action
        if raw.is_entry():
            rating = PortfolioRating.LONG
        elif raw.is_exit():
            # Exits don't carry a directional rating
            rating = PortfolioRating.NEUTRAL
        else:
            rating = PortfolioRating.NEUTRAL

        # Update signal in-place (optional — caller may ignore)
        raw.rating = rating

        # Loss-streak guard: if we've lost N in a row, block new entries
        if raw.is_entry():
            streak = self._current_streak()
            if streak <= -self.max_losses:
                return ProcessedSignal(
                    signal=raw,
                    rating=rating.value,
                    blocked=True,
                    block_reason=(
                        f"{self.cooldown_reason}: {abs(streak)} consecutive losses "
                        f"(>= {self.max_losses})"
                    ),
                )

        return ProcessedSignal(signal=raw, rating=rating.value, blocked=False)

    @staticmethod
    def parse_rating_from_text(text: str, default: str = "Neutral") -> str:
        """Utility: extract rating from any markdown / prose."""
        return parse_rating(text, default)
