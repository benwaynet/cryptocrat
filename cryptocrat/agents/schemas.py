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


# ---------------------------------------------------------------------------
# Structured LLM outputs (JSON-mode targets for agents/llm.py::llm_json)
# ---------------------------------------------------------------------------
# These decouple "what the LLM emits" from "what the rest of the code consumes"
# (StockReviewResult / SentimentResult / the debate dict). The agents build
# their public result objects FROM these validated models, so a malformed LLM
# response fails fast at the schema boundary instead of silently defaulting.

Rating = Literal["bullish", "bearish", "neutral"]


class StockReviewOutput(BaseModel):
    """Structured output emitted by StockReviewAgent via Ollama Cloud JSON mode."""

    rating: Rating = Field(description="Overall outlook: bullish | bearish | neutral.")
    score: float = Field(
        description="Conviction from -1.0 (strongly bearish) to +1.0 (strongly bullish)."
    )
    thesis: str = Field(description="2-3 sentences covering the bull and bear case.")
    primary_risk: str = Field(description="The biggest downside risk.")
    target_assessment: str = Field(description="Is the analyst price target reasonable?")


class SentimentOutput(BaseModel):
    """Structured output emitted by SentimentAgent via Ollama Cloud JSON mode."""

    sentiment: Rating = Field(description="bullish | bearish | neutral.")
    score: float = Field(
        description="Sentiment from -1.0 (strongly bearish) to +1.0 (strongly bullish)."
    )
    reasoning: str = Field(description="2-3 sentences justifying the sentiment.")


class DebateConsensus(BaseModel):
    """Structured consensus synthesized by the debate panels.

    Replaces the old ``[CONSENSUS]: ... | [RATING]: ... | [CONFIDENCE]: ...``
    prose format that callers had to regex-parse.
    """

    rating: Rating = Field(description="Final debate rating: bullish | bearish | neutral.")
    confidence: float = Field(
        ge=0.0, le=1.0, description="Consensus confidence, 0.0 to 1.0."
    )
    summary: str = Field(description="The final consensus answer, 1-3 sentences.")
    uncertainties: list[str] = Field(
        default_factory=list, description="Remaining open questions or risks."
    )


class LossAnalysis(BaseModel):
    """Structured output of the batch loss analyzer (Item 1).

    Produced by feeding recent *losing* reflection rows to Ollama Cloud and asking
    it to find recurring failure patterns.  Consumed by the digest's
    ``--analyze-losses`` mode.
    """

    summary: str = Field(description="2-3 sentence overview of what the losing trades have in common.")
    patterns: list[str] = Field(
        default_factory=list,
        description="Recurring failure patterns observed across the losing trades.",
    )
    worst_strategy: str = Field(
        default="", description="Strategy with the most/worst losses, or empty if no clear loser."
    )
    worst_symbol: str = Field(
        default="", description="Symbol with the most/worst losses, or empty if no clear loser."
    )
    suggested_adjustments: list[str] = Field(
        default_factory=list,
        description="Concrete, testable adjustments (parameter changes, filters, regime gates).",
    )


# ---------------------------------------------------------------------------
# Stock Screener schemas
# ---------------------------------------------------------------------------

class StockCandidate(BaseModel):
    """A single stock candidate identified by the screener."""

    symbol: str = Field(description="Stock ticker symbol, e.g. NVDA.")
    name: str = Field(description="Company name.")
    sector: str = Field(default="N/A", description="GICS sector.")
    market_cap: float = Field(default=0, description="Market cap in USD.")
    price: float = Field(default=0, description="Current price in USD.")
    score: float = Field(description="Composite attractiveness score, 0-100.")
    catalyst: str = Field(description="1-2 sentences on the key catalyst or reason this stock is attractive.")
    risk_flag: str = Field(description="1 sentence on the main risk or reason for caution.")
    valuation_signal: str = Field(
        default="neutral",
        description="undervalued | fair | overvalued — based on P/E, P/B, growth."
    )
    momentum_signal: str = Field(
        default="neutral",
        description="bullish | bearish | neutral — based on price action, RSI, SMA trends."
    )


class StockScreenerOutput(BaseModel):
    """Structured output emitted by StockScreenerAgent via Ollama Cloud JSON mode."""

    market_overview: str = Field(
        description="2-3 sentence summary of overall market conditions."
    )
    candidates: list[StockCandidate] = Field(
        description="Top investment candidates ranked by score (highest first)."
    )
    sectors_favorable: list[str] = Field(
        default_factory=list,
        description="Sectors currently showing favorable conditions."
    )
    sectors_unfavorable: list[str] = Field(
        default_factory=list,
        description="Sectors currently showing unfavorable conditions."
    )
    strategy_note: str = Field(
        default="",
        description="General investment strategy note for this market environment."
    )


# ---------------------------------------------------------------------------
# Crypto Scanner schemas
# ---------------------------------------------------------------------------

class CryptoCandidate(BaseModel):
    """A single crypto candidate identified by the scanner."""

    symbol: str = Field(description="Crypto ticker, e.g. BTC.")
    price: float = Field(default=0, description="Current price in USD.")
    change_24h: float = Field(default=0, description="24h price change %.")
    volume_24h: float = Field(default=0, description="24h volume in USD.")
    funding_rate: float = Field(default=0, description="Current funding rate (perpetuals).")
    oi_change: float = Field(default=0, description="Open interest change %.")
    score: float = Field(description="Composite attractiveness score, 0-100.")
    catalyst: str = Field(description="Key reason this asset is attractive right now.")
    risk_flag: str = Field(description="Main risk or reason for caution.")


class CryptoScannerOutput(BaseModel):
    """Structured output from the crypto scanner agent."""

    market_overview: str = Field(
        description="2-3 sentence summary of crypto market conditions."
    )
    candidates: list[CryptoCandidate] = Field(
        description="Top crypto candidates ranked by score (highest first)."
    )
    btc_dominance_trend: str = Field(
        default="neutral",
        description="rising | falling | stable — BTC dominance trend."
    )
    risk_environment: str = Field(
        default="neutral",
        description="risk-on | risk-off | neutral — overall crypto risk environment."
    )