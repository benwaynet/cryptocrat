"""Execution engines — paper vs live order handling.

The execution engine is responsible for:
  - Simulating or performing fills
  - Accounting for fees and slippage
  - Computing unrealized PnL
  - Checking stop-loss hits
  - Persisting trades to StateDB and notifying Telegram

`PaperExecution` is the default.  `LiveExecution` is a stub that logs
what it *would* do until real Hyperliquid order placement is wired in.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from cryptocrat.data.state import StateDB
from cryptocrat.notify.telegram import Notifier
from cryptocrat.agents.schemas import Signal

log = logging.getLogger(__name__)


@dataclass
class Fill:
    price: float
    pnl_usd: float
    fee_usd: float
    reason: str


class ExecutionEngine(ABC):
    """Base interface for order execution."""

    def __init__(self, state: StateDB, notifier: Notifier, cfg):
        self.state = state
        self.notifier = notifier
        self.cfg = cfg

    @abstractmethod
    def fill_price(self, mid: float, side: str) -> float:
        """Return the executed fill price for a given side and mid."""
        ...

    @abstractmethod
    def unrealized_pnl(self, pos: dict, current_price: float) -> float:
        ...

    def check_stop_hit(self, pos: dict, current_price: float) -> bool:
        """Returns True if the stop loss is hit."""
        if pos["stop_loss"] is None:
            return False
        if pos["side"] == "long":
            return current_price <= pos["stop_loss"]
        elif pos["side"] == "short":
            return current_price >= pos["stop_loss"]
        return False

    def execute_entry(
        self,
        strategy_name: str,
        symbol: str,
        sig: Signal,
        final_size: float,
        mid: float,
    ) -> int:
        """Open a position and record the trade.  Returns the position id."""
        fill_px = self.fill_price(mid, sig.side)
        pos_id = self.state.open_position(
            strategy_name, symbol, sig.side, fill_px, final_size, sig.stop_loss,
            metadata={"reason": sig.reason}
        )
        self.notifier.send(
            f"🟢 *ENTRY* {strategy_name} {symbol} ({sig.reason})\n"
            f"   side:  `{sig.side}`\n"
            f"   entry: `${fill_px:,.4f}`\n"
            f"   stop:  `${sig.stop_loss:,.4f}`\n"
            f"   size:  `${final_size:.2f}`\n"
            f"   equity: `${self.state.get_equity(self.cfg.risk.starting_equity_usd):.4f}`"
        )
        log.info(f"{strategy_name} {symbol} ENTRY {sig.side} @ {fill_px:.4f} size=${final_size:.2f}")
        return pos_id

    def execute_exit(
        self,
        strategy_name: str,
        symbol: str,
        pos: dict,
        mid: float,
        reason: str,
    ) -> Fill:
        """Close a position and record the trade.  Returns fill details."""
        fill_px = self.fill_price(mid, pos["side"])
        pnl = self.unrealized_pnl(pos, fill_px)
        fee = pos["size_usd"] * self.fee_bps / 10_000
        realized_pnl = pnl - fee
        self.state.close_position(pos["id"], fill_px, realized_pnl, reason)
        self.notifier.send(
            f"{'🛑' if reason == 'stop_hit' else '🔻'} *{'STOP HIT' if reason == 'stop_hit' else 'EXIT'}* {strategy_name} {symbol}\n"
            f"   side: `{pos['side']}`\n"
            f"   entry: `${pos['entry_price']:,.4f}`\n"
            f"   exit:  `${fill_px:,.4f}`\n"
            f"   pnl:   `${realized_pnl:+.4f}`\n"
            f"   equity: `${self.state.get_equity(self.cfg.risk.starting_equity_usd):.4f}`"
        )
        log.info(f"{strategy_name} {symbol} {reason}, pnl=${realized_pnl:+.4f}")
        return Fill(price=fill_px, pnl_usd=realized_pnl, fee_usd=fee, reason=reason)

    @property
    @abstractmethod
    def fee_bps(self) -> float:
        ...


class PaperExecution(ExecutionEngine):
    """Simulates market fills with slippage and fixed fees."""

    SLIPPAGE_BPS = 2.0   # adverse slippage on market fills
    FEE_BPS = 5.0        # per side (HL taker on limit orders)

    @property
    def fee_bps(self) -> float:
        return self.FEE_BPS

    def fill_price(self, mid: float, side: str) -> float:
        if side == "long":
            return mid * (1 + self.SLIPPAGE_BPS / 10_000)
        elif side == "short":
            return mid * (1 - self.SLIPPAGE_BPS / 10_000)
        return mid

    def unrealized_pnl(self, pos: dict, current_price: float) -> float:
        if pos["side"] == "long":
            return (current_price - pos["entry_price"]) / pos["entry_price"] * pos["size_usd"]
        elif pos["side"] == "short":
            return (pos["entry_price"] - current_price) / pos["entry_price"] * pos["size_usd"]
        return 0.0


class LiveExecution(ExecutionEngine):
    """Stub for real Hyperliquid order placement.

    Currently logs what it *would* do.  Future work: wire in HL
    exchange API for order creation / cancellation.
    """

    @property
    def fee_bps(self) -> float:
        # Hyperliquid taker fee
        return 3.5

    def fill_price(self, mid: float, side: str) -> float:
        # In live mode we won't know the fill price until the exchange reports it.
        # We return mid as a placeholder; the real fill will come from the exchange.
        log.warning("LiveExecution.fill_price is a stub — replace with actual fill from exchange")
        return mid

    def unrealized_pnl(self, pos: dict, current_price: float) -> float:
        if pos["side"] == "long":
            return (current_price - pos["entry_price"]) / pos["entry_price"] * pos["size_usd"]
        elif pos["side"] == "short":
            return (pos["entry_price"] - current_price) / pos["entry_price"] * pos["size_usd"]
        return 0.0
