"""Risk module — the rails that keep us from blowing up.

Order of checks (every tick):
  1. Kill switch tripped? → halt everything
  2. Max drawdown hit? → trip kill switch, halt
  3. Max open positions? → block new entries
  4. Max trades today? → block new entries
  5. Daily loss limit? → block new entries
  6. Fear & Greed extreme fear? → block new entries (fail-open)
  7. Per-position size cap? → cap the size

If any of these trip, fire a Telegram alert.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass
from typing import Callable, Optional
from cryptocrat.utils.config import RiskConfig, FearGreedConfig
from cryptocrat.data.state import StateDB
from cryptocrat.utils.signal_processor import SignalProcessor
from cryptocrat.utils.fear_greed import FearGreedClient

log = logging.getLogger(__name__)


@dataclass
class RiskVerdict:
    allowed: bool
    reason: str = ""
    capped_size_usd: Optional[float] = None   # if allowed but reduced
    tripped_kill_switch: bool = False


class RiskManager:
    def __init__(self, cfg: RiskConfig, state: StateDB,
                 on_kill_switch: Optional[Callable[[str], None]] = None,
                 max_loss_streak: int = 3,
                 fear_greed_cfg: Optional[FearGreedConfig] = None,
                 fear_greed_client: Optional[FearGreedClient] = None):
        self.cfg = cfg
        self.state = state
        self.on_kill_switch = on_kill_switch or (lambda r: log.error(f"KILL SWITCH: {r}"))
        self.signal_processor = SignalProcessor(state, max_consecutive_losses_before_cooldown=max_loss_streak)
        self._fg_cfg = fear_greed_cfg
        self._fg_client = fear_greed_client

    def process_signal(self, raw_signal, strategy_name: str, symbol: str) -> "RiskVerdict":
        """Process a raw strategy signal through the signal processor + risk rails.
        Returns a RiskVerdict that the caller uses for execution."""
        proc = self.signal_processor.process(raw_signal, strategy_name, symbol)
        if proc.blocked:
            return RiskVerdict(False, proc.block_reason)

        if raw_signal.is_entry():
            return self.can_open_new(raw_signal.size_usd or 0.0)
        return RiskVerdict(True, "ok")  # exits are always allowed

    def can_open_new(self, proposed_size_usd: float) -> RiskVerdict:
        """Returns whether a new position can be opened, and any size cap."""
        if self.state.is_kill_switched():
            return RiskVerdict(False, "kill_switch_active")

        # Max drawdown
        equity = self.state.get_equity(self.cfg.starting_equity_usd)
        dd_pct = (self.cfg.starting_equity_usd - equity) / self.cfg.starting_equity_usd * 100
        if dd_pct >= self.cfg.max_drawdown_pct:
            reason = f"max_drawdown_hit: {dd_pct:.1f}% >= {self.cfg.max_drawdown_pct}%"
            self._trip_kill(reason)
            return RiskVerdict(False, reason, tripped_kill_switch=True)

        # Max open positions
        open_pos = self.state.get_open_positions()
        if len(open_pos) >= self.cfg.max_open_positions:
            return RiskVerdict(False, f"max_open_positions: {len(open_pos)}/{self.cfg.max_open_positions}")

        # Max trades today
        n_today = self.state.get_today_trade_count()
        if n_today >= self.cfg.max_trades_per_day:
            return RiskVerdict(False, f"max_trades_today: {n_today}/{self.cfg.max_trades_per_day}")

        # Daily loss
        today_pnl = self.state.get_today_pnl()
        daily_loss_limit = -(equity * self.cfg.max_daily_loss_pct / 100.0)
        if today_pnl <= daily_loss_limit:
            return RiskVerdict(False, f"daily_loss_limit: pnl=${today_pnl:.2f} <= ${daily_loss_limit:.2f}")

        # Fear & Greed extreme fear filter (fail-open)
        if self._fg_cfg and self._fg_cfg.enabled and self._fg_client:
            reading = self._fg_client.get_reading()
            if reading and reading.value <= self._fg_cfg.extreme_fear_threshold:
                return RiskVerdict(False, f"fear_greed_extreme_fear: {reading.value} ({reading.classification})")

        # Cap position size
        capped = min(proposed_size_usd, self.cfg.max_position_size_usd)
        # Also cap to remaining equity
        capped = min(capped, max(0.0, equity))
        if capped < 0.10:  # less than 10c — not worth trading
            return RiskVerdict(False, f"insufficient_equity: ${capped:.2f}")

        if capped < proposed_size_usd:
            return RiskVerdict(True, f"size_capped: ${proposed_size_usd:.2f} → ${capped:.2f}", capped_size_usd=capped)
        return RiskVerdict(True, "ok", capped_size_usd=capped)

    def reset_daily(self) -> None:
        """Call at the start of each day to reset daily limits (currently no-op; just stats)."""
        pass

    def _trip_kill(self, reason: str) -> None:
        if not self.state.is_kill_switched():
            self.state.set_kill_switch(True, reason)
            self.on_kill_switch(reason)

    def manual_resume(self) -> None:
        """Operator override to clear kill switch."""
        self.state.set_kill_switch(False)
        log.info("kill switch cleared by operator")
