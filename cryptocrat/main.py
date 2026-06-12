"""cryptocrat — main loop.

Wires together:
  - Hyperliquid data (candles, funding, mids)
  - Strategy (EMA cross)
  - Risk manager
  - Paper execution (fills at last mid, accounts for fees + slippage)
  - State (SQLite)
  - Telegram notifier

Run modes:
  python -m cryptocrat.main --once     # one tick, then exit (smoke test)
  python -m cryptocrat.main             # run forever, ticking every N seconds
"""
from __future__ import annotations
import os
import sys
import time
import signal
import logging
import argparse
from datetime import datetime, timezone
from pathlib import Path

from cryptocrat.utils.config import load_config
from cryptocrat.data.hyperliquid import HyperliquidClient
from cryptocrat.data.state import StateDB
from cryptocrat.strategies.ema_cross import generate_signal
from cryptocrat.risk.manager import RiskManager
from cryptocrat.notify.telegram import Notifier
from cryptocrat.agents.schemas import TraderAction


# ---------- logging ----------
LOGS = Path("logs")
LOGS.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS / "cryptocrat.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("cryptocrat")


# ---------- paper execution ----------
PAPER_FEE_BPS = 5.0     # 0.05% per side (HL taker on limit orders)
PAPER_SLIPPAGE_BPS = 2.0  # 0.02% adverse on market fills


def _log_reflection(state: StateDB, pos: dict, exit_price: float, pnl: float, reason: str) -> None:
    """Generate and store a reflection when a position closes."""
    from cryptocrat.utils.signal_processor import SignalProcessor
    sp = SignalProcessor(state)
    streak = sp._current_streak()
    # Simple heuristic lesson
    if pnl > 0:
        lesson = "Trade worked. Trend held long enough to capture profit."
    elif reason == "stop_hit":
        lesson = "Stop was too tight or volatility spiked. Consider widening ATR multiplier if this repeats."
    else:
        lesson = "Signal fired but trend reversed quickly. May need higher timeframe confirmation."
    state.add_reflection(
        pos_id=pos["id"],
        strategy=pos["strategy"],
        symbol=pos["symbol"],
        side=pos["side"],
        entry_price=pos["entry_price"],
        exit_price=exit_price,
        pnl_usd=pnl,
        pnl_pct=(pnl / pos["size_usd"] * 100) if pos["size_usd"] else 0.0,
        reason=reason,
        lesson=lesson,
        streak_before=streak,
    )


def paper_fill_price(mid: float, side: str) -> float:
    """Simulate a market fill — adverse slippage for the taker."""
    if side == "long":
        return mid * (1 + PAPER_SLIPPAGE_BPS / 10_000)
    elif side == "short":
        return mid * (1 - PAPER_SLIPPAGE_BPS / 10_000)
    return mid


def check_stop_hit(pos: dict, current_price: float) -> bool:
    """Returns True if stop loss is hit. Long: price <= stop. Short: price >= stop."""
    if pos["stop_loss"] is None:
        return False
    if pos["side"] == "long":
        return current_price <= pos["stop_loss"]
    elif pos["side"] == "short":
        return current_price >= pos["stop_loss"]
    return False


def unrealized_pnl(pos: dict, current_price: float) -> float:
    """Unrealized PnL in USD for an open position."""
    if pos["side"] == "long":
        return (current_price - pos["entry_price"]) / pos["entry_price"] * pos["size_usd"]
    elif pos["side"] == "short":
        (current_price - pos["entry_price"]) / pos["entry_price"] * pos["size_usd"]
    return 0.0


def run_strategy(
    hl: HyperliquidClient,
    state: StateDB,
    risk: RiskManager,
    notifier: Notifier,
    cfg,
    strategy_name: str,
    strategy_cfg,
) -> None:
    """One pass of one strategy across all configured pairs."""
    if not strategy_cfg.enabled:
        return

    for symbol in strategy_cfg.pairs:
        try:
            # Fetch candles
            df = hl.get_candles(symbol, strategy_cfg.timeframe, lookback_bars=200)
            if len(df) < 50:
                log.warning(f"{symbol}: insufficient bars ({len(df)}), skipping")
                continue

            # Check existing open position
            open_pos = state.get_open_position(strategy_name, symbol)
            has_open_long = open_pos is not None and open_pos["side"] == "long"

            # Mid price for stop check / unrealized PnL
            mids = hl.get_all_mids()
            mid = float(mids.get(symbol, 0))
            if mid <= 0:
                log.warning(f"{symbol}: no mid price, skipping")
                continue

            # If we have a position, check stop first
            if open_pos:
                if check_stop_hit(open_pos, mid):
                    fill_px = paper_fill_price(mid, open_pos["side"])
                    pnl = unrealized_pnl(open_pos, fill_px)
                    pnl -= open_pos["size_usd"] * PAPER_FEE_BPS / 10_000
                    state.close_position(open_pos["id"], fill_px, pnl, "stop_hit")
                    _log_reflection(state, open_pos, fill_px, pnl, "stop_hit")
                    notifier.send(
                        f"🛑 *STOP HIT* {strategy_name} {symbol}\n"
                        f"   side: `{open_pos['side']}`\n"
                        f"   entry: `${open_pos['entry_price']:,.4f}`\n"
                        f"   exit:  `${fill_px:,.4f}`\n"
                        f"   pnl:   `${pnl:+.4f}`\n"
                        f"   equity: `${state.get_equity(cfg.risk.starting_equity_usd):.4f}`"
                    )
                    log.info(f"{strategy_name} {symbol} stop hit, pnl=${pnl:+.4f}")
                    continue

            # Generate signal
            equity = state.get_equity(cfg.risk.starting_equity_usd)
            sig = generate_signal(
                df,
                fast=strategy_cfg.fast_ema,
                slow=strategy_cfg.slow_ema,
                atr_period=strategy_cfg.atr_period,
                atr_stop_mult=strategy_cfg.atr_stop_mult,
                equity_usd=equity,
                risk_per_trade_pct=strategy_cfg.risk_per_trade_pct,
                has_open_long=has_open_long,
            )

            if sig.is_no_op():
                continue

            # Process through signal processor + risk rails
            verdict = risk.process_signal(sig, strategy_name, symbol)
            if not verdict.allowed:
                log.info(f"{strategy_name} {symbol} blocked: {verdict.reason}")
                continue

            # EXIT signal
            if sig.is_exit() and open_pos:
                fill_px = paper_fill_price(mid, open_pos["side"])
                pnl = unrealized_pnl(open_pos, fill_px)
                pnl -= open_pos["size_usd"] * PAPER_FEE_BPS / 10_000
                state.close_position(open_pos["id"], fill_px, pnl, "cross_exit")
                _log_reflection(state, open_pos, fill_px, pnl, "cross_exit")
                notifier.send(
                    f"🔻 *EXIT* {strategy_name} {symbol} (cross down)\n"
                    f"   entry: `${open_pos['entry_price']:,.4f}`\n"
                    f"   exit:  `${fill_px:,.4f}`\n"
                    f"   pnl:   `${pnl:+.4f}`\n"
                    f"   equity: `${state.get_equity(cfg.risk.starting_equity_usd):.4f}`"
                )
                log.info(f"{strategy_name} {symbol} exit on cross, pnl=${pnl:+.4f}")
                continue

            # ENTRY signal
            if sig.is_entry() and not open_pos:
                final_size = verdict.capped_size_usd
                fill_px = paper_fill_price(mid, sig.side)
                state.open_position(
                    strategy_name, symbol, sig.side, fill_px, final_size, sig.stop_loss,
                    metadata={"reason": sig.reason}
                )
                notifier.send(
                    f"🟢 *ENTRY* {strategy_name} {symbol} ({sig.reason})\n"
                    f"   side:  `long`\n"
                    f"   entry: `${fill_px:,.4f}`\n"
                    f"   stop:  `${sig.stop_loss:,.4f}`\n"
                    f"   size:  `${final_size:.2f}`\n"
                    f"   equity: `${state.get_equity(cfg.risk.starting_equity_usd):.4f}`"
                )
                log.info(f"{strategy_name} {symbol} ENTRY long @ {fill_px:.4f} size=${final_size:.2f}")

        except Exception as e:
            log.exception(f"{strategy_name} {symbol} tick failed: {e}")
            if cfg.telegram.notify_on_error:
                notifier.send_sync(f"⚠️ `{strategy_name} {symbol}` error: `{e}`")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Run one tick then exit")
    parser.add_argument("--interval", type=int, default=60, help="Seconds between ticks (default 60)")
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    log.info(f"cryptocrat starting | mode={cfg.mode} | interval={args.interval}s")
    log.info(f"  config: {args.config}")
    log.info(f"  strategies: {[k for k, v in cfg.strategies.__dict__.items() if v.enabled]}")
    log.info(f"  universe: {cfg.universe}")
    log.info(f"  starting_equity: ${cfg.risk.starting_equity_usd}")

    if cfg.mode == "live":
        log.warning("⚠️  LIVE MODE — real money at risk")
    else:
        log.info("📝 PAPER MODE — no real money")

    hl = HyperliquidClient(cfg.hyperliquid.base_url)
    state = StateDB(cfg.paths.state_db)
    notifier = Notifier(enabled=cfg.telegram.enabled)
    risk = RiskManager(
        cfg.risk, state,
        on_kill_switch=lambda r: notifier.send_sync(f"🚨 *KILL SWITCH* tripped\n   {r}"),
    )

    # Initial test message
    notifier.send_sync(
        f"🤖 *cryptocrat online* (mode={cfg.mode})\n"
        f"   strategies: `{[k for k,v in cfg.strategies.__dict__.items() if v.enabled]}`\n"
        f"   starting equity: `${cfg.risk.starting_equity_usd}`\n"
        f"   time: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}`"
    )

    # SIGINT handler
    running = True
    def stop(sig, frame):
        nonlocal running
        log.info("shutdown signal received")
        running = False
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    # Main loop
    tick = 0
    while running:
        try:
            tick += 1
            log.debug(f"--- tick {tick} ---")
            run_strategy(hl, state, risk, notifier, cfg, "ema_cross", cfg.strategies.ema_cross)
        except Exception as e:
            log.exception(f"main loop error: {e}")
            if cfg.telegram.notify_on_error:
                notifier.send_sync(f"⚠️ main loop error: `{e}`")

        if args.once:
            log.info("--once: exiting after 1 tick")
            break

        for _ in range(args.interval):
            if not running:
                break
            time.sleep(1)

    hl.close()
    log.info("cryptocrat shutdown clean")
    notifier.send_sync("🛑 *cryptocrat* shutdown clean")


if __name__ == "__main__":
    main()
