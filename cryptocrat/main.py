"""cryptocrat — main loop.

Wires together:
  - Hyperliquid data (candles, funding, mids)
  - Strategy dispatch (EMA cross, Mean Reversion, Donchian Breakout)
  - Risk manager
  - Execution engine (paper or live)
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
from cryptocrat.data.failover import FailoverClient
from cryptocrat.data.state import StateDB
from cryptocrat.strategies.ema_cross import generate_signal as ema_generate_signal
from cryptocrat.strategies.mean_reversion import generate_signal as mr_generate_signal
from cryptocrat.strategies.donchian_breakout import generate_signal as db_generate_signal
from cryptocrat.risk.manager import RiskManager
from cryptocrat.notify.telegram import Notifier
from cryptocrat.execution.engine import PaperExecution, LiveExecution
from cryptocrat.utils.fear_greed import FearGreedClient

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


# ---------- strategy dispatch ----------
_STRATEGY_REGISTRY = {
    "ema_cross": ema_generate_signal,
    "mean_reversion": mr_generate_signal,
    "donchian_breakout": db_generate_signal,
}


def dispatch_generate_signal(strategy_name: str):
    """Return the generate_signal function for a strategy."""
    return _STRATEGY_REGISTRY.get(strategy_name, ema_generate_signal)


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


def _build_signal_kwargs(strategy_name: str, strategy_cfg, df, equity_usd: float, has_open_long: bool):
    """Build kwargs for a strategy's generate_signal from its config."""
    common = {
        "df": df,
        "equity_usd": equity_usd,
        "risk_per_trade_pct": strategy_cfg.risk_per_trade_pct,
        "has_open_long": has_open_long,
    }
    if strategy_name == "ema_cross":
        common.update(
            {
                "fast": strategy_cfg.fast_ema,
                "slow": strategy_cfg.slow_ema,
                "atr_period": strategy_cfg.atr_period,
                "atr_stop_mult": strategy_cfg.atr_stop_mult,
            }
        )
    elif strategy_name == "mean_reversion":
        common.update(
            {
                "bb_period": strategy_cfg.bb_period,
                "bb_std": strategy_cfg.bb_std,
                "rsi_period": strategy_cfg.rsi_period,
                "atr_period": strategy_cfg.atr_period,
                "atr_stop_mult": strategy_cfg.atr_stop_mult,
                "rsi_entry": strategy_cfg.rsi_entry,
                "rsi_exit": strategy_cfg.rsi_exit,
                "adx_max": strategy_cfg.adx_max,
                "cooldown_bars": strategy_cfg.cooldown_bars,
            }
        )
    elif strategy_name == "donchian_breakout":
        common.update(
            {
                "channel_period": strategy_cfg.channel_period,
                "ema_fast": strategy_cfg.ema_fast,
                "ema_slow": strategy_cfg.ema_slow,
                "atr_period": strategy_cfg.atr_period,
                "atr_stop_mult": strategy_cfg.atr_stop_mult,
            }
        )
    return common


def run_strategy(
    client: FailoverClient,
    state: StateDB,
    risk: RiskManager,
    engine,
    cfg,
    strategy_name: str,
    strategy_cfg,
) -> None:
    """One pass of one strategy across all configured pairs."""
    if not strategy_cfg.enabled:
        return

    gen_signal = dispatch_generate_signal(strategy_name)

    for symbol in strategy_cfg.pairs:
        try:
            # Fetch candles
            df = client.get_candles(symbol, strategy_cfg.timeframe, lookback_bars=200)
            if len(df) < 50:
                log.warning(f"{symbol}: insufficient bars ({len(df)}), skipping")
                continue

            # Check existing open position
            open_pos = state.get_open_position(strategy_name, symbol)
            has_open_long = open_pos is not None and open_pos["side"] == "long"

            # Mid price for stop check / unrealized PnL
            mids = client.get_all_mids()
            mid = float(mids.get(symbol, 0))
            if mid <= 0:
                log.warning(f"{symbol}: no mid price, skipping")
                continue

            # If we have a position, check stop first
            if open_pos:
                if engine.check_stop_hit(open_pos, mid):
                    fill = engine.execute_exit(strategy_name, symbol, open_pos, mid, "stop_hit")
                    _log_reflection(state, open_pos, fill.price, fill.pnl_usd, "stop_hit")
                    continue

            # Generate signal
            equity = state.get_equity(cfg.risk.starting_equity_usd)
            kwargs = _build_signal_kwargs(strategy_name, strategy_cfg, df, equity, has_open_long)
            sig = gen_signal(**kwargs)

            if sig.is_no_op():
                continue

            # Process through signal processor + risk rails
            verdict = risk.process_signal(sig, strategy_name, symbol)
            if not verdict.allowed:
                log.info(f"{strategy_name} {symbol} blocked: {verdict.reason}")
                continue

            # EXIT signal
            if sig.is_exit() and open_pos:
                fill = engine.execute_exit(strategy_name, symbol, open_pos, mid, "cross_exit")
                _log_reflection(state, open_pos, fill.price, fill.pnl_usd, "cross_exit")
                continue

            # ENTRY signal
            if sig.is_entry() and not open_pos:
                final_size = verdict.capped_size_usd
                engine.execute_entry(strategy_name, symbol, sig, final_size, mid)

        except Exception as e:
            log.exception(f"{strategy_name} {symbol} tick failed: {e}")
            if cfg.telegram.notify_on_error:
                engine.notifier.send_sync(f"⚠️ `{strategy_name} {symbol}` error: `{e}`")


def _fg_status(fg_client) -> str:
    """Format Fear & Greed reading for the startup message."""
    if not fg_client:
        return ""
    reading = fg_client.get_reading()
    if reading:
        return f" ({reading.value} {reading.classification})"
    return ""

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

    # Pass the universe to the failover client so YahooFinanceClient can use it for mids
    client = FailoverClient(
        hl_url=cfg.hyperliquid.base_url,
        universe=cfg.universe,
        fmp_enabled=cfg.fmp.enabled,
        fmp_retries=cfg.fmp.retries,
        fmp_backoff=cfg.fmp.backoff_factor,
        fmp_timeout=cfg.fmp.timeout,
    )
    state = StateDB(cfg.paths.state_db)
    notifier = Notifier(enabled=cfg.telegram.enabled)

    # Fear & Greed regime filter (fail-open)
    fg_client = FearGreedClient(cache_ttl=cfg.fear_greed.cache_ttl) if cfg.fear_greed.enabled else None

    risk = RiskManager(
        cfg.risk,
        state,
        on_kill_switch=lambda r: notifier.send_sync(f"🚨 *KILL SWITCH* tripped\n   {r}"),
        fear_greed_cfg=cfg.fear_greed if cfg.fear_greed.enabled else None,
        fear_greed_client=fg_client,
    )

    engine = LiveExecution(state, notifier, cfg) if cfg.mode == "live" else PaperExecution(state, notifier, cfg)

    # Initial test message
    notifier.send_sync(
        f"🤖 *cryptocrat online* (mode={cfg.mode})\n"
        f"   source: `{client.active_source}`\n"
        f"   strategies: `{[k for k, v in cfg.strategies.__dict__.items() if v.enabled]}`\n"
        f"   starting equity: `${cfg.risk.starting_equity_usd}`\n"
        f"   fmp failover: `{'on' if client._fmp_enabled else 'off'}`\n"
        f"   fear & greed: `{'on' if fg_client else 'off'}`"
        f"{_fg_status(fg_client)}\n"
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

    # Health check before first tick
    if not client.ping():
        log.error("No data source reachable (HL + Kraken + Binance + Yahoo) — aborting")
        notifier.send_sync("🚨 *cryptocrat* aborting: No data source reachable (HL + Kraken + Binance + Yahoo down)")
        return

    # Main loop
    tick = 0
    while running:
        try:
            tick += 1
            log.debug(f"--- tick {tick} ---")

            if not client.ping():
                log.warning("All data sources unreachable this tick — skipping")
                if cfg.telegram.notify_on_error:
                    notifier.send_sync("⚠️ All data sources unreachable — skipping this tick")
            else:
                # Run all enabled strategies
                for s_name, s_cfg in cfg.strategies.__dict__.items():
                    if hasattr(s_cfg, "enabled") and s_cfg.enabled:
                        run_strategy(client, state, risk, engine, cfg, s_name, s_cfg)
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

    client.close()
    log.info("cryptocrat shutdown clean")
    notifier.send_sync("🛑 *cryptocrat* shutdown clean")


if __name__ == "__main__":
    main()