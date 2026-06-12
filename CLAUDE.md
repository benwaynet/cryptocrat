# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

The project uses `pyproject.toml` for dependency tracking and `pytest` for tests. Install dependencies with `pip install -e ".[dev]"`.

- **Smoke test (one tick, no real money)**
  ```bash
  python -m cryptocrat.main --once
  ```

- **Run continuously** (ticks every `--interval` seconds; default is 60)
  ```bash
  python -m cryptocrat.main --interval 900
  ```

- **Generate the daily digest manually**
  ```bash
  python -m cryptocrat.digest
  ```

- **Run tests**
  ```bash
  pytest
  ```

- **Re-run a backtest inline**
  ```bash
  python -c "from cryptocrat.strategies.ema_cross import backtest; from cryptocrat.data.hyperliquid import HyperliquidClient; hl=HyperliquidClient(); df=hl.get_candles('BTC','4h',500); hl.close(); print(backtest(df, fast=20, slow=50))"
  ```

## Architecture

### Main loop (`cryptocrat/main.py`)

`main()` instantiates five core objects once at startup:
1. `HyperliquidClient` — data fetcher (with exponential-backoff retries)
2. `StateDB` — SQLite persistence
3. `Notifier` — Telegram adapter
4. `RiskManager` — safety rails
5. `ExecutionEngine` — `PaperExecution` by default; `LiveExecution` stub when `mode: live`

It then enters a `while` loop. Before the first tick `hl.ping()` is called; if it fails, the process aborts. Each tick calls `run_strategy()` for every enabled strategy. `run_strategy()` iterates over the strategy's configured `pairs`, fetches candles, checks open positions, generates a `Signal`, and passes it through risk before executing.

### Execution engine (`cryptocrat/execution/engine.py`)

`ExecutionEngine` is an abstract base with two concrete implementations:
- `PaperExecution` — simulates fills with slippage (`2 bps`) and fees (`5 bps`), computes unrealized PnL, and checks stop-loss hits.
- `LiveExecution` — stub that logs what it *would* do. Hyperliquid order placement is not wired in yet.

Entry and exit logic (position sizing, fee math, Telegram notifications, reflection logging) is shared in the base class via `execute_entry()` and `execute_exit()`. `main.py` delegates all fill/PnL/stop logic to the engine; it no longer contains inline paper math.

### Signal flow

1. `ema_cross.generate_signal()` emits a raw `Signal` (entry, exit, or no-op).
2. `RiskManager.process_signal()` delegates to `SignalProcessor.process()` first (adds rating, enforces loss-streak cooldown), then runs hard risk rails (`can_open_new()`).
3. If allowed, `main.py` calls `engine.execute_entry()` or `engine.execute_exit()`, which persist to `StateDB` and notify Telegram.

### Risk order of checks (`cryptocrat/risk/manager.py`)

Every entry signal is gated in this order:
1. Kill switch active? → halt
2. Max drawdown hit? → trip kill switch, halt
3. Max open positions? → block
4. Max trades today? → block
5. Daily loss limit? → block
6. Position size cap / equity cap → reduce or block

The kill switch is stored in `state_kv` inside SQLite. `RiskManager.manual_resume()` clears it.

### State schema (`cryptocrat/data/state.py`)

SQLite (`state.db`) with WAL mode and foreign keys. Core tables:
- `positions` — open/closed positions
- `trades` — every open and close action
- `daily_pnl` — daily summary (populated by digest, not strategy)
- `kill_switch_events` — audit log of kill-switch trips
- `state_kv` — key-value store (currently only `kill_switch`)
- `reflections` — generated on every position close via `_log_reflection()` in `main.py`

### Config layering (`cryptocrat/utils/config.py`)

`load_config()` reads `config.yaml`, then applies `.env` overrides (`CRYPTOCRAT_MODE`, `HYPERLIQUID_*`). Pydantic validates the result into `AppConfig`. Secrets must live in `.env`; `config.yaml` is safe to commit.

### Telegram notifier (`cryptocrat/notify/telegram.py`)

Fire-and-forget wrapper around `python-telegram-bot`. If no token/chat_id is configured, it falls back to logging the message body. `send()` is async-aware; `send_sync()` is used by cron-style jobs like `digest.py`.

### Daily digest (`cryptocrat/digest.py`)

Builds a Markdown summary of equity, open positions, recent trades, and reflections, then posts it via `Notifier.send_sync()`. Designed to run as a cron job (suggested: `0 8 * * *`).

## Important behaviors

- **Loss-streak cooldown**: `SignalProcessor` blocks new entries after 3 consecutive losses. Streak is computed from `reflections` table.
- **Reflections**: Every closed position creates a reflection row with a heuristic `lesson` string. These are used for streak tracking and appear in the daily digest.
- **Backtester**: `ema_cross.backtest()` is a walk-forward simulator on a DataFrame. It assumes long-only and uses the same ATR-stop and fee logic as the live paper engine.
- **Timeframes**: The project hardcodes `4h` for BTC because that was the only timeframe with positive expectancy in initial backtests. Changing timeframe or pairs should be accompanied by a backtest verification.
