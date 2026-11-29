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
  python -m cryptocrat.digest --analyze-losses          # append LLM analysis of recent losing trades
  python -m cryptocrat.digest --analyze-losses --loss-days 30
  ```
- **Stock screener (discover investment opportunities)**
  ```bash
  python -m cryptocrat.stock_review                          # screener mode (default) — discover new stocks
  python -m cryptocrat.stock_review --mode watchlist         # review watchlist stocks (old behavior)
  python -m cryptocrat.stock_review --symbol AAPL            # review single stock
  python -m cryptocrat.stock_review --debate                # include multi-agent debate
  python -m cryptocrat.stock_review --top 10                # return top 10 candidates
  python -m cryptocrat.stock_review --no-telegram           # print to stdout only
  ```
- **Crypto scanner (discover crypto opportunities)**
  ```bash
  python -m cryptocrat.crypto_review                        # scan crypto market
  python -m cryptocrat.crypto_review --top 15               # top 15 candidates
  python -m cryptocrat.crypto_review --symbol SOL AVAX      # include extra symbols
  python -m cryptocrat.crypto_review --no-telegram          # print to stdout only
  ```
- **Run tests** / a single test
  ```bash
  pytest
  pytest tests/test_risk_manager.py::TestRiskManager::test_max_drawdown_trips_kill_switch
  pytest tests/test_agent_eval.py -m live   # opt-in: real OpenRouter, needs CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1
  ```
- **Lint** (ruff is configured in `pyproject.toml`, line-length 120, E501 ignored)
  ```bash
  ruff check .
  ```
- **Re-run a backtest inline** (each strategy ships its own `backtest(df, ...)`)
  ```bash
  python -c "from cryptocrat.strategies.ema_cross import backtest; from cryptocrat.data.failover import FailoverClient; c=FailoverClient(); df=c.get_candles('BTC','4h',500); c.close(); print(backtest(df, fast=20, slow=50))"
  ```

## Architecture

### Main loop (`cryptocrat/main.py`)

`main()` instantiates five core objects once at startup:
1. `FailoverClient` — data fetcher with multi-exchange fallback (replaces the old direct `HyperliquidClient`; see Data layer below)
2. `StateDB` — SQLite persistence
3. `Notifier` — Telegram adapter
4. `RiskManager` — safety rails
5. `ExecutionEngine` — `PaperExecution` by default; `LiveExecution` stub when `mode: live`

It then enters a `while` loop. Before the first tick `client.ping()` is called; if no source is reachable, the process aborts. Each tick iterates every enabled strategy in `cfg.strategies` and calls `run_strategy()`, which fetches candles, checks open positions, generates a `Signal`, and passes it through risk before executing. Per-tick exceptions are caught per `(strategy, symbol)` so one failing pair doesn't kill the loop.

**Strategy dispatch:** `_STRATEGY_REGISTRY` maps `ema_cross` / `mean_reversion` / `donchian_breakout` → their `generate_signal` functions. `_build_signal_kwargs()` translates each strategy's Pydantic config block into the kwargs that strategy's `generate_signal` expects. To add a strategy: add a config class in `utils/config.py`, register it in `_STRATEGY_REGISTRY`, and extend `_build_signal_kwargs()`.

### Data layer (`cryptocrat/data/`)

`FailoverClient` (`failover.py`) is the single data adapter `main.py` talks to. It mirrors `HyperliquidClient`'s interface and tries sources in priority order: **Hyperliquid → Kraken → Binance → Yahoo Finance**, falling back on error or empty results. `_active_source` tracks which source last succeeded and is reported in the startup Telegram message.

- **Stock symbols** (`AAPL`, `MSFT`, `GOOGL`, …) skip the crypto exchanges entirely and route straight to `YahooFinanceClient` (`ystock.py`), since crypto exchanges don't list equities. `_is_stock()` is the heuristic: known-stock set, else uppercase-alpha that isn't a known crypto ticker.
- Crypto-only methods (`get_meta`, `get_meta_and_asset_ctxs`) are HL-only and return empty on fallback.
- `get_all_mids()` splits the universe by asset class: crypto mids from the last successful candle source (then other crypto exchanges), stock mids always from Yahoo.

The universe now mixes crypto and equities (`config.yaml` → `universe`), and each strategy's `pairs` may include stocks. Yahoo Finance (yfinance) is **not** listed in `pyproject.toml` dependencies — it's imported lazily inside `ystock.py`; install it separately if running against stock symbols.

### Execution engine (`cryptocrat/execution/engine.py`)

`ExecutionEngine` is an abstract base with two concrete implementations:
- `PaperExecution` — simulates fills with slippage (`2 bps`) and fees (`5 bps`), computes unrealized PnL, and checks stop-loss hits.
- `LiveExecution` — stub that logs what it *would* do. Hyperliquid order placement is not wired in yet.

Entry and exit logic (position sizing, fee math, Telegram notifications, reflection logging) is shared in the base class via `execute_entry()` and `execute_exit()`. `main.py` delegates all fill/PnL/stop logic to the engine; it no longer contains inline paper math. `_log_reflection()` (in `main.py`) writes the reflection row on every close.

### Signal flow

1. A strategy's `generate_signal()` emits a raw `Signal` (`agents/schemas.py` — Pydantic model with `action` (`Open Long` / `Close` / `Hold`), `side`, `entry_price`, `stop_loss`, `size_usd`, `rating`, `reason`).
2. `RiskManager.process_signal()` delegates to `SignalProcessor.process()` first (derives a 3-tier `rating` — Long / Neutral / Short — and enforces loss-streak cooldown), then runs hard risk rails (`can_open_new()`).
3. If allowed, `main.py` calls `engine.execute_entry()` or `engine.execute_exit()`, which persist to `StateDB` and notify Telegram.

`SignalProcessor` (`utils/signal_processor.py`) is rules-based (not LLM-driven): it computes the win/loss streak from the `reflections` table and blocks new entries after 3 consecutive losses. `utils/rating.py` is a deterministic regex parser that extracts Long/Neutral/Short from prose without an LLM call — used by the signal processor and digest builder.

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

`load_config()` reads `config.yaml`, then applies `.env` overrides (`CRYPTOCRAT_MODE`, `HYPERLIQUID_*`). Pydantic validates the result into `AppConfig`. Each strategy has its own config class (`EmaCrossConfig`, `MeanReversionConfig`, `DonchianBreakoutConfig`, …) nested under `StrategiesConfig`. Secrets must live in `.env`; `config.yaml` is safe to commit.

### Telegram notifier (`cryptocrat/notify/telegram.py`)

Fire-and-forget wrapper around `python-telegram-bot`. If no token/chat_id is configured, it falls back to logging the message body. `send()` is async-aware; `send_sync()` is used by cron-style jobs like `digest.py` and by `main.py`'s startup/error notifications.

### Daily digest (`cryptocrat/digest.py`)

Builds a Markdown summary of equity, open positions, recent trades, and reflections, then posts it via `Notifier.send_sync()`. Designed to run as a cron job (suggested: `0 8 * * *`).

With `--analyze-losses` it also runs the batch LLM loss analyzer (`agents/loss_analysis.py`) over recent losing reflections and appends a structured findings section. Options: `--loss-days N` (restrict to last N days), `--loss-limit N` (max trades fed, default 50). Requires `OPENROUTER_API_KEY`; degrades to a skip note if the key is missing, the call fails, or there are no losing trades — so the digest never crashes on the optional analysis. Losers are read via `StateDB.get_recent_losing_reflections(limit, days)`.

## LLM agents (`cryptocrat/agents/`)

Two distinct agent families live here. They are **standalone tools, not wired into the main trading loop** — the main loop is purely rules-based strategies.

- **Crypto agents** (`context.py`, `sentiment.py`, `debate.py`) — adapted from FinGPT / FinGPT_MultiAgentsRAG. `CryptoSourceRetriever` fetches ranked context snippets (on-chain > news > social, weighted), `SentimentAgent` classifies bullish/bearish/neutral via OpenRouter, `DebatePanel` runs a 3-agent multi-round debate. Sources are **simulated** by default. There is no CLI entrypoint — these are library code awaiting integration.
- **Stock review** (`stock_context.py`, `stock_review.py`, `stock_debate.py`) — uses **real yfinance fundamentals** (P/E, P/B, margins, analyst ratings, price action, balance-sheet health, news) fed to a OpenRouter LLM. Has a runnable CLI (`stock_review.py` at the package root, see below).
- **Loss analysis** (`loss_analysis.py`) — batch LLM analysis of recent *losing* `reflections` rows; emits a structured `LossAnalysis` (patterns, worst strategy/symbol, testable adjustments). Wired into the digest via `--analyze-losses` (see Daily digest below). Decoupled from the hot loop by design.

### Shared OpenRouter client (`agents/llm.py`)

All agent OpenRouter calls route through this module — what every agent used to duplicate (API key, endpoint, retry/backoff) plus the determinism contract:

- **`groq_json(messages, output_model, ...)`** — requests OpenRouter JSON mode (`response_format={"type":"json_object"}`), injects the Pydantic model's JSON schema into the prompt, and validates the response against `output_model`, retrying with a corrective nudge on parse/validation failure. This is the structured-output replacement for the old `[RATING]: ...` regex parsers.
- **`groq_chat(messages, ...)`** — freeform text, used by debate agents whose opinions are intentionally prose.
- **Determinism:** default `temperature=0`, `DEFAULT_MODEL = "z-ai/glm-5.2"` pinned (override with `CRYPTOCRAT_MODEL`). Bump the model deliberately.
- **Lazy key resolution:** `OPENROUTER_API_KEY` is read only when a call is made (`get_api_key()`), so importing an agent class does not require the key. The old per-module import-time `raise` is gone.

Structured outputs are Pydantic models in `agents/schemas.py`: `StockReviewOutput`, `SentimentOutput`, `DebateConsensus`, `LossAnalysis`. The public result classes (`StockReviewResult`, `SentimentResult`) are built *from* these validated outputs, so a malformed LLM response fails at the schema boundary instead of silently defaulting. The legacy `_parse_output` regex parsers remain as **fallbacks** when a JSON call degrades to freeform text.

The LLM client uses `httpx` + `python-dotenv` (already in `pyproject.toml`) and talks to OpenRouter; `yfinance`/`aiohttp` are optional extras — install them when using the stock layer.

### Agent eval harness (`agents/golden_cases.py`, `tests/test_agent_eval.py`)

Golden cases (frozen yfinance-style contexts + expected rating direction: bullish AAPL, bearish TSLA, neutral MSFT) guard against rating regressions in CI:

- **Plumbing tests (default, CI-safe):** mock `groq_json` to return a canned `StockReviewOutput` and assert `StockReviewAgent` maps it through to the correct `StockReviewResult` and markdown. Catches schema→result→markdown regressions across refactors — no network or API spend.
- **Live stability tests (`@pytest.mark.live`, opt-in):** call real OpenRouter (temp 0, pinned model) on the frozen contexts and assert the rating *direction* matches. This is what catches model drift. Skipped unless `CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1` and `OPENROUTER_API_KEY` are set:
  ```bash
  CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1 .venv/bin/python -m pytest tests/test_agent_eval.py -m live
  ```
  The `live` marker is registered in `pyproject.toml`.

## Stock Review (`cryptocrat/stock_review.py`)

LLM-driven equity analysis using **real yfinance fundamentals** (not simulated like the crypto agents).

**Run:**
```bash
python -m cryptocrat.stock_review                     # review all configured stocks
python -m cryptocrat.stock_review --symbol AAPL       # single stock
python -m cryptocrat.stock_review --debate            # multi-agent debate mode
python -m cryptocrat.stock_review --no-telegram       # stdout only
```

**Pipeline:**
1. `StockSourceRetriever` (`agents/stock_context.py`) fetches real data from yfinance: fundamentals (P/E, P/B, market cap, revenue, margins, growth), analyst ratings (recommendation, price targets, analyst count), price action (returns, SMA20/50, RSI, volume), financial health (ROE, debt/equity, cash, current ratio, short interest), and news headlines.
2. `StockReviewAgent` (`agents/stock_review.py`) sends context to OpenRouter → structured rating (bullish/bearish/neutral), score, thesis, primary risk, target assessment.
3. Optional `StockDebatePanel` (`agents/stock_debate.py`) — 3 agents (fundamental analyst, bear contrarian, technical analyst) debate over 2 rounds, then synthesize consensus.

**Config** (`config.yaml` → `stock_review`): `symbols` (defaults to universe stocks if empty), `debate` (enable multi-agent debate — slower, more thorough), `telegram` (post review to Telegram).

**Requires:** `OPENROUTER_API_KEY` in `.env`, plus `yfinance` installed.

## Important behaviors

- **Loss-streak cooldown**: `SignalProcessor` blocks new entries after 3 consecutive losses. Streak is computed from the `reflections` table.
- **Reflections**: Every closed position creates a reflection row with a heuristic `lesson` string. These are used for streak tracking and appear in the daily digest.
- **Backtester**: each strategy ships its own `backtest(df, ...)` — a walk-forward simulator on a DataFrame. All assume long-only and use the same ATR-stop and fee logic as the live paper engine.
- **Timeframes**: The project defaults to `4h` because that was the only timeframe with positive expectancy in initial backtests (BTC EMA 20/50). Changing timeframe or pairs should be accompanied by a backtest verification.