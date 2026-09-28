# Cryptocrat — Project Documentation

> **Path:** `/home/benwa/projects/cryptocrat`  
> **Status:** Active (running since Jun 17)  
> **Mode:** Paper trading (no real money)  
> **Version:** 0.3 (multi-strategy + failover data sources)

---

## 1. Running Processes & Services

| Component | Details |
|-----------|---------|
| **Main Trading Loop** | PID `74450` — `.venv/bin/python -m cryptocrat.main --interval 900` |
| **Systemd Service** | `cryptocrat.service` (user-level, enabled, auto-restarts) |
| **Tick Interval** | Every **900 seconds** (15 minutes) |
| **Uptime** | 3+ days (started Jun 17 12:21 EDT) |
| **Memory** | ~71 MB (peak: 122 MB) |

**Systemd unit:** `~/.config/systemd/user/cryptocrat.service`
- `Restart=always`, `RestartSec=10`
- Logs appended to `/home/benwa/projects/cryptocrat/logs/cryptocrat.log`

---

## 2. Architecture Overview

```
+--------------------+
| systemd / cron     |
| (service, digest)  |
+--------+-----------+
         |
+--------v--------------------------------+
| cryptocrat.main.py                     |
| (main loop, ticks every 15min)         |
+--------+---------------+---------------+
         |               |
+--------v-----+  +------v---------+  +----v-----------------+
| Strategy     |  | Risk Manager   |  | Data Failover      |
| Dispatch     |<-| (hard rails)   |<-| HL -> Kraken       |
| (EMA, MR)    |  |                |  |      -> Binance    |
+------+-------+  +------+---------+  +------+---------------+
       |                |                  |
       +--------v-------+------------------+
                |
    +-----------v------------+
    |   Execution Engine     |
    |  (Paper / Live stub)   |
    +-----------+------------+
                |
        +-------+-------+
        |               |
    +---v---+      +----v-----+
    | SQLite |      | Telegram |
    |state.db|      | Notifier |
    +--------+      +----------+
```

### Core Modules

| Module | Path | Purpose |
|--------|------|---------|
| `main.py` | `cryptocrat/main.py` | Main loop, strategy dispatch, signal flow orchestration |
| `digest.py` | `cryptocrat/digest.py` | Daily digest builder, runs standalone as cron job |
| `state.py` | `cryptocrat/data/state.py` | SQLite persistence (positions, trades, reflections, kill switch) |
| `failover.py` | `cryptocrat/data/failover.py` | Multi-exchange fallback (HL → Kraken → Binance) |
| `manager.py` | `cryptocrat/risk/manager.py` | Hard risk rails and kill switch logic |
| `engine.py` | `cryptocrat/execution/engine.py` | `PaperExecution` (default) and `LiveExecution` stub |
| `telegram.py` | `cryptocrat/notify/telegram.py` | Telegram notifier with async/sync wrappers |
| `signal_processor.py` | `cryptocrat/utils/signal_processor.py` | Adds rating + enforces loss-streak cooldown |

---

## 3. Database (`state.db`)

SQLite with WAL mode enabled. File permissions are locked to `chmod 600`.

| Table | Purpose | Rows |
|-------|---------|------|
| `positions` | Open / closed trade records | 1 |
| `trades` | Every open, close, and stop action | 2 |
| `reflections` | Auto-generated lessons on every close | 1 |
| `kill_switch_events` | Audit log of emergency stops | 0 |
| `daily_pnl` | Daily summaries (populated by digest) | 0 |
| `state_kv` | Key-value store (e.g. `kill_switch`) | 0 |

### Schema Highlights
- `positions.status` ∈ {`open`, `closed`, `stopped`}
- `trades.action` ∈ {`open`, `close`, `stop`}
- Foreign key from `reflections.pos_id` → `positions.id`
- Indexes on `positions(status)`, `positions(strategy)`, `trades(ts)`, `reflections(pos_id)`, `reflections(ts)`

### Current Activity Snapshot
- **1 position** closed (EMA cross BTC long, Jun 15 → Jun 17)
- **PnL:** –$0.094 (–1.89%) — stop loss hit
- **Reflection:** *"Stop was too tight or volatility spiked. Consider widening ATR multiplier if this repeats."*

---

## 4. Strategies

| Strategy | Status | Pair | TF | Config Key |
|----------|--------|------|----|------------|
| **EMA Cross** | ✅ Enabled | BTC | 4h | `strategies.ema_cross` |
| **Mean Reversion** | ✅ Enabled | ETH | 4h | `strategies.mean_reversion` |
| **Donchian Breakout** | ⏸️ Disabled | BTC | 4h | `strategies.donchian_breakout` |
| **Funding Arb** | ⏸️ Disabled | — | — | `strategies.funding_arb` |

### EMA Cross Parameters (`config.yaml`)
- `fast_ema: 20`, `slow_ema: 50`, `timeframe: 4h`
- `atr_stop_mult: 2.0`, `risk_per_trade_pct: 1.0`
- **Note:** Default EMA(9,21) on 15m was a textbook trap (-7% in backtest). Slower EMAs + higher TF were the only profitable combo.

### Mean Reversion Parameters
- Bollinger Bands(20, 2σ) + RSI(14) + ADX(14) trend filter
- Entry: RSI < 30 AND price < lower BB AND ADX < 25
- Exit: RSI > 50 OR price > middle BB
- `cooldown_bars: 6`, `atr_stop_mult: 1.5`

---

## 5. Risk Rails (Hard Limits)

These are enforced in `risk/manager.py` on every tick. The order matters.

| # | Check | Trigger | Response |
|---|-------|---------|----------|
| 1 | Kill switch active | Manual or drawdown trip | Halt everything |
| 2 | Max drawdown | ≥ 15% | **Auto-trip kill switch + Telegram** |
| 3 | Max open positions | ≥ 2 | Block new entries |
| 4 | Max trades / day | ≥ 6 | Block new entries |
| 5 | Daily loss limit | ≤ –5% equity | Block new entries |
| 6 | Position size cap | > $5.00 | Reduce to $5 |
| 7 | Insufficient equity | <$0.10 | Block trade |
| 8 | Loss streak | 3 consecutive losses | Cooldown block |

- **Starting equity:** $10.00
- **Max leverage:** 3×
- **Kill switch reset:** Manual only via `set_kill_switch(False)`

---

## 6. Scheduled Tasks / Cron Jobs

Two Hermes-managed cron jobs handle reporting and uptime:

| Job | Schedule | Purpose | Delivery |
|-----|----------|---------|----------|
| **Cryptocrat Daily Digest** | `0 8 * * *` (8 AM ET) | Equity, PnL, open positions, recent trades, reflections | Telegram |
| **Cryptocrat Health Check** | `0 9 * * *` (9 AM ET) | Systemd status check; auto-restarts if down | Telegram |

### Health Check Script
`~/.hermes/scripts/cryptocrat-health-check.sh`
```bash
#!/bin/bash
if systemctl --user is-active --quiet cryptocrat.service; then
    echo "✅ cryptocrat healthy (PID: ...)"
else
    systemctl --user restart cryptocrat.service
    # reports restart result
fi
```

### Daily Digest Script
`cryptocrat/digest.py`
- Reads `state.db` for equity, trades, positions, reflections
- Builds Markdown summary and posts via `Notifier.send_sync()`

---

## 7. Monitoring & Alerting

| Channel | Triggers |
|---------|----------|
| **Telegram** | Entry/exit trades, stop hits, errors, kill switch trip, daily digest, startup/shutdown |
| **Log file** | `logs/cryptocrat.log` (stdout + stderr captured by systemd) |
| **Health check** | Daily systemd status check + auto-restart on failure |
| **Kill switch** | Drawdown breach or manual trip; halts all entries until operator clears |

---

## 8. Data Sources (Failover)

Priority cascade built into `FailoverClient`:

1. **Hyperliquid testnet** — primary (candles, mids, funding, OI, meta)
2. **Kraken** — backup candles/mids
3. **Binance futures** — fallback candles/mids

Behavior:
- If a lower-priority source succeeds while primary is down, the system stays on backup.
- Continues probing Hyperliquid; auto-recovers when primary returns.
- `client.active_source` tracks which source is feeding data.

---

## 9. Key Operations Cheat Sheet

### Run & Test
```bash
cd ~/projects/cryptocrat
source .venv/bin/activate

# Smoke test — one tick, no real money
python -m cryptocrat.main --once

# Run continuously (also what systemd does)
python -m cryptocrat.main --interval 900

# Force a daily digest
python -m cryptocrat.digest

# Run tests
pytest
```

### Systemd Management
```bash
# Check status
systemctl --user status cryptocrat.service

# Restart / stop / start
systemctl --user restart cryptocrat.service
systemctl --user stop cryptocrat.service
systemctl --user start cryptocrat.service

# View logs
journalctl --user -u cryptocrat.service -f

# Tail application log
tail -f ~/projects/cryptocrat/logs/cryptocrat.log
```

### Inline Inspection (Python one-liners)
```bash
# Check current equity
python -c "from cryptocrat.data.state import StateDB; print(StateDB('state.db').get_equity())"

# List open positions
python -c "from cryptocrat.data.state import StateDB; print(StateDB('state.db').get_open_positions())"

# View recent trades
python -c "from cryptocrat.data.state import StateDB; [print(t) for t in StateDB('state.db').get_recent_trades(10)]"

# Clear kill switch after manual fix
python -c "from cryptocrat.data.state import StateDB; StateDB('state.db').set_kill_switch(False)"

# Re-run EMA backtest on fresh data
python -c "from cryptocrat.strategies.ema_cross import backtest; from cryptocrat.data.hyperliquid import HyperliquidClient; hl=HyperliquidClient(); df=hl.get_candles('BTC','4h',500); hl.close(); print(backtest(df, fast=20, slow=50))"
```

---

## 10. Configuration

| File | Role |
|------|------|
| `config.yaml` | Safe to commit. Holds pairs, timeframes, strategy params, risk rails, Telegram toggle. |
| `.env` | **Git-ignored.** Secrets: `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`, `HYPERLIQUID_SECRET_KEY`, `HYPERLIQUID_ACCOUNT_ADDRESS`. |
| `.env.example` | Template showing required keys. |

**Critical `config.yaml` knobs:**
- `mode: paper` ← flip to `live` **only** after 1+ week of clean paper runs
- `strategies.*.enabled` ← toggle strategies individually
- `risk.*` ← hard rails (never change at runtime)
- `telegram.enabled` ← master switch for notifications

---

## 11. Project Stats (as of last inspection)

| Metric | Value |
|--------|-------|
| Equity | $10.00 (baseline, one small loss offset) |
| Open Positions | 0 |
| Total Trades | 1 (closed) |
| Win Rate | 0% |
| Kill Switch | Inactive |
| Data Source | Hyperliquid testnet (primary) |
| Last Trade | Jun 17 — BTC long, stop hit, –$0.09 |

---

## 12. Development Roadmap (Phase Plan)

| Version | Status | Deliverables |
|---------|--------|--------------|
| **v0.1** | ✅ | Data layer, EMA cross, paper mode, risk rails, daily digest |
| **v0.1.5** | ✅ | `Signal` schema, `SignalProcessor`, loss-streak guard, SQLite reflections |
| **v0.2** | ✅ | Multi-strategy dispatch (EMA + Mean Reversion + Donchian stub) |
| **v0.3** | ✅ | Multi-source failover (HL → Kraken → Binance) |
| **v0.4** | ⏳ | Funding rate arb strategy, short positions, multi-symbol portfolio |
| **v1.0** | ⏳ | Walk-forward validation, parameter sweep tooling, live with $10 |
| **v2.0** | ⏳ | Decision point: keep learning, or scale after doubling to $20 |

---

## 13. References

- `CLAUDE.md` — Developer guide with architecture notes and inline backtest commands.
- `references/lessons-and-pitfalls.md` — Durable patterns and mistakes captured from real sessions.
- `references/data-source-failover.md` — Deep dive into failover adapter design.
- `references/tradingagents-port.md` — Port/context notes for external agent integrations.

---

*Document generated: 2026-06-20*  
*Service PID: 74450 | Uptime: 3 days | Paper mode active*
