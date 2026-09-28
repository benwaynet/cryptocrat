# Cryptocrat Operations Manual

> Path: `/home/benwa/projects/cryptocrat`  
> Mode: paper  
> Last updated: 2026-06-30

This document describes the four processes required to keep Cryptocrat running.

---

## 1. Main Trading Loop (`cryptocrat.service`)

**What it does:** The live trading engine. Fetches market data every 15 minutes, runs enabled strategies, evaluates signals through risk rails, executes trades in paper mode, and logs everything to SQLite + Telegram.

**Run command:**
```bash
cd /home/benwa/projects/cryptocrat
.venv/bin/python -m cryptocrat.main --interval 900
```

**Systemd unit:** `~/.config/systemd/user/cryptocrat.service`

| Attribute | Value |
|---|---|
| Type | simple |
| Restart | always, 10 sec delay |
| Working directory | `/home/benwa/projects/cryptocrat` |
| Logs | `logs/cryptocrat.log` |
| Tick interval | 900 seconds (15 minutes) |

**Management:**
```bash
systemctl --user status cryptocrat.service
systemctl --user start cryptocrat.service
systemctl --user stop cryptocrat.service
systemctl --user restart cryptocrat.service
journalctl --user -u cryptocrat.service -f
```

**Smoke test (one tick, no persistence beyond the tick):**
```bash
cd /home/benwa/projects/cryptocrat
.venv/bin/python -m cryptocrat.main --once
```

---

## 2. Daily Digest (`Cryptocrat Daily Digest` cron job)

**What it does:** Builds a Markdown summary of equity, open positions, recent trades, reflections, and optionally an LLM loss analysis, then posts it to Telegram.

**Schedule:** `0 8 * * *` (8:00 AM America/Detroit)

**Run manually:**
```bash
cd /home/benwa/projects/cryptocrat
bash -c 'source .venv/bin/activate && python -m cryptocrat.digest'
```

**With loss analysis:**
```bash
cd /home/benwa/projects/cryptocrat
bash -c 'source .venv/bin/activate && python -m cryptocrat.digest --analyze-losses'
```

**Managed by:** Hermes cron job `13fa6bca7b3c`

---

## 3. Health Check (`Cryptocrat Health Check` cron job)

**What it does:** Verifies the trading loop systemd unit is active. If it is down, attempts `systemctl --user restart cryptocrat.service` and reports the result to Telegram.

**Schedule:** `0 9 * * *` (9:00 AM America/Detroit)

**Script:** `~/.hermes/scripts/cryptocrat-health-check.sh`

**Managed by:** Hermes cron job `2e2fbcbb9b53`

---

## 4. Stock Review (`Cryptocrat Stock Review` cron job)

**What it does:** Fetches fundamentals from Yahoo Finance, runs the LLM stock review agent (and optional multi-agent debate), formats a Markdown review, and posts it to Telegram.

**Schedule:** `0 8 * * *` (8:00 AM America/Detroit)

**Run manually:**
```bash
cd /home/benwa/projects/cryptocrat
bash -c 'source .venv/bin/activate && python -m cryptocrat.stock_review'
```

**Single symbol + debate:**
```bash
cd /home/benwa/projects/cryptocrat
bash -c 'source .venv/bin/activate && python -m cryptocrat.stock_review --symbol TSLA --debate'
```

**Managed by:** Hermes cron job `1a18f407c556`

---

## Dependency: yfinance

The stock review and any stock trading require `yfinance` inside the project venv:

```bash
cd /home/benwa/projects/cryptocrat
uv pip install --python .venv/bin/python yfinance
```

---

## Quick Status Check

```bash
# Trading loop
systemctl --user is-active cryptocrat.service

# All cron jobs
cronjob action=list

# Tail logs
tail -f /home/benwa/projects/cryptocrat/logs/cryptocrat.log
```
