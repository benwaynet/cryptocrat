# cryptocrat

**Learn crypto trading the honest way.** Start with $10, double it, see what happens.

## What this is

A small, auditable Python trading system you actually understand. It runs:
- **Paper trades** on Hyperliquid testnet (no real money) by default
- **EMA cross trend-following** on BTC 4h (the one combo with positive expectancy from our backtest)
- **Daily Telegram digest** at 8am with PnL, open positions, and recent trades
- **Hard risk limits** (max drawdown, daily loss, position size, trade count) that auto-halt when tripped

## Why not the bigger bots?

Studied: [freqtrade](https://github.com/freqtrade/freqtrade) (51k stars), [NostalgiaForInfinity](https://github.com/iterativv/NostalgiaForInfinity) (3.3k stars), [go-trader](https://github.com/richkuo/go-trader), [vectorbt](https://github.com/polakowo/vectorbt), [hummingbot](https://github.com/hummingbot/hummingbot). All serious, all useful references. We built our own because:
- We learn more from writing it
- Every line is auditable
- 1,500 lines beats 30,000 when you're learning
- We can pivot fast

## Day 1 findings (real data)

Backtested EMA cross (9/21) on 500 15m bars:
| Symbol | Trades | Win% | Return | Max DD | Sharpe |
|--------|--------|------|--------|--------|--------|
| BTC    | 11     | 0%   | -7.0%  | 7.0%   | -18.4  |
| ETH    | 9      | 11%  | -5.3%  | 5.3%   | -16.1  |
| SOL    | 13     | 0%   | -6.6%  | 6.6%   | -25.3  |

**Default EMA cross is a trap.** Sweep revealed EMA(20,50) on **BTC 4h** is the one positive combo: +3.15%, max DD 1.01%, sharpe +7.90. That's what we shipped.

## Project layout

```
cryptocrat/
├── cryptocrat/
│   ├── main.py            # main loop, wires everything together
│   ├── digest.py          # daily Telegram digest (cron-driven)
│   ├── data/
│   │   ├── hyperliquid.py # public HL API client (candles, funding, OI)
│   │   └── state.py       # SQLite state (positions, trades, PnL, kill switch)
│   ├── strategies/
│   │   └── ema_cross.py   # trend-following strategy + backtester
│   ├── risk/
│   │   └── manager.py     # kill switches, position caps, daily limits
│   ├── notify/
│   │   └── telegram.py    # Telegram bot adapter
│   └── utils/
│       └── config.py      # YAML + .env config loader
├── config.yaml
├── .env.example
├── state.db               # created on first run
├── logs/
└── README.md
```

## Quick start

```bash
cd ~/projects/cryptocrat
source .venv/bin/activate

# Smoke test (one tick, no real money)
python -m cryptocrat.main --once

# Run continuously (every 15 minutes)
python -m cryptocrat.main --interval 900

# Generate digest manually
python -m cryptocrat.digest

# Re-run a backtest
python -c "from cryptocrat.strategies.ema_cross import backtest; from cryptocrat.data.hyperliquid import HyperliquidClient; hl=HyperliquidClient(); df=hl.get_candles('BTC','4h',500); hl.close(); print(backtest(df, fast=20, slow=50))"
```

## Going live (when ready)

1. Get a Hyperliquid account + generate an API key (read-only is enough to start; trading needs write)
2. Copy `.env.example` → `.env`, fill in `HYPERLIQUID_*` + `TELEGRAM_*`
3. Set `mode: live` in `config.yaml`
4. Fund with **$10 only** (you said you wanted to start there)
5. Watch the daily digest for 1 week; if paper and live diverge, stop

## Safety rails (baked in)

| Rail | Default | What happens when tripped |
|------|---------|---------------------------|
| Max open positions | 2 | New entries blocked |
| Max position size | $5 | Larger orders capped |
| Max leverage | 3x | Pre-trade check |
| Daily loss limit | 5% | New entries blocked |
| Max drawdown | 15% | **Kill switch + Telegram alert** |
| Max trades/day | 6 | New entries blocked |

## What's NOT here yet

- Funding rate arb (week 2, after EMA is solid)
- Short positions (HL supports them; we start long-only to keep learning curve shallow)
- Real HL order placement (we're paper-trading for now)
- Web dashboard (we use Telegram + SQLite; add when needed)
- Multi-strategy portfolio (current = 1 strategy; add after this one works)

## License

MIT. Build your own.
