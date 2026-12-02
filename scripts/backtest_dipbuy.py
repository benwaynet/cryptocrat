#!/usr/bin/env python
"""Dip-buy / mean-reversion parameter sweep, saved so strategy claims are auditable.

Rule under test (daily bars, auto-adjusted close):
  entry   close <= rolling-20-day-high * (1 - dip)  AND  RSI(14) < rsi_in
  exits   profit target (limit), stop (stop order), RSI(14) > rsi_out, or max_hold bars
  one position per symbol at a time; re-entry blocked while in a trade

Output: backtests/<date>-dipbuy-daily.json. Nothing here touches the paper
loop, state.db, or any broker. Read-only w.r.t. live state.

Usage:
  python scripts/backtest_dipbuy.py                 # default sweep
  python scripts/backtest_dipbuy.py --tp 0.03 --stop 0.02
"""

import argparse
import json
import math
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

DEFAULT_SYMBOLS = {
    "SPY": [0.02, 0.03],
    "VTI": [0.02, 0.03],
    "QQQ": [0.02, 0.03],
    "AAPL": [0.04, 0.05],
    "MSFT": [0.04, 0.05],
    "GOOGL": [0.04, 0.05],
    "NVDA": [0.04, 0.05],
    "BTC-USD": [0.03, 0.05],
    "ETH-USD": [0.03, 0.05],
}


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + up / down)


def backtest_symbol(sym, dip, tp, stop, rsi_in, rsi_out, max_hold, period):
    df = yf.Ticker(sym).history(period=period, interval="1d", auto_adjust=True).dropna()
    if len(df) < 250:
        return {"symbol": sym, "error": f"insufficient history ({len(df)} bars)"}
    close = df["Close"]
    high20 = close.rolling(20).max()
    r = rsi(close)

    trades, i, n = [], 20, len(close)
    while i < n - 1:
        if close.iloc[i] <= high20.iloc[i] * (1 - dip) and r.iloc[i] < rsi_in:
            entry = close.iloc[i]
            exit_px, why, held = None, None, 0
            for j in range(i + 1, min(i + 1 + max_hold, n)):
                px, held = close.iloc[j], j - i
                if px <= entry * (1 - stop):
                    exit_px, why = px, "stop"
                    break
                if px >= entry * (1 + tp):
                    exit_px, why = px, "target"
                    break
                if r.iloc[j] > rsi_out:
                    exit_px, why = px, "rsi"
                    break
            if exit_px is None:
                exit_px, why = close.iloc[min(i + max_hold, n - 1)], "time"
            trades.append({"entry_date": str(close.index[i].date()),
                           "entry": round(float(entry), 4),
                           "ret_pct": round(float(exit_px / entry - 1) * 100, 2),
                           "exit": why, "bars_held": int(held)})
            i += 1 + max_hold
        else:
            i += 1

    if not trades:
        return {"symbol": sym, "dip_pct": round(dip * 100, 1), "trades": 0}

    rets = [t["ret_pct"] for t in trades]
    wins = sum(1 for x in rets if x > 0)
    return {
        "symbol": sym, "dip_pct": round(dip * 100, 1),
        "bars": len(df),
        "window": f"{close.index[0].date()}..{close.index[-1].date()}",
        "trades": len(trades),
        "win_rate_pct": round(100 * wins / len(rets), 1),
        "avg_ret_pct": round(float(np.mean(rets)), 2),
        "median_ret_pct": round(float(np.median(rets)), 2),
        "avg_bars_held": round(float(np.mean([t["bars_held"] for t in trades])), 1),
        "exits": {k: sum(1 for t in trades if t["exit"] == k)
                  for k in ("target", "stop", "rsi", "time")},
        "breakeven_win_rate_pct": round(100 * stop / (stop + tp), 1),
        "edge": "win_rate - breakeven",
        "edge_pct": round(100 * wins / len(rets) - 100 * stop / (stop + tp), 1),
        "trade_log": trades,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=float, default=0.03)
    ap.add_argument("--stop", type=float, default=0.02)
    ap.add_argument("--rsi-in", type=float, default=35.0)
    ap.add_argument("--rsi-out", type=float, default=60.0)
    ap.add_argument("--max-hold", type=int, default=10)
    ap.add_argument("--period", default="3y")
    ap.add_argument("--out-dir", default="backtests")
    ap.add_argument("--tag", default="", help="suffix for the output filename")
    ap.add_argument("--symbols", default="", help="comma-separated; overrides the default universe")
    ap.add_argument("--dip", type=float, default=0.0, help="force one dip threshold for every symbol")
    args = ap.parse_args()

    results = []
    universe = DEFAULT_SYMBOLS
    if args.symbols:
        universe = {s.strip().upper(): [args.dip or 0.03] for s in args.symbols.split(",") if s.strip()}
    for sym, dips in universe.items():
        for dip in dips:
            r = backtest_symbol(sym, dip, args.tp, args.stop,
                                args.rsi_in, args.rsi_out, args.max_hold, args.period)
            results.append(r)
            if "trades" in r and r.get("trades"):
                print(f"{sym:8s} dip>{dip:.0%} n={r['trades']:3d} win={r['win_rate_pct']:5.1f}% "
                      f"be={r['breakeven_win_rate_pct']:.1f}% avg={r['avg_ret_pct']:+.2f}% "
                      f"edge={r['edge_pct']:+.1f}pt")
            else:
                print(f"{sym:8s} dip>{dip:.0%} no trades/error: {r.get('error', '')}")

    out = {
        "generated": date.today().isoformat(),
        "rules": {
            "entry": f"close <= 20d-high*(1-dip) and RSI14 < {args.rsi_in}",
            "take_profit_pct": args.tp * 100, "stop_pct": args.stop * 100,
            "rsi_exit": args.rsi_out, "max_hold_bars": args.max_hold,
            "period": args.period, "prices": "yfinance daily, auto-adjusted",
        },
        "caveats": [
            f"Single {args.period} window; a trending/bull regime flatters mean reversion.",
            "Per-symbol trade counts are small (n<20 for most); treat rankings as indicative, not established.",
            "No slippage, no commission, no borrow/financing modelled.",
            "breakeven_win_rate_pct is stop/(stop+tp) -- the win rate needed just to break even.",
        ],
        "results": results,
    }
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{args.tag}" if args.tag else ""
    path = outdir / f"{date.today().isoformat()}-dipbuy-daily{suffix}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()