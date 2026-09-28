"""Donchian Breakout strategy — buy when price breaks above N-period high.

Logic:
- Entry (long): Price closes above highest high of last N bars
- Exit: Price closes below lowest low of last N bars (or ATR trailing stop)
- Trend filter: only take breakouts in direction of 50 EMA vs 200 EMA
- Stop loss: 1.5x ATR below entry
- Position size: risk 1% of equity

Inspired by the Turtle Trading system. Simple, mechanical, trend-following.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional

from cryptocrat.agents.schemas import Signal, TraderAction


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_indicators(df: pd.DataFrame, channel_period: int = 20,
                       ema_fast: int = 50, ema_slow: int = 200,
                       atr_period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["donchian_upper"] = df["high"].rolling(channel_period).max()
    df["donchian_lower"] = df["low"].rolling(channel_period).min()
    df["ema_fast"] = _ema(df["close"], ema_fast)
    df["ema_slow"] = _ema(df["close"], ema_slow)
    df["atr"] = _atr(df, atr_period)
    return df


def generate_signal(
    df: pd.DataFrame,
    channel_period: int = 20,
    ema_fast: int = 50, ema_slow: int = 200,
    atr_period: int = 14, atr_stop_mult: float = 1.5,
    equity_usd: float = 10.0,
    risk_per_trade_pct: float = 1.0,
    has_open_long: bool = False,
) -> Signal:
    min_bars = max(channel_period, ema_fast, ema_slow, atr_period) + 2
    if len(df) < min_bars:
        return Signal(reason="not_enough_bars")

    df = compute_indicators(df, channel_period, ema_fast, ema_slow, atr_period)
    last = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(last["close"])
    prev_close = float(prev["close"])
    atr = float(last["atr"])
    donchian_upper = float(last["donchian_upper"])
    donchian_lower = float(last["donchian_lower"])
    ema_f = float(last["ema_fast"])
    ema_s = float(last["ema_slow"])

    if any(pd.isna(v) for v in [atr, donchian_upper, ema_f, ema_s]):
        return Signal(reason="invalid_indicators")

    # Trend filter: only trade in direction of EMA
    trend_bullish = ema_f > ema_s

    # ENTRY: breakout above upper channel in bullish trend
    if not has_open_long and trend_bullish:
        if prev_close <= donchian_upper and close > donchian_upper:
            stop = close - (atr_stop_mult * atr)
            risk_per_unit = close - stop
            if risk_per_unit <= 0:
                return Signal(reason="invalid_risk_distance")
            risk_budget = equity_usd * (risk_per_trade_pct / 100.0)
            size_usd = risk_budget / risk_per_unit * close
            return Signal(
                action=TraderAction.OPEN_LONG,
                side="long",
                entry_price=close,
                stop_loss=stop,
                take_profit=None,
                size_usd=round(size_usd, 2),
                reason=f"donchian_breakout (ch={channel_period} atr={atr:.4f})",
            )

    # EXIT: close below lower channel or trend turns bearish
    if has_open_long:
        if prev_close >= donchian_lower and close < donchian_lower:
            return Signal(action=TraderAction.CLOSE, reason="donchian_breakdown")
        if not trend_bullish:
            return Signal(action=TraderAction.CLOSE, reason="trend_reversed")

    return Signal(reason="no_signal")


def backtest(df: pd.DataFrame, channel_period: int = 20,
             ema_fast: int = 50, ema_slow: int = 200,
             atr_period: int = 14, atr_stop_mult: float = 1.5,
             starting_equity: float = 10.0,
             risk_pct: float = 1.0,
             fee_bps: float = 5.0) -> dict:
    df = compute_indicators(df, channel_period, ema_fast, ema_slow, atr_period).copy()
    equity = starting_equity
    peak = starting_equity
    max_dd = 0.0
    in_pos = False
    entry_price = 0.0
    stop = 0.0
    size_usd = 0.0
    trades = []
    fee = fee_bps / 10_000

    for i, row in df.iterrows():
        price = float(row["close"])
        atr_v = float(row["atr"])
        du = float(row["donchian_upper"])
        dl = float(row["donchian_lower"])
        ema_f = float(row["ema_fast"])
        ema_s = float(row["ema_slow"])
        if any(pd.isna(v) for v in [atr_v, du, dl, ema_f, ema_s]):
            continue

        # Check stop
        if in_pos and price <= stop:
            pnl = (price - entry_price) / entry_price * size_usd
            pnl -= size_usd * fee
            equity += pnl
            trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "stop"})
            in_pos = False
            continue

        prev_price = float(df["close"].shift().loc[i])
        trend_bullish = ema_f > ema_s

        # Entry
        if not in_pos and trend_bullish and prev_price <= du and price > du:
            entry_price = price
            stop = price - atr_stop_mult * atr_v
            risk_per_unit = price - stop
            if risk_per_unit <= 0:
                continue
            size_usd = (equity * risk_pct / 100.0) / risk_per_unit * price
            size_usd = min(size_usd, equity)
            equity -= size_usd * fee
            in_pos = True

        # Exit
        if in_pos:
            if prev_price >= dl and price < dl:
                pnl = (price - entry_price) / entry_price * size_usd
                pnl -= size_usd * fee
                equity += pnl
                trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "breakdown"})
                in_pos = False
            elif not trend_bullish:
                pnl = (price - entry_price) / entry_price * size_usd
                pnl -= size_usd * fee
                equity += pnl
                trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "trend_rev"})
                in_pos = False

        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100
        max_dd = max(max_dd, dd)

    if in_pos:
        last_price = float(df["close"].iloc[-1])
        pnl = (last_price - entry_price) / entry_price * size_usd
        pnl -= size_usd * fee
        equity += pnl
        trades.append({"entry": entry_price, "exit": last_price, "pnl": pnl, "reason": "eod"})

    total_ret = (equity / starting_equity - 1) * 100
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = wins / len(trades) * 100 if trades else 0
    pnls = [t["pnl"] for t in trades]
    if len(pnls) > 1 and (s := float(pd.Series(pnls).std())) > 0:
        sharpe = float(pd.Series(pnls).mean()) / s * (252 ** 0.5)
    else:
        sharpe = 0.0

    return {
        "starting_equity": starting_equity,
        "ending_equity": round(equity, 4),
        "total_return_pct": round(total_ret, 2),
        "n_trades": len(trades),
        "win_rate_pct": round(win_rate, 1),
        "sharpe": round(sharpe, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "trades": trades[-5:],
    }


if __name__ == "__main__":
    from cryptocrat.data.hyperliquid import HyperliquidClient
    hl = HyperliquidClient("https://api.hyperliquid-testnet.xyz")
    df = hl.get_candles("BTC", "4h", 500)
    hl.close()
    print(f"Loaded {len(df)} BTC 4h bars")
    r = backtest(df, starting_equity=10.0)
    print(f"Backtest: {r['total_return_pct']:+.2f}% | {r['n_trades']} trades | WR {r['win_rate_pct']:.1f}% | DD {r['max_drawdown_pct']:.2f}%")
