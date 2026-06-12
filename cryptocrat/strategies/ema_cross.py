"""EMA cross strategy — the 'hello world' of trend-following.

Logic:
- Compute fast EMA and slow EMA on close
- Long entry: fast crosses above slow
- Exit: fast crosses below slow (trend reversal)
- Stop loss: 2*ATR below entry
- Position size: risk 1% of equity on the stop distance
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional

from cryptocrat.agents.schemas import Signal, TraderAction


def _ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range — measures volatility, used for stop distance."""
    high = df["high"]
    low = df["low"]
    close = df["close"]
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def compute_indicators(df: pd.DataFrame, fast: int = 9, slow: int = 21, atr_period: int = 14) -> pd.DataFrame:
    """Add ema_fast, ema_slow, atr columns. Returns copy of df."""
    df = df.copy()
    df["ema_fast"] = _ema(df["close"], fast)
    df["ema_slow"] = _ema(df["close"], slow)
    df["atr"] = _atr(df, atr_period)
    return df


def detect_cross(df: pd.DataFrame) -> pd.Series:
    """
    Returns a series of cross signals:
     +1 = fast crossed above slow (bullish)
     -1 = fast crossed below slow (bearish)
      0 = no cross
    """
    fast = df["ema_fast"]
    slow = df["ema_slow"]
    cross = pd.Series(0, index=df.index, dtype=int)
    cross[(fast > slow) & (fast.shift() <= slow.shift())] = 1
    cross[(fast < slow) & (fast.shift() >= slow.shift())] = -1
    return cross


def generate_signal(
    df: pd.DataFrame,
    fast: int = 9,
    slow: int = 21,
    atr_period: int = 14,
    atr_stop_mult: float = 2.0,
    equity_usd: float = 10.0,
    risk_per_trade_pct: float = 1.0,
    has_open_long: bool = False,
) -> Signal:
    """
    Given a candle DataFrame (most recent row = current bar), return a Signal.
    `has_open_long`: True if we currently hold a long — affects exit logic.
    """
    if len(df) < max(slow, atr_period) + 2:
        return Signal(reason="not_enough_bars")

    df = compute_indicators(df, fast, slow, atr_period)
    cross = detect_cross(df)

    last = df.iloc[-1]
    last_cross = int(cross.iloc[-1])

    atr_val = float(last["atr"])
    close = float(last["close"])

    if pd.isna(atr_val) or atr_val <= 0:
        return Signal(reason="invalid_atr")

    # ENTRY: bullish cross
    if last_cross == 1 and not has_open_long:
        stop = close - (atr_stop_mult * atr_val)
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
            take_profit=None,  # trail with the trend
            size_usd=round(size_usd, 2),
            reason=f"ema_cross_up (fast={fast} slow={slow} atr={atr_val:.4f})",
        )

    # EXIT: bearish cross (we're long, trend reversed)
    if last_cross == -1 and has_open_long:
        return Signal(
            action=TraderAction.CLOSE,
            reason="ema_cross_down_exit",
        )

    return Signal(reason="no_signal")


def backtest(df: pd.DataFrame, fast: int = 9, slow: int = 21, atr_period: int = 14,
             atr_stop_mult: float = 2.0, starting_equity: float = 10.0,
             risk_pct: float = 1.0, fee_bps: float = 5.0) -> dict:
    """
    Walk-forward backtest on a single symbol.
    Returns {total_return_pct, n_trades, win_rate, sharpe, max_drawdown_pct, trades: [...]}.
    """
    df = compute_indicators(df, fast, slow, atr_period).copy()
    cross = detect_cross(df)
    df["cross"] = cross

    equity = starting_equity
    peak = starting_equity
    max_dd = 0.0
    in_pos = False
    entry_price = 0.0
    stop = 0.0
    size_usd = 0.0
    trades = []
    returns = []
    fee = fee_bps / 10_000  # 5 bps = 0.0005

    for i, row in df.iterrows():
        price = float(row["close"])
        atr_v = float(row["atr"])
        if pd.isna(atr_v) or atr_v <= 0:
            continue

        # Check stop first
        if in_pos and price <= stop:
            pnl = (price - entry_price) / entry_price * size_usd
            pnl -= size_usd * fee  # entry fee already paid
            equity += pnl
            trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "stop"})
            in_pos = False
            continue

        # Cross signals
        if int(row["cross"]) == 1 and not in_pos:
            entry_price = price
            stop = price - atr_stop_mult * atr_v
            risk_per_unit = price - stop
            if risk_per_unit <= 0:
                continue
            size_usd = (equity * risk_pct / 100.0) / risk_per_unit * price
            size_usd = min(size_usd, equity)  # can't risk more than we have
            equity -= size_usd * fee
            in_pos = True

        elif int(row["cross"]) == -1 and in_pos:
            pnl = (price - entry_price) / entry_price * size_usd
            pnl -= size_usd * fee
            equity += pnl
            trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "cross"})
            in_pos = False

        peak = max(peak, equity)
        dd = (peak - equity) / peak * 100
        max_dd = max(max_dd, dd)

    # Close any open position at last price
    if in_pos:
        last_price = float(df["close"].iloc[-1])
        pnl = (last_price - entry_price) / entry_price * size_usd
        pnl -= size_usd * fee
        equity += pnl
        trades.append({"entry": entry_price, "exit": last_price, "pnl": pnl, "reason": "eod"})

    total_ret = (equity / starting_equity - 1) * 100
    wins = sum(1 for t in trades if t["pnl"] > 0)
    win_rate = wins / len(trades) * 100 if trades else 0

    # Approx Sharpe: per-trade return / stdev, annualized (rough)
    if trades:
        per_trade_ret = [t["pnl"] / max(1.0, abs(t["entry"] * (t["exit"] - t["entry"]) / t["entry"])) for t in trades]
        # Simpler: pnl / equity at trade time is wrong here, just use pnl list
        pnls = [t["pnl"] for t in trades]
        if len(pnls) > 1 and (s := float(pd.Series(pnls).std())) > 0:
            sharpe = float(pd.Series(pnls).mean()) / s * (252 ** 0.5)
        else:
            sharpe = 0.0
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
        "trades": trades[-5:],  # last 5 for inspection
    }


if __name__ == "__main__":
    from cryptocrat.data.hyperliquid import HyperliquidClient
    hl = HyperliquidClient("https://api.hyperliquid-testnet.xyz")
    df = hl.get_candles("BTC", "15m", 500)
    hl.close()
    print(f"Loaded {len(df)} BTC 15m bars")
    print(f"Range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    print()

    sig = generate_signal(df, equity_usd=10.0, risk_per_trade_pct=1.0)
    print(f"=== Latest signal ===")
    print(f"  side:      {sig.side}")
    print(f"  entry:     {sig.entry_price}")
    print(f"  stop:      {sig.stop_loss}")
    print(f"  size_usd:  {sig.size_usd}")
    print(f"  reason:    {sig.reason}")
    print()

    print(f"=== Backtest (BTC 15m, last 500 bars) ===")
    result = backtest(df, starting_equity=10.0)
    for k, v in result.items():
        if k != "trades":
            print(f"  {k}: {v}")
    print(f"  last trades: {result['trades']}")
