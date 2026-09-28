"""Mean Reversion strategy — buy oversold, sell when normalized.

Logic:
- Entry (long): RSI < 30 AND price closes below lower Bollinger Band(20,2)
- Exit: RSI > 50 OR price closes above middle Bollinger Band
- Stop loss: 1.5x ATR below entry
- Trend filter: skip if ADX > 25 (avoid strong trends)
- Cooldown: 6 bars minimum between trades

Based on Gate Research backtest: simple BB+RSI mean reversion loses to fees.
Adding ADX trend filter + cooldown + position sizing improves stability.
"""
from __future__ import annotations
import pandas as pd
import numpy as np
from typing import Optional

from cryptocrat.agents.schemas import Signal, TraderAction


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def _sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean()


def _std(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).std()


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index — measures trend strength."""
    high, low, close = df["high"], df["low"], df["close"]
    plus_dm = high.diff()
    minus_dm = -low.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    plus_di = 100 * (plus_dm.rolling(period).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(period).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di).replace(0, np.nan)) * 100
    adx = dx.rolling(period).mean()
    return adx


def compute_indicators(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0,
                       rsi_period: int = 14, atr_period: int = 14, adx_period: int = 14) -> pd.DataFrame:
    df = df.copy()
    df["sma"] = _sma(df["close"], bb_period)
    df["std"] = _std(df["close"], bb_period)
    df["bb_upper"] = df["sma"] + bb_std * df["std"]
    df["bb_lower"] = df["sma"] - bb_std * df["std"]
    df["rsi"] = _rsi(df["close"], rsi_period)
    df["atr"] = _atr(df, atr_period)
    df["adx"] = _adx(df, adx_period)
    return df


def generate_signal(
    df: pd.DataFrame,
    bb_period: int = 20, bb_std: float = 2.0,
    rsi_period: int = 14, atr_period: int = 14, adx_period: int = 14,
    atr_stop_mult: float = 1.5,
    rsi_entry: float = 30.0, rsi_exit: float = 50.0,
    adx_max: float = 25.0,
    cooldown_bars: int = 6,
    equity_usd: float = 10.0,
    risk_per_trade_pct: float = 1.0,
    has_open_long: bool = False,
    last_exit_bar_idx: Optional[int] = None,
    current_bar_idx: Optional[int] = None,
) -> Signal:
    """Generate mean reversion signal."""
    min_bars = max(bb_period, rsi_period, atr_period, adx_period) * 2 + 2
    if len(df) < min_bars:
        return Signal(reason="not_enough_bars")

    df = compute_indicators(df, bb_period, bb_std, rsi_period, atr_period, adx_period)
    last = df.iloc[-1]
    close = float(last["close"])
    rsi = float(last["rsi"])
    bb_lower = float(last["bb_lower"])
    bb_upper = float(last["bb_upper"])
    bb_mid = float(last["sma"])
    atr = float(last["atr"])
    adx = float(last["adx"])

    if any(pd.isna(v) for v in [rsi, bb_lower, atr, adx]):
        return Signal(reason="invalid_indicators")

    # Cooldown check
    if last_exit_bar_idx is not None and current_bar_idx is not None:
        if (current_bar_idx - last_exit_bar_idx) < cooldown_bars:
            return Signal(reason="cooldown")

    # ENTRY: oversold + below lower band + not in strong trend
    if not has_open_long:
        if rsi < rsi_entry and close < bb_lower and adx < adx_max:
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
                take_profit=bb_mid,  # target: revert to mean
                size_usd=round(size_usd, 2),
                reason=f"mean_rev (rsi={rsi:.1f} bb_low={bb_lower:.2f} adx={adx:.1f})",
            )

    # EXIT: normalized
    if has_open_long:
        if rsi > rsi_exit or close > bb_mid:
            return Signal(
                action=TraderAction.CLOSE,
                reason=f"mean_rev_exit (rsi={rsi:.1f} bb_mid={bb_mid:.2f})",
            )

    return Signal(reason="no_signal")


def backtest(df: pd.DataFrame, bb_period: int = 20, bb_std: float = 2.0,
             rsi_period: int = 14, atr_period: int = 14, adx_period: int = 14,
             atr_stop_mult: float = 1.5,
             rsi_entry: float = 30.0, rsi_exit: float = 50.0,
             adx_max: float = 25.0,
             cooldown_bars: int = 6,
             starting_equity: float = 10.0,
             risk_pct: float = 1.0,
             fee_bps: float = 5.0) -> dict:
    """Walk-forward backtest."""
    df = compute_indicators(df, bb_period, bb_std, rsi_period, atr_period, adx_period).copy()
    equity = starting_equity
    peak = starting_equity
    max_dd = 0.0
    in_pos = False
    entry_price = 0.0
    stop = 0.0
    size_usd = 0.0
    tp = 0.0
    trades = []
    last_exit_idx = -999
    fee = fee_bps / 10_000

    for i, row in df.iterrows():
        price = float(row["close"])
        atr_v = float(row["atr"])
        rsi_v = float(row["rsi"])
        bb_l = float(row["bb_lower"])
        bb_m = float(row["sma"])
        adx_v = float(row["adx"])
        if any(pd.isna(v) for v in [atr_v, rsi_v, bb_l, adx_v]):
            continue

        # Check stop or take-profit first
        if in_pos:
            if price <= stop or price >= tp:
                reason = "stop" if price <= stop else "tp"
                pnl = (price - entry_price) / entry_price * size_usd
                pnl -= size_usd * fee
                equity += pnl
                trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": reason})
                in_pos = False
                last_exit_idx = i
                continue

        # Entry
        if not in_pos and (i - last_exit_idx) >= cooldown_bars:
            if rsi_v < rsi_entry and price < bb_l and adx_v < adx_max:
                entry_price = price
                stop = price - atr_stop_mult * atr_v
                tp = bb_m
                risk_per_unit = price - stop
                if risk_per_unit <= 0:
                    continue
                size_usd = (equity * risk_pct / 100.0) / risk_per_unit * price
                size_usd = min(size_usd, equity)
                equity -= size_usd * fee
                in_pos = True

        # Exit: normalized
        if in_pos and (rsi_v > rsi_exit or price > bb_m):
            pnl = (price - entry_price) / entry_price * size_usd
            pnl -= size_usd * fee
            equity += pnl
            trades.append({"entry": entry_price, "exit": price, "pnl": pnl, "reason": "exit"})
            in_pos = False
            last_exit_idx = i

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
    df = hl.get_candles("BTC", "15m", 500)
    hl.close()
    print(f"Loaded {len(df)} BTC 15m bars")
    r = backtest(df, starting_equity=10.0)
    print(f"Backtest: {r['total_return_pct']:+.2f}% | {r['n_trades']} trades | WR {r['win_rate_pct']:.1f}% | DD {r['max_drawdown_pct']:.2f}%")
    sig = generate_signal(df, equity_usd=10.0, risk_per_trade_pct=1.0)
    print(f"Signal: {sig.reason}")
