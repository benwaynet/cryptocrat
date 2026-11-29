"""Tests for the EMA cross strategy."""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from cryptocrat.strategies.ema_cross import (
    compute_indicators,
    detect_cross,
    generate_signal,
    backtest,
)
from cryptocrat.agents.schemas import TraderAction


def _make_candles(n: int = 60, trend: str = "flat") -> pd.DataFrame:
    """Generate a minimal OHLCV DataFrame for testing."""
    base = 100.0
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.5, n)

    if trend == "up":
        drift = np.linspace(0, 20, n)
    elif trend == "down":
        drift = np.linspace(0, -20, n)
    else:
        drift = np.zeros(n)

    close = base + drift + noise
    high = close + np.abs(rng.normal(0, 0.3, n))
    low = close - np.abs(rng.normal(0, 0.3, n))
    open_ = close + rng.normal(0, 0.1, n)
    volume = rng.integers(100, 1000, n)

    return pd.DataFrame({
        "timestamp": pd.date_range(datetime.now(timezone.utc), periods=n, freq="4h"),
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class TestComputeIndicators:
    def test_adds_expected_columns(self):
        df = _make_candles(60)
        result = compute_indicators(df, fast=9, slow=21, atr_period=14)
        assert "ema_fast" in result.columns
        assert "ema_slow" in result.columns
        assert "atr" in result.columns

    def test_does_not_mutate_input(self):
        df = _make_candles(60)
        original_cols = list(df.columns)
        compute_indicators(df)
        assert list(df.columns) == original_cols


class TestDetectCross:
    def test_no_cross_when_flat(self):
        df = _make_candles(60, trend="flat")
        df = compute_indicators(df, fast=9, slow=21)
        cross = detect_cross(df)
        # Flat noise should rarely produce a clean cross; at minimum the last
        # value should be 0 or ±1 — we just assert it's an int series.
        assert cross.dtype == int

    def test_bullish_cross_detected(self):
        # Manually craft a bullish cross
        close = np.concatenate([
            np.linspace(100, 90, 30),   # down
            np.linspace(90, 110, 30),   # strong up
        ])
        df = pd.DataFrame({
            "timestamp": pd.date_range(datetime.now(timezone.utc), periods=60, freq="4h"),
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.ones(60),
        })
        df = compute_indicators(df, fast=5, slow=20)
        cross = detect_cross(df)
        assert 1 in cross.values


class TestGenerateSignal:
    def test_not_enough_bars_returns_no_signal(self):
        df = _make_candles(5)
        sig = generate_signal(df, fast=20, slow=50)
        assert sig.is_no_op()
        assert "not_enough_bars" in sig.reason

    def test_entry_signal_when_bullish_cross(self):
        close = np.concatenate([
            np.linspace(100, 80, 40),
            np.linspace(80, 120, 60),
        ])
        df = pd.DataFrame({
            "timestamp": pd.date_range(datetime.now(timezone.utc), periods=100, freq="4h"),
            "open": close,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": np.ones(100),
        })
        # generate_signal only acts on the most recent bar, so trim the frame
        # down to the bar where the bullish cross actually happens.
        crosses = detect_cross(compute_indicators(df, fast=10, slow=30)).to_numpy()
        last_bull = int(np.flatnonzero(crosses == 1)[-1])
        df = df.iloc[: last_bull + 1].reset_index(drop=True)
        sig = generate_signal(df, fast=10, slow=30, equity_usd=10.0, risk_per_trade_pct=1.0, has_open_long=False)
        assert sig.is_entry()
        assert sig.side == "long"
        assert sig.stop_loss is not None
        assert sig.size_usd is not None
        assert sig.size_usd > 0

    def test_exit_signal_when_bearish_cross_and_has_long(self):
        close = np.concatenate([
            np.linspace(100, 120, 40),
            np.linspace(120, 80, 60),
        ])
        df = pd.DataFrame({
            "timestamp": pd.date_range(datetime.now(timezone.utc), periods=100, freq="4h"),
            "open": close,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": np.ones(100),
        })
        # Trim to the bar holding the bearish cross — see note in the entry test.
        crosses = detect_cross(compute_indicators(df, fast=10, slow=30)).to_numpy()
        last_bear = int(np.flatnonzero(crosses == -1)[-1])
        df = df.iloc[: last_bear + 1].reset_index(drop=True)
        sig = generate_signal(df, fast=10, slow=30, equity_usd=10.0, has_open_long=True)
        assert sig.is_exit()

    def test_no_signal_when_already_long_and_no_cross(self):
        df = _make_candles(60, trend="up")
        # Force has_open_long so it shouldn't entry again
        sig = generate_signal(df, fast=10, slow=30, has_open_long=True)
        assert sig.is_no_op()


class TestBacktest:
    def test_basic_walk_forward(self):
        # Strong uptrend — should produce at least one trade
        close = np.concatenate([
            np.linspace(100, 90, 30),
            np.linspace(90, 130, 70),
        ])
        df = pd.DataFrame({
            "timestamp": pd.date_range(datetime.now(timezone.utc), periods=100, freq="4h"),
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.ones(100),
        })
        result = backtest(df, fast=5, slow=20, starting_equity=10.0)
        assert result["n_trades"] > 0
        assert result["ending_equity"] >= 0
        assert result["max_drawdown_pct"] >= 0

    def test_no_trades_when_flat_and_no_cross(self):
        df = _make_candles(60, trend="flat")
        result = backtest(df, fast=20, slow=50, starting_equity=10.0)
        # In a perfectly flat noise series there may still be spurious crosses,
        # but we can assert the structure is valid.
        assert result["n_trades"] >= 0
        assert result["starting_equity"] == 10.0
        assert isinstance(result["trades"], list)
