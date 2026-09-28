"""Financial Modeling Prep data adapter — stock OHLCV failover for Yahoo Finance.

FMP provides native 4h candles for US equities. Free tier: 250 req/day.
At ~96 calls/day (3 stocks × 2 strategies × ~16 ticks/day), this is safe.

This client mirrors the HyperliquidClient interface so it slots into
FailoverClient without friction. If FMP_API_KEY is not set, the client
degrades gracefully (ping returns False, get_candles raises).

API docs: https://site.financialmodelingprep.com/developer/docs
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

import httpx
import pandas as pd

log = logging.getLogger(__name__)

# FMP interval mapping: our internal → FMP endpoint path segment
_FMP_INTERVAL_MAP: dict[str, str] = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1hour",
    "4h": "4hour",
    "1d": "1day",
}

_FMP_SUPPORTED_INTERVALS = set(_FMP_INTERVAL_MAP.keys())


class FMPClientError(Exception):
    """Non-retryable FMP error (bad key, bad symbol, etc.)."""


class FMPClient:
    """Fetch OHLCV candles from Financial Modeling Prep.

    Parameters
    ----------
    api_key: str | None
        FMP API key from https://site.financialmodelingprep.com/developer.
        If None or empty, the client is a no-op (ping returns False).
    timeout: float
        HTTP timeout seconds.
    retries: int
        Number of retry attempts on transient failures (5xx, timeouts only).
    backoff_factor: float
        Backoff multiplier between retries.
    """

    BASE_URL = "https://financialmodelingprep.com/api/v3"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 15.0,
        retries: int = 2,
        backoff_factor: float = 1.0,
    ) -> None:
        self.api_key = api_key or os.getenv("FMP_API_KEY", "")
        self.timeout = timeout
        self.retries = retries
        self.backoff_factor = backoff_factor
        self._configured = bool(self.api_key)

        if not self._configured:
            log.debug("FMPClient: no API key set — stock failover disabled")

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _get(self, endpoint: str, params: dict[str, str] | None = None) -> Any:
        """GET request with smart retries. Returns parsed JSON.

        Only retries on 5xx and network errors — 4xx (bad key, not found)
        fail immediately to avoid wasting quota.
        """
        import json

        params = params or {}
        params["apikey"] = self.api_key

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.retries + 1):
            try:
                resp = httpx.get(
                    f"{self.BASE_URL}/{endpoint}",
                    params=params,
                    timeout=self.timeout,
                    headers={"User-Agent": "cryptocrat/0.1"},
                )
                # 4xx = don't retry (bad key, bad symbol, etc.)
                if 400 <= resp.status_code < 500:
                    data = resp.json()
                    msg = data.get("Error Message", f"HTTP {resp.status_code}")
                    raise FMPClientError(f"FMP {resp.status_code}: {msg}")
                resp.raise_for_status()
                data = resp.json()
                # FMP returns error messages as dicts with "Error Message" key
                if isinstance(data, dict) and "Error Message" in data:
                    raise FMPClientError(data["Error Message"])
                return data
            except FMPClientError:
                # Non-retryable — raise immediately
                raise
            except (httpx.ConnectError, httpx.ReadTimeout, httpx.RemoteProtocolError) as exc:
                last_exc = exc
                if attempt < self.retries:
                    wait = self.backoff_factor * (2 ** (attempt - 1))
                    log.debug(f"FMP request failed (attempt {attempt}/{self.retries}): {exc}. Retrying in {wait}s...")
                    time.sleep(wait)
            except (httpx.HTTPStatusError, json.JSONDecodeError) as exc:
                # 5xx from raise_for_status, or bad JSON — retry
                last_exc = exc
                if attempt < self.retries:
                    wait = self.backoff_factor * (2 ** (attempt - 1))
                    log.debug(f"FMP request failed (attempt {attempt}/{self.retries}): {exc}. Retrying in {wait}s...")
                    time.sleep(wait)

        raise RuntimeError(f"FMP request failed after {self.retries} attempts: {last_exc}")

    def _parse_candles(self, data: list[dict], lookback_bars: int) -> pd.DataFrame:
        """Convert FMP JSON candle array to standardized DataFrame."""
        if not data:
            raise ValueError("FMP returned empty candle data")

        rows = []
        for bar in data:
            rows.append({
                "open": float(bar["open"]),
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": float(bar["close"]),
                "volume": float(bar.get("volume", 0)),
                "date": bar["date"],
            })

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df.index = df.index.tz_localize(None)  # type: ignore[union-attr]  # UTC-naive, matching ystock
        df = df.sort_index()

        # Keep only expected columns
        df = df[["open", "high", "low", "close", "volume"]]

        if lookback_bars > 0:
            df = df.iloc[-lookback_bars:]

        return df  # type: ignore[return-value]

    # ------------------------------------------------------------------ #
    # Public API matching HyperliquidClient
    # ------------------------------------------------------------------ #
    def get_candles(
        self,
        symbol: str,
        interval: str = "1h",
        lookback_bars: int = 200,
    ) -> pd.DataFrame:
        """Return OHLCV candles for `symbol`.

        Parameters
        ----------
        symbol: str
            Ticker symbol, e.g. "AAPL".
        interval: str
            Timeframe. Supported: 1m, 5m, 15m, 30m, 1h, 4h, 1d.
        lookback_bars: int
            Number of most recent bars to return.

        Returns
        -------
        pandas.DataFrame with columns ['open','high','low','close','volume']
        and a DatetimeIndex (UTC-naive).
        """
        if not self._configured:
            raise RuntimeError("FMP_API_KEY not set — FMP is unavailable")

        fmp_interval = _FMP_INTERVAL_MAP.get(interval)
        if fmp_interval is None:
            raise ValueError(
                f"Unsupported interval '{interval}'. "
                f"Supported: {sorted(_FMP_SUPPORTED_INTERVALS)}"
            )

        # Request enough bars + buffer. FMP returns all history without limit.
        limit = lookback_bars + 20
        data = self._get(f"historical-chart/{fmp_interval}/{symbol}", params={"limit": str(limit)})
        if not isinstance(data, list):
            raise ValueError(f"Unexpected FMP response type: {type(data).__name__}")

        return self._parse_candles(data, lookback_bars)

    def get_all_mids(self) -> dict[str, float]:
        """FMP free tier doesn't support bulk quotes well. Return empty."""
        return {}

    def get_meta(self) -> dict[str, Any]:
        """Return empty metadata."""
        return {"universe": []}

    def get_funding_history(
        self, symbol: str, lookback_hours: int = 168
    ) -> pd.DataFrame:
        """Not applicable to equities."""
        return pd.DataFrame(columns=["timestamp", "funding_rate", "premium"])

    def get_meta_and_asset_ctxs(self) -> list[dict[str, Any]]:
        """Not applicable."""
        return []

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        """Not applicable to equities."""
        return None

    def ping(self) -> bool:
        """Check connectivity by fetching 1 bar of AAPL."""
        if not self._configured:
            return False
        try:
            df = self.get_candles("AAPL", interval="1d", lookback_bars=1)
            return not df.empty
        except Exception:
            return False

    def close(self) -> None:
        """No persistent connection to close."""
        return None


# ------------------------------------------------------------------ #
# Smoke test
# ------------------------------------------------------------------ #
if __name__ == "__main__":  # pragma: no cover
    import sys

    client = FMPClient()
    if not client._configured:
        print("FMP_API_KEY not set — skipping smoke test")
        print("Set FMP_API_KEY in .env and re-run to test")
        sys.exit(0)

    print("=== AAPL 1h (last 5) ===")
    df = client.get_candles("AAPL", "1h", 5)
    print(df.tail())
    print(f"rows: {len(df)}")

    print("\n=== AAPL 4h (last 5) ===")
    df4 = client.get_candles("AAPL", "4h", 5)
    print(df4.tail())
    print(f"rows: {len(df4)}")

    print("\n=== GOOGL 4h (last 5) ===")
    dfg = client.get_candles("GOOGL", "4h", 5)
    print(dfg.tail())
    print(f"rows: {len(dfg)}")

    print("\n=== ping ===")
    print(client.ping())

    client.close()
    print("\n✓ FMP adapter OK")
