"""Kraken data adapter — public read-only endpoints, no auth required for market data."""
from __future__ import annotations
import time
import logging
import httpx
import pandas as pd
from typing import Any

log = logging.getLogger(__name__)


class KrakenClient:
    """Thin wrapper around Kraken's public API.
    
    Provides same interface as HyperliquidClient so it can be used as a drop-in backup.
    """

    def __init__(
        self,
        base_url: str = "https://api.kraken.com",
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=15.0)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> Any:
        """GET with retry on transient errors."""
        url = f"{self.base_url}{endpoint}"
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self._client.get(url, params=params or {})
                r.raise_for_status()
                data = r.json()
                if data.get("error"):
                    raise RuntimeError(f"Kraken API error: {data['error']}")
                return data["result"]
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 502, 503, 504) and attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"Kraken transient {exc.response.status_code} on attempt {attempt}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"Kraken request error on attempt {attempt}: {exc}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("unreachable")

    @staticmethod
    def _hl_to_kraken(symbol: str) -> str:
        """Map HL-style symbol to Kraken pair name."""
        mapping = {
            "BTC": "XXBTZUSD",
            "ETH": "XETHZUSD",
            "SOL": "SOLUSD",
            "XRP": "XXRPZUSD",
            "ADA": "ADAUSD",
            "DOGE": "XDGUSD",
            "DOT": "DOTUSD",
            "AVAX": "AVAXUSD",
            "LINK": "LINKUSD",
            "MATIC": "MATICUSD",
        }
        return mapping.get(symbol, f"{symbol}USD")

    def ping(self) -> bool:
        """Lightweight health check. Returns True if Kraken API is reachable."""
        try:
            self._get("/0/public/Time")
            return True
        except Exception as exc:
            log.warning(f"Kraken ping failed: {exc}")
            return False

    def get_all_mids(self) -> dict[str, float]:
        """Returns {symbol: mid_price} for tracked assets."""
        tracked = ["BTC", "ETH", "SOL", "XRP", "ADA", "LINK", "DOT", "AVAX"]
        pairs = ",".join(self._hl_to_kraken(s) for s in tracked)
        result = self._get("/0/public/Ticker", params={"pair": pairs})
        mids: dict[str, float] = {}
        # Reverse mapping
        reverse_map = {v: k for k, v in {
            "BTC": "XXBTZUSD", "ETH": "XETHZUSD", "SOL": "SOLUSD",
            "XRP": "XXRPZUSD", "ADA": "ADAUSD", "LINK": "LINKUSD",
            "DOT": "DOTUSD", "AVAX": "AVAXUSD",
        }.items()}
        for pair_key, data in result.items():
            hl_sym = reverse_map.get(pair_key)
            if hl_sym and "c" in data:
                mids[hl_sym] = float(data["c"][0])
        return mids

    def get_candles(
        self, symbol: str, interval: str = "15m", lookback_bars: int = 200
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles. Kraken intervals in minutes: 1, 5, 15, 30, 60, 240, 1440.
        """
        # Map interval to Kraken minutes
        interval_map = {
            "1m": 1, "5m": 5, "15m": 15, "30m": 30,
            "1h": 60, "4h": 240, "1d": 1440,
        }
        kraken_interval = interval_map.get(interval)
        if kraken_interval is None:
            raise ValueError(f"unsupported interval: {interval}")

        pair = self._hl_to_kraken(symbol)
        result = self._get("/0/public/OHLC", params={
            "pair": pair,
            "interval": kraken_interval,
        })

        # Kraken returns {pair_name: [[time, open, high, low, close, vwap, volume, count], ...]}
        pair_key = list(result.keys())[0]
        data = result.get(pair_key, [])

        if not data:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for c in data[-lookback_bars:]:
            rows.append({
                "timestamp": pd.to_datetime(c[0], unit="s", utc=True),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[6]),
            })
        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        return df

    def get_funding_history(
        self, symbol: str, lookback_hours: int = 168
    ) -> pd.DataFrame:
        """Kraken does not have perpetual futures funding on public API. Returns empty."""
        log.warning("Kraken public API does not expose funding history — returning empty")
        return pd.DataFrame(columns=["timestamp", "funding_rate", "premium"])

    def get_meta_and_asset_ctxs(self) -> list[dict[str, Any]]:
        """Not available on Kraken public API."""
        return []

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        """Kraken public API does not expose OI."""
        log.warning("Kraken public API does not expose open interest")
        return None

    def close(self) -> None:
        self._client.close()


# Smoke test
if __name__ == "__main__":
    import sys
    kc = KrakenClient()
    print("=== ping ===")
    print(kc.ping())
    print("\n=== mids sample ===")
    mids = kc.get_all_mids()
    for sym in ["BTC", "ETH", "SOL"]:
        if sym in mids:
            print(f"  {sym}: {mids[sym]}")
    print("\n=== BTC candles (4h, last 5) ===")
    df = kc.get_candles("BTC", "4h", 50)
    print(df.tail())
    print(f"\nrows: {len(df)}")
    kc.close()
    print("\n✓ Kraken adapter OK")
