"""Binance Futures data adapter — public read-only endpoints, no auth required for market data."""
from __future__ import annotations
import time
import logging
import httpx
import pandas as pd
from typing import Any

log = logging.getLogger(__name__)


class BinanceClient:
    """Thin wrapper around Binance Futures API (fapi.binance.com).
    
    Provides same interface as HyperliquidClient so it can be used as a drop-in backup.
    """

    def __init__(
        self,
        base_url: str = "https://fapi.binance.com",
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=15.0)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._symbol_map: dict[str, str] = {}  # HL symbol -> Binance symbol

    def _get(self, endpoint: str, params: dict[str, Any] | None = None) -> Any:
        """GET with retry on transient errors."""
        url = f"{self.base_url}{endpoint}"
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self._client.get(url, params=params or {})
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (429, 502, 503, 504) and attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"Binance transient {exc.response.status_code} on attempt {attempt}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"Binance request error on attempt {attempt}: {exc}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError("unreachable")

    @staticmethod
    def _hl_to_binance(symbol: str) -> str:
        """Map HL-style symbol to Binance futures symbol."""
        return f"{symbol}USDT"

    def ping(self) -> bool:
        """Lightweight health check. Returns True if Binance API is reachable."""
        try:
            data = self._get("/fapi/v1/ping")
            return True
        except Exception as exc:
            log.warning(f"Binance ping failed: {exc}")
            return False

    def get_all_mids(self) -> dict[str, float]:
        """Returns {symbol: mid_price} for all perps."""
        data = self._get("/fapi/v1/ticker/price")
        mids: dict[str, float] = {}
        for item in data:
            sym = item["symbol"]
            if sym.endswith("USDT"):
                hl_sym = sym.replace("USDT", "")
                mids[hl_sym] = float(item["price"])
        return mids

    def get_candles(
        self, symbol: str, interval: str = "15m", lookback_bars: int = 200
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles. Binance intervals: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d.
        """
        # Map HL interval names to Binance interval strings
        binance_interval = interval
        
        bsym = self._hl_to_binance(symbol)
        data = self._get("/fapi/v1/klines", params={
            "symbol": bsym,
            "interval": binance_interval,
            "limit": lookback_bars,
        })

        if not data:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for c in data:
            rows.append({
                "timestamp": pd.to_datetime(c[0], unit="ms", utc=True),
                "open": float(c[1]),
                "high": float(c[2]),
                "low": float(c[3]),
                "close": float(c[4]),
                "volume": float(c[5]),
            })
        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        return df

    def get_funding_history(
        self, symbol: str, lookback_hours: int = 168
    ) -> pd.DataFrame:
        """Returns recent funding rate settlements (8h on Binance futures)."""
        bsym = self._hl_to_binance(symbol)
        # Binance funding rate endpoint
        limit = min(lookback_hours // 8 + 1, 1000)  # funding every 8h
        data = self._get("/fapi/v1/fundingRate", params={
            "symbol": bsym,
            "limit": limit,
        })
        if not data:
            return pd.DataFrame(columns=["timestamp", "funding_rate", "premium"])
        rows = [{
            "timestamp": pd.to_datetime(d["fundingTime"], unit="ms", utc=True),
            "funding_rate": float(d.get("fundingRate", 0.0)),
            "premium": 0.0,  # Binance doesn't expose premium separately
        } for d in data]
        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        """Quick helper: OI + markPx for a single symbol."""
        bsym = self._hl_to_binance(symbol)
        try:
            # Get mark price
            mark = self._get("/fapi/v1/premiumIndex", params={"symbol": bsym})
            mark_px = float(mark.get("markPrice", 0.0))
            
            # Get open interest
            oi_data = self._get("/fapi/v1/openInterest", params={"symbol": bsym})
            oi = float(oi_data.get("openInterest", 0.0))
            
            # Funding rate from mark price endpoint
            funding = float(mark.get("lastFundingRate", 0.0))
            
            return {
                "mark_px": mark_px,
                "funding": funding,
                "open_interest": oi,
                "oracle_px": float(mark.get("indexPrice", 0.0)),
            }
        except Exception as exc:
            log.warning(f"Binance OI fetch failed for {symbol}: {exc}")
            return None

    def close(self) -> None:
        self._client.close()


# Smoke test
if __name__ == "__main__":
    import sys
    bc = BinanceClient()
    print("=== ping ===")
    print(bc.ping())
    print("\n=== mids sample ===")
    mids = bc.get_all_mids()
    for sym in ["BTC", "ETH", "SOL"]:
        if sym in mids:
            print(f"  {sym}: {mids[sym]}")
    print("\n=== BTC candles (15m, last 5) ===")
    df = bc.get_candles("BTC", "15m", 50)
    print(df.tail())
    print(f"\nrows: {len(df)}")
    print("\n=== BTC OI+funding ===")
    print(bc.get_open_interest("BTC"))
    print("\n=== BTC funding history (last 5) ===")
    fh = bc.get_funding_history("BTC", 72)
    print(fh.tail())
    bc.close()
    print("\n✓ Binance adapter OK")
