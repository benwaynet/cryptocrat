"""Hyperliquid data adapter — public read-only endpoints, no auth required for market data."""
from __future__ import annotations
import time
import logging
import httpx
import pandas as pd
from typing import Any

log = logging.getLogger(__name__)


class HyperliquidClient:
    """Thin wrapper around HL's POST /info endpoint. Testnet by default."""

    def __init__(
        self,
        base_url: str = "https://api.hyperliquid-testnet.xyz",
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=15.0)
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds

    def _post_info(self, payload: dict[str, Any]) -> Any:
        """All HL info queries are POST to /info with a type discriminator.

        Retries on transient HTTP errors with exponential backoff.
        """
        url = f"{self.base_url}/info"
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self._client.post(url, json=payload)
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as exc:
                # 5xx or 429 are retryable
                if exc.response.status_code in (429, 502, 503, 504) and attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"HL transient {exc.response.status_code} on attempt {attempt}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
            except httpx.RequestError as exc:
                if attempt < self.max_retries:
                    wait = self.backoff_seconds * (2 ** (attempt - 1))
                    log.warning(f"HL request error on attempt {attempt}: {exc}, retrying in {wait}s")
                    time.sleep(wait)
                else:
                    raise
        # Should never reach here, but satisfy the type checker
        raise RuntimeError("unreachable")

    def ping(self) -> bool:
        """Lightweight health check. Returns True if the HL API is reachable."""
        try:
            data = self._post_info({"type": "meta"})
            return isinstance(data, dict) and "universe" in data
        except Exception as exc:
            log.warning(f"HL ping failed: {exc}")
            return False

    def get_meta(self) -> dict[str, Any]:
        """Returns perpetual universe metadata (names, szDecimals, etc.)."""
        return self._post_info({"type": "meta"})

    def get_all_mids(self) -> dict[str, float]:
        """Returns {symbol: mid_price} for all perps."""
        return self._post_info({"type": "allMids"})

    def get_candles(
        self, symbol: str, interval: str = "15m", lookback_bars: int = 200
    ) -> pd.DataFrame:
        """
        Fetch OHLCV candles. HL intervals: 1m, 5m, 15m, 1h, 4h, 1d.
        Lookback in BARS, not minutes — so 200 × 15m ≈ 50 hours of data.
        """
        now_ms = int(time.time() * 1000)
        # interval to ms
        ms_per_bar = {
            "1m": 60_000, "5m": 300_000, "15m": 900_000,
            "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
        }.get(interval)
        if ms_per_bar is None:
            raise ValueError(f"unsupported interval: {interval}")
        start_ms = now_ms - (lookback_bars * ms_per_bar)

        data = self._post_info({
            "type": "candleSnapshot",
            "req": {
                "coin": symbol,
                "interval": interval,
                "startTime": start_ms,
                "endTime": now_ms,
            },
        })

        if not data:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

        rows = []
        for c in data:
            rows.append({
                "timestamp": pd.to_datetime(c["t"], unit="ms", utc=True),
                "open": float(c["o"]),
                "high": float(c["h"]),
                "low": float(c["l"]),
                "close": float(c["c"]),
                "volume": float(c["v"]),
            })
        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
        return df

    def get_funding_history(
        self, symbol: str, lookback_hours: int = 168
    ) -> pd.DataFrame:
        """Returns recent funding rate settlements (hourly on HL)."""
        now_ms = int(time.time() * 1000)
        start_ms = now_ms - (lookback_hours * 3_600_000)
        data = self._post_info({
            "type": "fundingHistory",
            "coin": symbol,
            "startTime": start_ms,
        })
        if not data:
            return pd.DataFrame(columns=["timestamp", "funding_rate", "premium"])
        rows = [{
            "timestamp": pd.to_datetime(d["time"], unit="ms", utc=True),
            "funding_rate": float(d.get("fundingRate", 0.0)),
            "premium": float(d.get("premium", 0.0)),
        } for d in data]
        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    def get_meta_and_asset_ctxs(self) -> list[dict[str, Any]]:
        """Returns metadata + asset contexts (includes markPx, funding, OI)."""
        return self._post_info({"type": "metaAndAssetCtxs"})

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        """Quick helper: OI + markPx for a single symbol."""
        data = self.get_meta_and_asset_ctxs()
        # response is [meta, [ctx, ctx, ...]] — index aligns with universe order
        if not isinstance(data, list) or len(data) < 2:
            return None
        meta, contexts = data
        for i, asset in enumerate(meta.get("universe", [])):
            if asset.get("name") == symbol and i < len(contexts):
                ctx = contexts[i]
                return {
                    "mark_px": float(ctx.get("markPx", 0.0)),
                    "funding": float(ctx.get("funding", 0.0)),
                    "open_interest": float(ctx.get("openInterest", 0.0)),
                    "oracle_px": float(ctx.get("oraclePx", 0.0)),
                }
        return None

    def close(self) -> None:
        self._client.close()


# Smoke test
if __name__ == "__main__":
    import sys
    hl = HyperliquidClient("https://api.hyperliquid-testnet.xyz")
    print("=== meta (first 3) ===")
    meta = hl.get_meta()
    universe = meta.get("universe", [])[:3]
    for u in universe:
        print(f"  {u.get('name')}")
    print("\n=== mids sample ===")
    mids = hl.get_all_mids()
    for sym in ["BTC", "ETH", "SOL"]:
        if sym in mids:
            print(f"  {sym}: {mids[sym]}")
    print("\n=== BTC candles (15m, last 5) ===")
    df = hl.get_candles("BTC", "15m", 50)
    print(df.tail())
    print(f"\nrows: {len(df)}")
    print("\n=== BTC OI+funding ===")
    print(hl.get_open_interest("BTC"))
    print("\n=== BTC funding history (last 5) ===")
    fh = hl.get_funding_history("BTC", 24)
    print(fh.tail())
    hl.close()
    print("\n✓ HL adapter OK")
