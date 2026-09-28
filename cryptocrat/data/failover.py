"""Failover data adapter — tries Hyperliquid first, falls back to Kraken, then Binance, then Yahoo Finance, then FMP.
"""
from __future__ import annotations
import logging
from typing import Any

from cryptocrat.data.hyperliquid import HyperliquidClient
from cryptocrat.data.kraken import KrakenClient
from cryptocrat.data.binance import BinanceClient
from cryptocrat.data.ystock import YahooFinanceClient
from cryptocrat.data.fmp import FMPClient

log = logging.getLogger(__name__)


class FailoverClient:
    """Drop-in replacement for HyperliquidClient with automatic Kraken/Binance/Yahoo fallback.

    Priority: Hyperliquid → Kraken → Binance → Yahoo Finance

    Stock symbols (AAPL, MSFT, GOOGL, etc.) skip Kraken/Binance and go straight
    to Yahoo Finance, since crypto exchanges don't list equities.

    Usage:
        client = FailoverClient(hl_url="https://api.hyperliquid-testnet.xyz")
        client.ping()       # tries HL, then Kraken, then Binance, then Yahoo
        client.get_candles(...)  # same

    All methods mirror HyperliquidClient's interface.
    """

    # Symbols that are equities, not crypto
    _STOCK_SYMBOLS = {"AAPL", "MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "META", "SPY", "QQQ"}

    @classmethod
    def _is_stock(cls, symbol: str) -> bool:
        """Heuristic: uppercase alpha-only (no -USD suffix) and not a known crypto → stock."""
        if symbol.upper() in cls._STOCK_SYMBOLS:
            return True
        # Known crypto symbols that are also uppercase alpha
        known_crypto = {"BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "DOT", "AVAX", "LINK", "MATIC"}
        return symbol.isalpha() and symbol.upper() == symbol and symbol not in known_crypto

    def __init__(
        self,
        hl_url: str = "https://api.hyperliquid-testnet.xyz",
        kraken_url: str = "https://api.kraken.com",
        binance_url: str = "https://fapi.binance.com",
        yahoo_timeout: float = 15.0,
        yahoo_retries: int = 3,
        yahoo_backoff: float = 1.0,
        max_retries: int = 3,
        backoff_seconds: float = 1.0,
        universe: list[str] | None = None,
        fmp_enabled: bool = True,
        fmp_retries: int = 2,
        fmp_backoff: float = 1.0,
        fmp_timeout: float = 15.0,
    ):
        self.hl = HyperliquidClient(hl_url, max_retries=max_retries, backoff_seconds=backoff_seconds)
        self.kraken = KrakenClient(kraken_url, max_retries=max_retries, backoff_seconds=backoff_seconds)
        self.binance = BinanceClient(binance_url, max_retries=max_retries, backoff_seconds=backoff_seconds)
        self.yahoo = YahooFinanceClient(timeout=yahoo_timeout, retries=yahoo_retries, backoff_factor=yahoo_backoff, universe=universe)
        self.fmp = FMPClient(retries=fmp_retries, backoff_factor=fmp_backoff, timeout=fmp_timeout) if fmp_enabled else FMPClient(api_key="")  # type: ignore[call-arg]
        self._fmp_enabled = fmp_enabled and self.fmp._configured
        self._active_source: str = "hyperliquid"
        self._last_candle_source: str | None = None  # Tracks last successful source for get_candles

    def _try_sources(self, method_name: str, *args, **kwargs):
        """Try HL, then Kraken, then Binance, then Yahoo.

        For stock symbols, skip crypto-only sources (HL, Kraken, Binance) and
        go straight to Yahoo Finance.

        If a lower-priority source succeeds while a higher-priority one is down,
        stay on the lower source but keep trying primary on next call.
        """
        # Determine symbol (first positional arg for get_candles/get_funding_history/etc.)
        symbol = args[0] if args else kwargs.get("symbol", "")

        if self._is_stock(symbol):
            sources = [("yahoo", self.yahoo)]
            if self._fmp_enabled:
                sources.append(("fmp", self.fmp))
        else:
            sources = [
                ("hyperliquid", self.hl),
                ("kraken", self.kraken),
                ("binance", self.binance),
                ("yahoo", self.yahoo),
            ]

        last_error = None
        for source_name, client in sources:
            try:
                method = getattr(client, method_name)
                result = method(*args, **kwargs)
                # Validate DataFrame results aren't empty (Kraken returns 200 OK
                # with empty data for unknown pairs like AAPLUSD)
                if hasattr(result, "empty") and result.empty and method_name == "get_candles":
                    log.debug(f"{source_name} {method_name} returned empty df for {symbol}")
                    continue
                # If this was a candle request, remember the source for potential mids lookup
                if method_name == "get_candles":
                    self._last_candle_source = source_name
                if self._active_source != source_name:
                    if source_name == "hyperliquid" and self._active_source != "hyperliquid":
                        log.info(f"Hyperliquid recovered — switching back from {self._active_source}")
                    else:
                        log.debug(f"Switched to {source_name} (was {self._active_source})")
                    self._active_source = source_name
                return result
            except Exception as exc:
                last_error = exc
                log.debug(f"{source_name} {method_name} failed: {exc}")
                continue

        # All sources failed
        log.error(f"All data sources failed for {method_name}: {last_error}")
        raise RuntimeError(f"All data sources failed for {method_name}: {last_error}")

    def ping(self) -> bool:
        """Returns True if ANY source is reachable."""
        sources = [
            ("hyperliquid", self.hl),
            ("kraken", self.kraken),
            ("binance", self.binance),
            ("yahoo", self.yahoo),
        ]
        if self._fmp_enabled:
            sources.append(("fmp", self.fmp))

        for source_name, client in sources:
            try:
                if client.ping():
                    if self._active_source != source_name:
                        if source_name == "hyperliquid":
                            log.info("Hyperliquid recovered — switching back to primary")
                        else:
                            log.info(f"Hyperliquid down — using {source_name} backup")
                        self._active_source = source_name
                    return True
            except Exception:
                continue

        log.error("All data sources (HL + Kraken + Binance + Yahoo) are unreachable")
        self._active_source = "none"
        return False

    def get_meta(self) -> dict[str, Any]:
        """HL-only. Falls back to empty meta on others."""
        try:
            return self.hl.get_meta()
        except Exception as exc:
            log.warning(f"HL get_meta failed ({exc}), returning empty meta")
            return {"universe": []}

    def get_all_mids(self) -> dict[str, float]:
        """Get mids from the appropriate source per symbol.

        Crypto symbols: try the last candle source, then crypto exchanges.
        Stock symbols: fetch from Yahoo Finance.
        """
        if not self.yahoo.universe:
            # No universe configured — try crypto sources only
            return self._get_crypto_mids()

        # Split universe by asset class
        crypto_symbols = [s for s in self.yahoo.universe if not self._is_stock(s)]
        stock_symbols = [s for s in self.yahoo.universe if self._is_stock(s)]

        mids: dict[str, float] = {}

        # Crypto mids: try last candle source, then crypto exchanges
        if crypto_symbols:
            mids.update(self._get_crypto_mids())

        # Stock mids: always from Yahoo
        if stock_symbols:
            try:
                yahoo_mids = self.yahoo.get_all_mids()
                for sym in stock_symbols:
                    if sym in yahoo_mids:
                        mids[sym] = yahoo_mids[sym]
            except Exception as exc:
                log.debug(f"yahoo get_all_mids failed for stocks: {exc}")

        if not mids:
            log.warning("All sources failed for get_all_mids, returning empty")

        return mids

    def _get_crypto_mids(self) -> dict[str, float]:
        """Try crypto sources (HL, Kraken, Binance) for mid prices."""
        # First, try the same source that was last used for candles
        if self._last_candle_source is not None and self._last_candle_source != "yahoo":
            client = getattr(self, self._last_candle_source, None)
            if client is not None:
                try:
                    result = client.get_all_mids()
                    if result:
                        if self._active_source != self._last_candle_source:
                            log.debug(f"Switched to {self._last_candle_source} for mids (was {self._active_source})")
                            self._active_source = self._last_candle_source
                        return result
                except Exception as exc:
                    log.debug(f"Failed to get mids from {self._last_candle_source}: {exc}")

        # Fallback: try all crypto sources
        crypto_sources = [
            ("hyperliquid", self.hl.get_all_mids),
            ("kraken", self.kraken.get_all_mids),
            ("binance", self.binance.get_all_mids),
        ]
        for source_name, method in crypto_sources:
            try:
                result = method()
                if result:
                    if self._active_source != source_name:
                        log.debug(f"Switched to {source_name} for mids (was {self._active_source})")
                        self._active_source = source_name
                    return result
            except Exception as exc:
                log.debug(f"{source_name} get_all_mids failed: {exc}")
                continue

        return {}

    def get_candles(
        self, symbol: str, interval: str = "15m", lookback_bars: int = 200
    ):
        return self._try_sources("get_candles", symbol, interval, lookback_bars)

    def get_funding_history(self, symbol: str, lookback_hours: int = 168):
        return self._try_sources("get_funding_history", symbol, lookback_hours)

    def get_meta_and_asset_ctxs(self) -> list[dict[str, Any]]:
        """HL-only. Returns empty list on fallback."""
        try:
            return self.hl.get_meta_and_asset_ctxs()
        except Exception as exc:
            log.warning(f"HL get_meta_and_asset_ctxs failed ({exc}), returning empty list")
            return []

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        return self._try_sources("get_open_interest", symbol)

    def close(self) -> None:
        self.hl.close()
        self.kraken.close()
        self.binance.close()
        self.yahoo.close()
        self.fmp.close()

    @property
    def active_source(self) -> str:
        """Returns 'hyperliquid', 'kraken', 'binance', 'yahoo', or 'none'."""
        return self._active_source