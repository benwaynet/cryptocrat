"""Yahoo Finance data adapter — provides OHLCV data for equities and crypto.

This client mimics the interface of HyperliquidClient so it can be swapped
in the FailoverClient or used directly. It uses the yfinance library
(which must be installed: `uv pip install yfinance`).

For intervals not directly supported by Yahoo Finance (e.g., '4h'), the
client fetches a supported base interval (e.g., '1h') and resamples to the
requested frequency using standard OHLC aggregation.

The client maps internal symbols to Yahoo Finance tickers:
- Cryptocurrencies: BTC -> BTC-USD, ETH -> ETH-USD
- Stocks: symbols are used as-is (e.g., AAPL)
"""

from __future__ import annotations

import time
import logging
from typing import Any, Dict, List, Optional

import pandas as pd

try:
    import yfinance as yf
except Exception:  # pragma: no cover - yfinance may not be installed in some envs
    yf = None  # type: ignore

log = logging.getLogger(__name__)

# Yahoo Finance supported intervals (as of yfinance 1.4.1)
YF_SUPPORTED_INTERVALS = {
    "1m",
    "2m",
    "5m",
    "15m",
    "30m",
    "60m",
    "90m",
    "1d",
    "5d",
    "1wk",
    "1mo",
    "3mo",
}

# Map our internal interval strings to Yahoo Finance strings (they match 1:1)
YF_INTERVAL_MAP: dict[str, str] = {
    "1m": "1m",
    "2m": "2m",
    "5m": "5m",
    "15m": "15m",
    "30m": "30m",
    "60m": "60m",
    "90m": "90m",
    "1d": "1d",
    "5d": "5d",
    "1wk": "1wk",
    "1mo": "1mo",
    "3mo": "3mo",
}

# Approximate minutes per interval (used for resampling calculations)
INTERVAL_TO_MINUTES: dict[str, int] = {
    "1m": 1,
    "2m": 2,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "90m": 90,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "1d": 1440,
    "1w": 10080,  # not used directly but kept for reference
}

# Map internal symbols to Yahoo Finance tickers
_SYMBOL_MAP: dict[str, str] = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    # Add more cryptocurrency mappings as needed
}


def _resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """
    Resample an OHLCV DataFrame to a given rule string (e.g., '4H').

    Assumes the index is a DatetimeIndex and columns are ['open','high','low','close','volume'].
    """
    # Ensure we have a DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)

    # Resample using standard OHLC aggregation
    ohlc_dict = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    resampled = df.resample(rule).apply(ohlc_dict).dropna()
    # Ensure column order
    resampled = resampled[["open", "high", "low", "close", "volume"]]
    return resampled


def _to_pandas_rule(iv: str) -> str:
    """
    Convert our interval string to a pandas resample rule.
    Examples:
        '1m' -> '1min'
        '1h' -> '1h'
        '1d' -> '1D'
        '1wk' -> '1W'
        '1mo' -> '30D' (approximation)
    """
    iv = iv.lower()
    if iv.endswith("m"):
        # Convert minutes to 'min' (e.g., '30m' -> '30min')
        return iv[:-1] + "min"
    if iv.endswith("h"):
        # Keep hours as lowercase 'h' (e.g., '4h' -> '4h')
        return iv  # already like '4h'
    if iv.endswith("d"):
        # Convert days to uppercase 'D' (e.g., '1d' -> '1D')
        return iv[:-1] + "D"
    if iv.endswith("wk"):
        # Convert weeks to uppercase 'W' (e.g., '1wk' -> '1W')
        return iv[:-2] + "W"
    if iv.endswith("mo"):
        # Approximate month as 30 days
        return "30D"
    return iv  # fallback (should not happen)


class YahooFinanceClient:
    """Fetch OHLCV candles from Yahoo Finance.

    Parameters
    ----------
    timeout: float
        HTTP timeout seconds for underlying requests.
    retries: int
        Number of retry attempts on transient failures.
    backoff_factor: float
        Backoff multiplier between retries.
    universe: list[str] | None
        Optional list of symbols (in internal format) for which to provide mids.
        If provided, get_all_mids will return the last close price for each symbol.
    """

    def __init__(
        self,
        timeout: float = 15.0,
        retries: int = 3,
        backoff_factor: float = 1.0,
        universe: list[str] | None = None,
    ) -> None:
        if yf is None:
            raise ImportError(
                "yfinance is not installed. Install it with `uv pip install yfinance`."
            )
        self.timeout = timeout
        self.retries = retries
        self.backoff_factor = backoff_factor
        self.universe = universe or []

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    def _map_symbol(self, symbol: str) -> str:
        """Map internal symbol to Yahoo Finance ticker."""
        return _SYMBOL_MAP.get(symbol, symbol)

    def _download(
        self,
        ticker: str,
        interval: str,
        lookback_bars: int,
    ) -> pd.DataFrame:
        """Download data from Yahoo Finance and return a DataFrame.

        The returned DataFrame has a DatetimeIndex (UTC-naive) and columns:
        ['open', 'high', 'low', 'close', 'volume'].

        Retries on transient failures (empty data, network errors) with
        exponential backoff. Both the direct-interval and resample paths
        call this method, so retry protection covers all code paths.
        """
        # Map the ticker to Yahoo Finance format
        yf_ticker = self._map_symbol(ticker)

        # Determine period needed to get enough bars.
        # Yahoo Finance limits: intraday up to 30 days, daily up to ~730 days.
        if interval in ("1m", "2m", "5m", "15m", "30m", "60m", "90m"):
            period = "30d"  # max intraday lookback
        else:
            period = "730d"  # enough for daily/weekly/monthly

        last_exc: Optional[BaseException] = None
        for attempt in range(1, self.retries + 1):
            try:
                df = yf.download(
                    tickers=yf_ticker,
                    period=period,
                    interval=interval,
                    progress=False,
                    threads=False,
                )
                if df.empty:
                    raise ValueError(f"No data returned for ticker {yf_ticker} (mapped from {ticker})")

                # yfinance returns columns with multi-index if multiple tickers; we have one.
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = [col[0] for col in df.columns]

                # Standardize column names to lower case.
                df = df.rename(
                    columns={
                        "Open": "open",
                        "High": "high",
                        "Low": "low",
                        "Close": "close",
                        "Volume": "volume",
                    }
                )

                # Ensure we have the expected columns.
                expected = ["open", "high", "low", "close", "volume"]
                missing = [c for c in expected if c not in df.columns]
                if missing:
                    raise ValueError(f"Missing columns {missing} in yfinance output for {yf_ticker}")

                # Keep only needed columns and sort index.
                df = df[expected]
                df.index = df.index.tz_localize(None)  # strip timezone for consistency
                df = df.sort_index()

                # Return the last `lookback_bars` rows.
                if lookback_bars > 0:
                    df = df.iloc[-lookback_bars:]
                return df

            except Exception as exc:
                last_exc = exc
                if attempt < self.retries:
                    wait = self.backoff_factor * (2 ** (attempt - 1))
                    log.warning(
                        f"Yahoo Finance request failed (attempt {attempt}/{self.retries}): {exc}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    log.error(
                        f"Yahoo Finance request failed after {self.retries} attempts: {exc}"
                    )

        raise last_exc  # type: ignore[return-value]

    # --------------------------------------------------------------------- #
    # Public API matching HyperliquidClient
    # --------------------------------------------------------------------- #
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
            Timeframe; must be either directly supported by Yahoo Finance or
            a multiple of a supported interval (e.g., "4h" -> 4 * "1h").
        lookback_bars: int
            Number of most recent bars to return.

        Returns
        -------
        pandas.DataFrame with columns ['open','high','low','close','volume']
        and a DatetimeIndex.
        """
        # If the interval is directly supported, just download and slice.
        if interval in YF_SUPPORTED_INTERVALS:
            yf_interval = YF_INTERVAL_MAP[interval]
            return self._download(symbol, yf_interval, lookback_bars)

        # Otherwise, we need to resample from a supported base interval.
        # Choose a base interval that divides the target interval evenly.
        # For simplicity, we use the largest supported interval that divides the target.
        base_interval = None
        base_minutes = None
        target_minutes = INTERVAL_TO_MINUTES.get(interval)
        if target_minutes is None:
            raise ValueError(
                f"Unsupported interval '{interval}'. Supported base intervals: {sorted(YF_SUPPORTED_INTERVALS)}"
            )

        # Find the largest base interval (in minutes) that divides target_minutes.
        for cand_interval, cand_minutes in sorted(
            [(k, v) for k, v in INTERVAL_TO_MINUTES.items() if k in YF_SUPPORTED_INTERVALS],
            key=lambda x: x[1],
            reverse=True,
        ):
            if target_minutes % cand_minutes == 0:
                base_interval = cand_interval
                base_minutes = cand_minutes
                break

        # Fallback to 1 minute (should always divide)
        if base_interval is None or base_minutes is None:
            base_interval = "1m"
            base_minutes = 1

        # How many base bars make one target bar?
        multiplier = target_minutes // base_minutes

        # We need enough base bars to cover `lookback_bars` target bars.
        # Add a small buffer to account for incomplete boundary bars.
        base_bars_needed = lookback_bars * multiplier + 10

        # Download base interval data.
        base_df = self._download(symbol, base_interval, base_bars_needed)

        # Resample to target interval.
        rule = _to_pandas_rule(interval)
        resampled = _resample_ohlc(base_df, rule)

        # Return the last `lookback_bars` rows.
        if lookback_bars > 0:
            resampled = resampled.iloc[-lookback_bars:]
        return resampled

    def get_all_mids(self) -> dict[str, float]:
        """Return a dict of symbol -> mid price for the universe.

        If a universe was provided at initialization, we fetch the last close
        price for each symbol in the universe (using Yahoo Finance) and return
        a dict mapping the original symbol to the last close price.
        If no universe was provided, we return an empty dict.

        Yahoo Finance does not provide a bulk endpoint for all symbols, so we
        fetch data for the universe symbols in bulk when possible.
        """
        if not self.universe:
            return {}

        # Map internal symbols to Yahoo Finance tickers
        yf_tickers = [self._map_symbol(s) for s in self.universe]
        try:
            # Download 2 days of 1m data to ensure we have at least one minute (if market is open)
            # We only need the last close for each ticker.
            data = yf.download(
                tickers=yf_tickers,
                period="2d",
                interval="1m",
                progress=False,
                threads=False,
            )
            if data.empty:
                return {}
            # The data will have a multi-index columns if multiple tickers: (field, ticker)
            # We want the 'Close' column for each ticker, then the last value.
            if isinstance(data.columns, pd.MultiIndex):
                # Extract the close prices for each ticker
                close_data = data['Close']
            else:
                # Only one ticker
                close_data = data['Close'].to_frame()
                # If we have multiple tickers but yf.download returned a single-column DataFrame?
                # This can happen if only one ticker was requested. We'll handle by assuming
                # the column is the first ticker.
                if len(yf_tickers) == 1:
                    close_data.columns = [yf_tickers[0]]
                else:
                    # This shouldn't happen with multiple tickers, but fallback
                    close_data.columns = yf_tickers

            # Get the last non-null close for each ticker
            last_close = {}
            for i, symbol in enumerate(self.universe):
                yf_ticker = yf_tickers[i]
                if yf_ticker in close_data.columns:
                    series = close_data[yf_ticker].dropna()
                    if not series.empty:
                        last_close[symbol] = float(series.iloc[-1])
            return last_close
        except Exception as e:
            log.warning(f"Failed to fetch mids for universe: {e}")
            return {}

    def get_meta(self) -> dict[str, Any]:
        """Return empty metadata (not used by Yahoo Finance)."""
        return {"universe": []}

    def get_funding_history(
        self, symbol: str, lookback_hours: int = 168
    ) -> pd.DataFrame:
        """Return empty funding history (not applicable to equities)."""
        return pd.DataFrame(columns=["timestamp", "funding_rate", "premium"])

    def get_meta_and_asset_ctxs(self) -> list[dict[str, Any]]:
        """Return empty list (not applicable)."""
        return []

    def get_open_interest(self, symbol: str) -> dict[str, float] | None:
        """Return None (not applicable to equities)."""
        return None

    def ping(self) -> bool:
        """Simple connectivity check: fetch 1 bar of a known ticker."""
        try:
            df = self.get_candles("AAPL", interval="1d", lookback_bars=1)
            return not df.empty
        except Exception:
            return False

    def close(self) -> None:
        """Placeholder for API symmetry; yfinance does not require explicit close."""
        return None


# --------------------------------------------------------------------- #
# Smoke test
# --------------------------------------------------------------------- #
if __name__ == "__main__":  # pragma: no cover
    import sys

    # Test with a universe of stocks and crypto
    client = YahooFinanceClient(universe=["AAPL", "MSFT", "GOOGL", "BTC", "ETH"])
    print("=== meta (first 3) ===")
    meta = client.get_meta()
    print(meta.get("universe", []))
    print("\n=== mids sample ===")
    mids = client.get_all_mids()
    print(mids)
    print("\n=== AAPL candles (1h, last 5) ===")
    df = client.get_candles("AAPL", "1h", 5)
    print(df.tail())
    print(f"\nrows: {len(df)}")
    print("\n=== AAPL candles (4h, last 5) via resample ===")
    df_4h = client.get_candles("AAPL", "4h", 5)
    print(df_4h.tail())
    print(f"\nrows: {len(df_4h)}")
    print("\n=== BTC-USD candles (1h, last 5) ===")
    df_btc = client.get_candles("BTC", "1h", 5)
    print(df_btc.tail() if not df_btc.empty else "No data")
    print(f"\nrows: {len(df_btc)}")
    client.close()
    print("\n✓ Yahoo Finance adapter OK")