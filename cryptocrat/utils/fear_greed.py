"""Fear & Greed Index client — market sentiment regime filter.

Uses the alternative.me API (crypto-focused but works as a general
sentiment proxy). No API key required. Updates every ~4 hours.

The client caches results for 1 hour to avoid hammering the endpoint
every 15-minute tick. On API failure, returns None (fail-open — never
blocks trades due to a sentiment API outage).

Usage:
    fg = FearGreedClient()
    reading = fg.get_reading()
    if reading and reading.value <= 20:
        print("Extreme fear — consider tightening risk")
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import httpx

log = logging.getLogger(__name__)

# Cache TTL: 1 hour (API updates every ~4 hours)
_CACHE_TTL_SECONDS = 3600


@dataclass
class FearGreedReading:
    """A single Fear & Greed Index reading."""

    value: int  # 0-100
    classification: str  # e.g. "Fear", "Extreme Fear", "Greed"
    timestamp: datetime


class FearGreedClient:
    """Fetch Fear & Greed Index from alternative.me.

    Parameters
    ----------
    cache_ttl: float
        Seconds to cache the reading before re-fetching. Default 3600 (1 hour).
    timeout: float
        HTTP timeout seconds.
    """

    API_URL = "https://api.alternative.me/fng/"

    def __init__(
        self,
        cache_ttl: float = _CACHE_TTL_SECONDS,
        timeout: float = 5.0,
    ) -> None:
        self.cache_ttl = cache_ttl
        self.timeout = timeout
        self._cached: Optional[FearGreedReading] = None
        self._last_fetch: float = 0.0

    def get_reading(self) -> Optional[FearGreedReading]:
        """Return the current Fear & Greed reading, or None on failure.

        Cached for `cache_ttl` seconds. Returns None (not an exception)
        on any error — the caller should treat this as "no signal" and
        proceed normally (fail-open).
        """
        now = time.monotonic()
        if self._cached is not None and (now - self._last_fetch) < self.cache_ttl:
            return self._cached

        try:
            resp = httpx.get(
                self.API_URL,
                params={"limit": "1"},
                timeout=self.timeout,
                headers={"User-Agent": "cryptocrat/0.1"},
            )
            resp.raise_for_status()
            data = resp.json()

            entry = data["data"][0]
            reading = FearGreedReading(
                value=int(entry["value"]),
                classification=entry["value_classification"],
                timestamp=datetime.fromtimestamp(int(entry["timestamp"]), tz=timezone.utc),
            )

            self._cached = reading
            self._last_fetch = now
            log.debug(f"Fear & Greed: {reading.value} ({reading.classification})")
            return reading

        except Exception as exc:
            log.warning(f"Fear & Greed API unavailable: {exc}")
            # Return stale cache if available, else None
            return self._cached

    def clear_cache(self) -> None:
        """Force next get_reading() to re-fetch."""
        self._cached = None
        self._last_fetch = 0.0


# ------------------------------------------------------------------ #
# Smoke test
# ------------------------------------------------------------------ #
if __name__ == "__main__":  # pragma: no cover
    fg = FearGreedClient(cache_ttl=0)  # no cache for smoke test
    reading = fg.get_reading()
    if reading:
        print(f"Fear & Greed: {reading.value} ({reading.classification})")
        print(f"  timestamp: {reading.timestamp.isoformat()}")
    else:
        print("Fear & Greed API unavailable")

    # Test caching
    fg2 = FearGreedClient(cache_ttl=3600)
    r1 = fg2.get_reading()
    r2 = fg2.get_reading()
    print(f"Cache works: {r1 is r2} (should be True)")
