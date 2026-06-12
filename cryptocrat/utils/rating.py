"""Deterministic rating parser — 3-tier version for crypto perps.

Heuristically extracts Long / Neutral / Short from prose text without a
second LLM call.  Used by the signal processor and digest builder.
"""
from __future__ import annotations

import re
from typing import Tuple


# Canonical 3-tier scale (most bullish → most bearish).
RATINGS_3_TIER: Tuple[str, ...] = ("Long", "Neutral", "Short")

_RATING_SET = {r.lower() for r in RATINGS_3_TIER}

# Tolerates markdown bold and colon or hyphen separators.
_RATING_LABEL_RE = re.compile(r"rating.*?[:\-][\s*]*(\w+)", re.IGNORECASE)

# Also catch " bullish " / " bearish " as directional hints.
_DIRECTIONAL_RE = re.compile(r"\b(bullish|bearish)\b", re.IGNORECASE)


def parse_rating(text: str, default: str = "Neutral") -> str:
    """Heuristically extract a 3-tier rating from prose text.

    Two-pass strategy:
    1. Look for an explicit "Rating: X" label.
    2. Fall back to the first 3-tier rating word found anywhere.
    3. If nothing, look for "bullish" / "bearish" and map to Long / Short.

    Returns Title-cased rating string, or ``default`` if nothing matches.
    """
    for line in text.splitlines():
        m = _RATING_LABEL_RE.search(line)
        if m and m.group(1).lower() in _RATING_SET:
            return m.group(1).capitalize()

    for line in text.splitlines():
        for word in line.lower().split():
            clean = word.strip("*:.,")
            if clean in _RATING_SET:
                return clean.capitalize()

    # Directional fallback
    m = _DIRECTIONAL_RE.search(text)
    if m:
        d = m.group(1).lower()
        if d == "bullish":
            return "Long"
        if d == "bearish":
            return "Short"

    return default
