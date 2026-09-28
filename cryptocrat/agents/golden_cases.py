"""Golden-case fixtures for agent evaluation.

Each case is a frozen yfinance-style context (``SourceSnippet`` list) paired
with the rating direction we expect a sound analyst to reach from it. These
serve two purposes:

1. **CI plumbing check** — ``tests/test_agent_eval.py`` mocks the Ollama Cloud call to
   return a canned :class:`~cryptocrat.agents.schemas.StockReviewOutput`
   matching the expected direction, then asserts
   :class:`~cryptocrat.agents.stock_review.StockReviewAgent` maps it through to
   a correct :class:`StockReviewResult` and renders it. This catches
   regressions in the schema→result→markdown path across refactors — without
   network or API spend.

2. **Opt-in live stability check** — with ``CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1``
   the same cases are run against real Ollama Cloud (temperature 0, pinned model) and
   the *direction* of the returned rating is asserted to match. This is the
   test that actually catches model drift; it is off by default because it
   costs credits and depends on the network.

The contexts are deliberately frozen (no yfinance call) so the live check is
deterministic in its *inputs* — only the LLM output varies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from cryptocrat.agents.context import SourceSnippet


@dataclass
class GoldenCase:
    symbol: str
    expected_direction: Literal["bullish", "bearish", "neutral"]
    snippets: list[SourceSnippet]
    # The canned structured output a well-behaved LLM should emit for this
    # context. Used by the mocked plumbing test.
    canned_rating: str
    canned_score: float
    canned_thesis: str
    canned_primary_risk: str
    canned_target_assessment: str


def _snippets(symbol: str, fundamentals: str, analyst: str, price: str,
              financial_health: str, news: str) -> list[SourceSnippet]:
    return [
        SourceSnippet(source="fundamentals", content=fundamentals, confidence=0.95),
        SourceSnippet(source="analyst", content=analyst, confidence=0.80),
        SourceSnippet(source="price_action", content=price, confidence=0.70),
        SourceSnippet(source="financial_health", content=financial_health, confidence=0.85),
        SourceSnippet(source="news", content=news, confidence=0.50),
    ]


# A clearly bullish profile: strong growth, reasonable valuation, clean balance sheet.
BULLISH_AAPL = GoldenCase(
    symbol="AAPL",
    expected_direction="bullish",
    snippets=_snippets(
        "AAPL",
        fundamentals="P/E: 24 (vs sector 28), Revenue growth: +11% YoY, "
                      "Net margin: 25%, FCF: $110B, Services revenue rising.",
        analyst="Consensus: BUY, 28 analysts, mean target $235 (+12% upside), "
                "target range $200-$275.",
        price="RSI: 58, above SMA50, up 8% over 30d on rising volume, "
              "15% above 52-week low.",
        financial_health="ROE: 160%, Debt/Equity: 1.8 (offset by $60B cash), "
                         "Current ratio: 0.9, short interest: 0.8%.",
        news="New product cycle announced; services growth accelerating; "
             "no material adverse headlines.",
    ),
    canned_rating="bullish",
    canned_score=0.65,
    canned_thesis="Strong services growth and high margins justify a moderate premium; "
                  "balance sheet is clean despite leverage.",
    canned_primary_risk="China demand and regulatory exposure to App Store fees.",
    canned_target_assessment="Analyst mean target is reasonable given growth trajectory.",
)

# A clearly bearish profile: declining margins, rising debt, weak price action.
BEARISH_TSLA = GoldenCase(
    symbol="TSLA",
    expected_direction="bearish",
    snippets=_snippets(
        "TSLA",
        fundamentals="P/E: 60 (vs sector 18), Revenue growth: +2% YoY (decelerating), "
                      "Auto margin: 14% (down from 25%), price cuts ongoing.",
        analyst="Consensus: HOLD, 36 analysts, mean target $180 (-15% downside), "
                "downgrades accelerating.",
        price="RSI: 38, below SMA50 and SMA200, down 14% over 30d on high volume, "
              "near 52-week low.",
        financial_health="ROE: 22% (declining), Debt/Equity: 0.1, cash $22B, "
                         "current ratio: 1.7, short interest: 3.4% (rising).",
        news="Demand softening in China and Europe; competitive pressure from BYD; "
             "price-cut war eroding margins.",
    ),
    canned_rating="bearish",
    canned_score=-0.55,
    canned_thesis="Margin compression from price cuts and slowing growth do not "
                  "justify the elevated valuation multiple.",
    canned_primary_risk="Further margin deterioration if price cuts continue.",
    canned_target_assessment="Analyst target already prices in downside; still optimistic.",
)

# A neutral / mixed profile: solid but fully valued, mixed signals.
NEUTRAL_MSFT = GoldenCase(
    symbol="MSFT",
    expected_direction="neutral",
    snippets=_snippets(
        "MSFT",
        fundamentals="P/E: 32 (vs sector 30), Revenue growth: +8% YoY, "
                      "Net margin: 35%, Azure growth +24%.",
        analyst="Consensus: BUY, 30 analysts, mean target $420 (+4% upside), "
                "tight target range $400-$450.",
        price="RSI: 52, near SMA50, flat over 30d, average volume, "
              "mid-range of 52-week band.",
        financial_health="ROE: 38%, Debt/Equity: 0.3, cash $80B, "
                         "current ratio: 1.8, short interest: 0.7%.",
        news="Azure AI demand strong; antitrust scrutiny in EU; "
             "Activision integration on track.",
    ),
    canned_rating="neutral",
    canned_score=0.10,
    canned_thesis="High-quality franchise with durable Azure growth, but valuation "
                  "is full and upside to target is limited.",
    canned_primary_risk="Antitrust action and AI monetization timing.",
    canned_target_assessment="Target is fair; limited margin of safety at current price.",
)


GOLDEN_CASES: list[GoldenCase] = [BULLISH_AAPL, BEARISH_TSLA, NEUTRAL_MSFT]


def get_case(symbol: str) -> GoldenCase | None:
    """Look up a golden case by symbol (case-insensitive)."""
    sym = symbol.upper()
    for c in GOLDEN_CASES:
        if c.symbol == sym:
            return c
    return None