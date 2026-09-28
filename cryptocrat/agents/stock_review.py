"""Stock review agent — LLM-driven fundamental + sentiment analysis for equities.

Adapted from the crypto SentimentAgent but uses REAL yfinance data
(fundamentals, analyst ratings, price action, financial health, news)
instead of simulated sources.

Output: bullish / bearish / neutral with confidence, reasoning, and
a structured rating suitable for the trading engine.

The LLM call goes through :mod:`cryptocrat.agents.llm` (temperature 0,
JSON mode, Pydantic-validated) so the rating is deterministic and the
output is structured at the schema boundary rather than regex-parsed.
``_parse_output`` is kept as a fallback for the legacy prose format, used
only if a structured call degrades to freeform text.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Literal

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import StockReviewOutput
from cryptocrat.agents.stock_context import StockSourceRetriever
from cryptocrat.agents.context import SourceSnippet

log = logging.getLogger(__name__)


class StockReviewAgent:
    """RAG-based stock analyst using real fundamentals from yfinance."""

    SYSTEM_PROMPT = (
        "You are a professional equity research analyst. "
        "Analyze the provided fundamentals, analyst ratings, price action, and financial health data "
        "to determine the investment outlook for the stock.\n"
        "Rules:\n"
        "1. Weigh sources by reliability: financial statements > analyst consensus > technicals > news headlines.\n"
        "2. Consider valuation (P/E, P/B) relative to growth rates — high P/E is only justified by high growth.\n"
        "3. Check balance sheet health: low debt/equity, positive net cash, strong ROE are bullish signals.\n"
        "4. Distinguish between short-term price movements and long-term fundamental trends.\n"
        "5. Output ONLY in the specified format. No extra commentary."
    )

    FALLBACK_PROMPT_ADDENDUM = (
        "\n\nOutput format (use these exact tags):\n"
        "[RATING]: bullish|bearish|neutral\n"
        "[SCORE]: a number from -1.0 to +1.0\n"
        "[THESIS]: 2-3 sentences covering bull and bear case\n"
        "[PRIMARY_RISK]: one sentence describing the main downside risk\n"
        "[TARGET_ASSESSMENT]: one sentence on whether the analyst target is reasonable"
    )

    INSTRUCTION_TEMPLATE = (
        "Instruction: Analyze the investment outlook for {symbol} based on the following real market data.\n\n"
        "{context_block}\n\n"
        "Provide: overall rating (bullish/bearish/neutral), a conviction score from -1.0 to +1.0, "
        "a 2-3 sentence thesis covering the bull and bear case, the primary downside risk, and "
        "whether the analyst price target is reasonable."
    )

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        # api_key is resolved lazily by llm.llm_* when actually calling.
        self.api_key = api_key
        self.model = model
        self.retriever = StockSourceRetriever()

    async def review(self, symbol: str) -> "StockReviewResult":
        """Run full stock review pipeline for a ticker."""
        snippets = await self.retriever.retrieve(symbol)
        context = self.retriever.format_context_block(snippets)
        prompt = self.INSTRUCTION_TEMPLATE.format(symbol=symbol.upper(), context_block=context)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            out = await llm_json(
                messages,
                StockReviewOutput,
                api_key=self.api_key,
                model=self.model,
                max_tokens=600,
            )
            return StockReviewResult.from_output(symbol.upper(), out, snippets)
        except RuntimeError as exc:
            # Degrade to freeform + legacy parser rather than hard-failing the
            # whole review run. Logged so the regression is visible.
            log.warning("StockReviewAgent JSON mode failed (%s); falling back to prose", exc)
            fallback_messages = list(messages)
            fallback_messages[1]["content"] = fallback_messages[1]["content"] + self.FALLBACK_PROMPT_ADDENDUM
            raw = await llm_chat(fallback_messages, api_key=self.api_key, model=self.model, max_tokens=600)
            parsed = self._parse_output(raw)
            return StockReviewResult(
                symbol=symbol.upper(),
                rating=parsed["rating"],
                score=parsed["score"],
                thesis=parsed["thesis"],
                primary_risk=parsed["primary_risk"],
                target_assessment=parsed["target_assessment"],
                sources=snippets,
                raw_output=raw,
            )

    def _parse_output(self, text: str) -> Dict:
        """Legacy prose parser — fallback when JSON mode degrades to text.

        Kept (and tested) so a malformed structured response still yields a
        usable result instead of crashing the review run.
        """
        import re

        rating = re.search(r"\[RATING\]:\s*(bullish|bearish|neutral)", text, re.IGNORECASE)
        score = re.search(r"\[SCORE\]:\s*([-+]?\d+\.?\d*)", text)
        thesis = re.search(r"\[THESIS\]:\s*(.+?)(?=\n\[|$)", text, re.DOTALL)
        risk = re.search(r"\[PRIMARY_RISK\]:\s*(.+?)(?=\n\[|$)", text, re.DOTALL)
        target = re.search(r"\[TARGET_ASSESSMENT\]:\s*(.+?)(?=\n\[|$)", text, re.DOTALL)
        return {
            "rating": rating.group(1).lower() if rating else "neutral",
            "score": float(score.group(1)) if score else 0.0,
            "thesis": thesis.group(1).strip() if thesis else "",
            "primary_risk": risk.group(1).strip() if risk else "",
            "target_assessment": target.group(1).strip() if target else "",
        }


class StockReviewResult:
    """Immutable result of a stock review."""

    def __init__(
        self,
        symbol: str,
        rating: Literal["bullish", "bearish", "neutral"],
        score: float,
        thesis: str,
        primary_risk: str,
        target_assessment: str,
        sources: List[SourceSnippet],
        raw_output: str = "",
    ):
        self.symbol = symbol
        self.rating = rating
        self.score = score
        self.thesis = thesis
        self.primary_risk = primary_risk
        self.target_assessment = target_assessment
        self.sources = sources
        self.raw_output = raw_output

    @classmethod
    def from_output(cls, symbol: str, out: StockReviewOutput,
                    sources: List[SourceSnippet]) -> "StockReviewResult":
        """Build a result from a validated StockReviewOutput (JSON-mode path)."""
        return cls(
            symbol=symbol,
            rating=out.rating,
            score=float(out.score),
            thesis=out.thesis,
            primary_risk=out.primary_risk,
            target_assessment=out.target_assessment,
            sources=sources,
            raw_output=out.model_dump_json(),
        )

    def __repr__(self) -> str:
        return f"StockReviewResult({self.symbol}: {self.rating} @ {self.score:+.2f})"

    def to_markdown(self) -> str:
        """Format as Markdown for Telegram digest."""
        emoji = {"bullish": "🟢", "bearish": "🔴", "neutral": "🟡"}[self.rating]
        lines = [
            f"{emoji} *{self.symbol}* — **{self.rating.upper()}** (score: {self.score:+.2f})",
            f"   📊 Thesis: {self.thesis}",
            f"   ⚠️ Primary Risk: {self.primary_risk}",
            f"   🎯 Target Assessment: {self.target_assessment}",
        ]
        return "\n".join(lines)