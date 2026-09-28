"""Sentiment agent — adapted from FinGPT instruct-FinGPT pattern.

Uses a language model (Ollama Cloud by default) to classify market sentiment for a
given asset based on multi-source context retrieved by `CryptoSourceRetriever`.

Output: bullish / bearish / neutral with a confidence score and reasoning.

Goes through :mod:`cryptocrat.agents.llm` (temperature 0, JSON mode,
Pydantic-validated via :class:`SentimentOutput`) for deterministic,
structured output.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Literal

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import SentimentOutput
from cryptocrat.agents.context import CryptoSourceRetriever, SourceSnippet

log = logging.getLogger(__name__)


class SentimentAgent:
    """RAG-based sentiment classifier for crypto assets."""

    SYSTEM_PROMPT = (
        "You are a crypto market sentiment analyst. "
        "Analyze the provided multi-source context and determine overall sentiment.\n"
        "Rules:\n"
        "1. Weigh sources by credibility: on-chain data > official news > social media rumors.\n"
        "2. Distinguish between short-term noise and structural signals.\n"
        "3. Output ONLY in the specified format. No extra commentary."
    )

    INSTRUCTION_TEMPLATE = (
        "Instruction: Analyze the aggregated market sentiment for {asset} based on the following context.\n\n"
        "{context_block}\n\n"
        "Provide: overall sentiment (bullish/bearish/neutral), a score from -1.0 (strongly bearish) "
        "to +1.0 (strongly bullish), and 2-3 sentences of reasoning."
    )

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        # api_key is resolved lazily by llm.llm_* when actually calling.
        self.api_key = api_key
        self.model = model
        self.retriever = CryptoSourceRetriever()

    async def classify(self, asset: str) -> "SentimentResult":
        """Run full RAG sentiment pipeline for an asset."""
        snippets = await self.retriever.retrieve(asset)
        context = self.retriever.format_context_block(snippets)
        prompt = self.INSTRUCTION_TEMPLATE.format(asset=asset.upper(), context_block=context)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            out = await llm_json(
                messages, SentimentOutput, api_key=self.api_key, model=self.model, max_tokens=512
            )
            return SentimentResult(
                asset=asset.upper(),
                sentiment=out.sentiment,
                score=float(out.score),
                reasoning=out.reasoning,
                sources=snippets,
            )
        except RuntimeError as exc:
            log.warning("SentimentAgent JSON mode failed (%s); falling back to prose", exc)
            raw = await llm_chat(messages, api_key=self.api_key, model=self.model, max_tokens=512)
            parsed = self._parse_output(raw)
            return SentimentResult(
                asset=asset.upper(),
                sentiment=parsed["sentiment"],
                score=parsed["score"],
                reasoning=parsed["reasoning"],
                sources=snippets,
            )

    def _parse_output(self, text: str) -> Dict:
        """Legacy prose parser — fallback when JSON mode degrades to text."""
        import re

        sent = re.search(r"\[SENTIMENT\]:\s*(bullish|bearish|neutral)", text, re.IGNORECASE)
        score = re.search(r"\[SCORE\]:\s*([-+]?\d+\.?\d*)", text)
        reason = re.search(r"\[REASONING\]:\s*(.+?)(?=\n\[|$)", text, re.DOTALL)
        return {
            "sentiment": sent.group(1).lower() if sent else "neutral",
            "score": float(score.group(1)) if score else 0.0,
            "reasoning": reason.group(1).strip() if reason else text[:200],
        }


class SentimentResult:
    """Immutable result of a sentiment classification."""

    def __init__(self, asset: str, sentiment: Literal["bullish", "bearish", "neutral"],
                 score: float, reasoning: str, sources: List[SourceSnippet]):
        self.asset = asset
        self.sentiment = sentiment
        self.score = score
        self.reasoning = reasoning
        self.sources = sources

    def __repr__(self) -> str:
        return f"SentimentResult({self.asset}: {self.sentiment} @ {self.score:+.2f})"
