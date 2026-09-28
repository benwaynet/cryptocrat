"""Stock debate panel — multi-agent debate adapted for equity analysis.

Three agents with different personas debate a stock before consensus is
synthesized:
  - fundamental analyst: looks at valuation, growth, profitability
  - bear case contrarian: challenges the bull thesis, finds risks
  - technical analyst: checks price action, momentum, volume

This reduces hallucinations by forcing critique and revision, same as the
crypto debate system but with equity-specific roles and context.

Opinions are freeform prose via :func:`cryptocrat.agents.llm.llm_chat`
(temperature 0); the consensus is structured via :func:`llm_json` into a
:class:`~cryptocrat.agents.schemas.DebateConsensus`.
"""
from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import DebateConsensus

log = logging.getLogger(__name__)


@dataclass
class StockAgentOpinion:
    """Single agent's contribution to a stock debate."""

    agent_id: str
    role: Literal["fundamental_analyst", "bear_contrarian", "technical_analyst"]
    opinion: str
    confidence: float
    evidence: List[str] = field(default_factory=list)


class StockDebatePanel:
    """Run a multi-round debate among equity agents with different personas."""

    ROLES = {
        "fundamental_analyst": (
            "You are a fundamental equity analyst in the style of Warren Buffett. "
            "Focus on intrinsic value, competitive moats, ROE, profit margins, "
            "balance sheet strength, and growth vs valuation. "
            "Ask: 'Is this business undervalued relative to its earnings power?'"
        ),
        "bear_contrarian": (
            "You are a skeptical bear-case analyst. Challenge every bull thesis. "
            "Look for: overvaluation (high P/E vs growth), rising debt, "
            "declining margins, competitive threats, regulatory risk, "
            "and analyst optimism bias. Ask: 'What would make this stock drop 20%?'"
        ),
        "technical_analyst": (
            "You are a quantitative technical analyst. Focus purely on price action, "
            "momentum (RSI, SMA crossovers), volume trends, and 52-week range positioning. "
            "Ask: 'Is the price action confirming or diverging from the fundamentals?'"
        ),
    }

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, rounds: int = 2):
        # api_key is resolved lazily by llm.llm_* when actually calling.
        self.api_key = api_key
        self.model = model
        self.rounds = rounds

    async def debate(self, symbol: str, context: str) -> Dict:
        """Run debate and return consensus with audit trail.

        ``consensus`` is a :class:`DebateConsensus` (structured).
        """
        topic = f"Investment outlook for {symbol.upper()}"
        agents = [
            {"id": "a1", "role": "fundamental_analyst"},
            {"id": "a2", "role": "bear_contrarian"},
            {"id": "a3", "role": "technical_analyst"},
        ]

        opinions: List[StockAgentOpinion] = []
        for i, agent in enumerate(agents):
            if i > 0:
                await asyncio.sleep(2)
            opinions.append(await self._get_opinion(agent, topic, context, []))

        for r in range(2, self.rounds + 1):
            new_opinions = []
            for i, agent in enumerate(agents):
                if i > 0:
                    await asyncio.sleep(2)
                others = [o for o in opinions if o.agent_id != agent["id"]]
                new_opinions.append(await self._get_opinion(agent, topic, context, others))
            opinions = new_opinions

        await asyncio.sleep(2)
        consensus = await self._synthesize(topic, context, opinions)
        return {
            "symbol": symbol.upper(),
            "topic": topic,
            "rounds": self.rounds,
            "opinions": [
                {"agent_id": o.agent_id, "role": o.role, "opinion": o.opinion[:400],
                 "confidence": o.confidence, "evidence": o.evidence}
                for o in opinions
            ],
            "consensus": consensus,
        }

    async def _get_opinion(self, agent: Dict, topic: str, context: str,
                           prior: List[StockAgentOpinion]) -> StockAgentOpinion:
        system = self.ROLES[agent["role"]]
        user = f"Topic: {topic}\n\nContext (real market data):\n{context}\n\n"
        if prior:
            user += "Other agents said:\n"
            for o in prior:
                user += f"- {o.role.upper()}: {o.opinion[:300]}...\n"
            user += "\nCritique their reasoning and provide YOUR revised analysis. "
            user += "Cite specific numbers from the context. End with 'Confidence: X.X' (0.0-1.0)."
        else:
            user += "Provide your initial analysis. Cite specific numbers from the context. "
            user += "End with 'Confidence: X.X' (0.0-1.0)."

        raw = await llm_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            api_key=self.api_key, model=self.model, max_tokens=800,
        )
        return StockAgentOpinion(
            agent_id=agent["id"],
            role=agent["role"],
            opinion=raw,
            confidence=_extract_confidence(raw),
            evidence=_extract_evidence(raw),
        )

    async def _synthesize(self, topic: str, context: str,
                          opinions: List[StockAgentOpinion]) -> DebateConsensus:
        opinions_text = "\n\n".join(
            f"{o.role.upper()} (confidence {o.confidence:.2f}): {o.opinion[:400]}"
            for o in opinions
        )
        prompt = (
            f"Synthesize a FINAL consensus based on the following debate.\n\n"
            f"Topic: {topic}\n\n{opinions_text}\n\n"
            "Instructions:\n"
            "- Resolve contradictions using evidence quality (financials > technicals > sentiment).\n"
            "- State remaining uncertainties clearly.\n"
            "- Give a final rating (bullish/bearish/neutral), confidence (0.0-1.0), "
            "and a brief price-target opinion in the summary."
        )
        return await llm_json(
            [{"role": "system", "content": "You are a senior equity research lead at a top-tier hedge fund."},
             {"role": "user", "content": prompt}],
            DebateConsensus,
            api_key=self.api_key, model=self.model, max_tokens=800,
        )


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _extract_confidence(text: str) -> float:
    m = re.search(r"[Cc]onfidence[:\s]+(\d+\.?\d*)", text)
    if m:
        v = float(m.group(1))
        return min(v, 1.0) if v <= 1.0 else v / 100.0
    return 0.5


def _extract_evidence(text: str) -> List[str]:
    return re.findall(r"[\*\-]\s*(.+?)(?=\n[\*\-]|\n\n|$)", text)[:5]