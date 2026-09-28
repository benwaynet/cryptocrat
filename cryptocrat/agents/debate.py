"""Multi-agent debate system — adapted from FinGPT_MultiAgentsRAG.

Three agents with different roles debate a market topic before a consensus
is synthesized.  This reduces hallucinations by forcing critique and revision.

Agent opinions are intentionally freeform prose (routed through
:func:`cryptocrat.agents.llm.llm_chat` at temperature 0 for determinism);
the final consensus is structured via :func:`llm_json` into a
:class:`~cryptocrat.agents.schemas.DebateConsensus` so callers don't
regex-parse ``[RATING]: ...`` out of prose.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Literal

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import DebateConsensus

log = logging.getLogger(__name__)


@dataclass
class AgentOpinion:
    """Single agent's contribution to a debate."""

    agent_id: str
    role: Literal["analyst", "contrarian", "fact_checker"]
    opinion: str
    confidence: float
    evidence: List[str] = field(default_factory=list)


class DebatePanel:
    """Run a multi-round debate among agents with different personas."""

    ROLES = {
        "analyst": (
            "You are a bullish crypto analyst. Look for growth catalysts, "
            "adoption metrics, and undervalued fundamentals."
        ),
        "contrarian": (
            "You are a skeptical contrarian. Challenge hype, look for risks, "
            "regulatory threats, and selling pressure."
        ),
        "fact_checker": (
            "You are a rigorous fact-checker. Verify claims against on-chain "
            "data and known facts. Flag unsupported assertions."
        ),
    }

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL, rounds: int = 2):
        # api_key is resolved lazily by llm.llm_* when actually calling.
        self.api_key = api_key
        self.model = model
        self.rounds = rounds

    async def debate(self, topic: str, context: str) -> Dict:
        """Run debate and return consensus with audit trail.

        ``consensus`` is a :class:`DebateConsensus` (structured), not a prose
        string. Callers reading the old prose format should use
        ``consensus.summary`` / ``consensus.rating``.
        """
        agents = [
            {"id": "a1", "role": "analyst"},
            {"id": "a2", "role": "contrarian"},
            {"id": "a3", "role": "fact_checker"},
        ]

        opinions: List[AgentOpinion] = []
        for agent in agents:
            opinions.append(await self._get_opinion(agent, topic, context, []))

        for _ in range(2, self.rounds + 1):
            new_opinions = []
            for agent in agents:
                others = [o for o in opinions if o.agent_id != agent["id"]]
                new_opinions.append(await self._get_opinion(agent, topic, context, others))
            opinions = new_opinions

        consensus = await self._synthesize(topic, context, opinions)
        return {
            "topic": topic,
            "rounds": self.rounds,
            "opinions": [
                {"agent_id": o.agent_id, "role": o.role, "opinion": o.opinion[:300],
                 "confidence": o.confidence, "evidence": o.evidence}
                for o in opinions
            ],
            "consensus": consensus,
        }

    async def _get_opinion(self, agent: Dict, topic: str, context: str,
                          prior: List[AgentOpinion]) -> AgentOpinion:
        system = self.ROLES[agent["role"]]
        user = f"Topic: {topic}\n\nContext:\n{context}\n\n"
        if prior:
            user += "Other agents said:\n"
            for o in prior:
                user += f"- {o.role.upper()}: {o.opinion[:250]}...\n"
            user += "\nCritique their reasoning and provide YOUR revised analysis."
        else:
            user += "Provide your initial analysis."

        raw = await llm_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            api_key=self.api_key, model=self.model, max_tokens=700,
        )
        return AgentOpinion(
            agent_id=agent["id"],
            role=agent["role"],
            opinion=raw,
            confidence=_extract_confidence(raw),
            evidence=_extract_evidence(raw),
        )

    async def _synthesize(self, topic: str, context: str,
                          opinions: List[AgentOpinion]) -> DebateConsensus:
        opinions_text = "\n\n".join(
            f"{o.role.upper()} (confidence {o.confidence:.2f}): {o.opinion[:300]}"
            for o in opinions
        )
        prompt = (
            f"Synthesize a FINAL consensus based on the following debates.\n\n"
            f"Topic: {topic}\n\n{opinions_text}\n\n"
            "Instructions:\n"
            "- Resolve contradictions using evidence quality (on-chain > news > rumor).\n"
            "- State remaining uncertainties clearly.\n"
            "- Give a final rating (bullish/bearish/neutral) and confidence (0.0-1.0)."
        )
        return await llm_json(
            [{"role": "system", "content": "You are a senior crypto research lead."},
             {"role": "user", "content": prompt}],
            DebateConsensus,
            api_key=self.api_key, model=self.model, max_tokens=700,
        )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _extract_confidence(text: str) -> float:
    m = re.search(r"confidence[:\s]+(\d+\.?\d*)", text, re.IGNORECASE)
    if m:
        v = float(m.group(1))
        return min(v, 1.0) if v <= 1.0 else v / 100.0
    return 0.5


def _extract_evidence(text: str) -> List[str]:
    return re.findall(r"[\*\-]\s*(.+?)(?=\n[\*\-]|\n\n|$)", text)[:5]
