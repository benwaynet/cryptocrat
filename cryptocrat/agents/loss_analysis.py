"""Batch LLM analysis of losing trades (Item 1 from the r/ai_trading review).

Instead of giving the LLM the trade button, we use it where it's actually
useful: post-hoc pattern-finding across closed losing positions.  This is
the "I analyzed 100 of my losing trades with AI" pattern — feed the
``reflections`` rows for losing trades to Ollama Cloud and get back structured,
testable adjustments.

This is a *batch* tool run via ``python -m cryptocrat.digest --analyze-losses``,
deliberately decoupled from the hot trading loop.  Per-trade heuristic lessons
in ``main._log_reflection`` stay as they are (cheap, synchronous, safe); this
module layers an LLM summary on top of them periodically.

Goes through :mod:`cryptocrat.agents.llm` (temperature 0, JSON mode,
Pydantic-validated via :class:`~cryptocrat.agents.schemas.LossAnalysis`).
"""
from __future__ import annotations

import logging
from typing import Dict, List

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_json, llm_chat
from cryptocrat.agents.schemas import LossAnalysis

log = logging.getLogger(__name__)


class LossAnalyzer:
    """Analyze a batch of losing reflection rows and return structured findings."""

    SYSTEM_PROMPT = (
        "You are a quantitative trading coach reviewing a trader's recent LOSING trades. "
        "Your job is to find recurring failure patterns and propose concrete, testable "
        "adjustments — not to console or hype.\n"
        "Rules:\n"
        "1. Base every claim on the provided trade data. Cite strategies/symbols/reasons.\n"
        "2. Distinguish 'bad luck' (one-off stop-out in a winning system) from 'bad process' "
        "(repeated entries on the same failing setup).\n"
        "3. Suggested adjustments must be specific and testable (e.g. 'widen ATR stop mult "
        "from 2.0 to 2.5 on mean_reversion', 'disable donchian_breakout on BTC in low-ADX regimes').\n"
        "4. If there is no clear pattern in a small sample, say so — do not invent one."
    )

    INSTRUCTION_TEMPLATE = (
        "Instruction: Analyze the following {n} losing {trades_word} (most recent first) "
        "and identify recurring failure patterns.\n\n"
        "{trades_block}\n\n"
        "Provide: a 2-3 sentence summary, a list of recurring patterns, the worst "
        "strategy and worst symbol (if any stand out), and specific testable adjustments."
    )

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        # api_key is resolved lazily by llm.llm_* when actually calling.
        self.api_key = api_key
        self.model = model

    def _format_trades(self, losers: List[Dict]) -> str:
        """Render losing reflection rows into a compact text block for the prompt."""
        if not losers:
            return "(no losing trades)"
        lines = []
        for r in losers:
            lines.append(
                f"- {r.get('strategy','?')} | {r.get('symbol','?')} | {r.get('side','?')} | "
                f"reason={r.get('reason','?')} | pnl=${r.get('pnl_usd', 0):+.4f} "
                f"({r.get('pnl_pct', 0):+.2f}%) | streak_before={r.get('streak_before', 0)} | "
                f"entry={r.get('entry_price', 0):.4f} exit={r.get('exit_price', 0):.4f} | "
                f"lesson: {r.get('lesson', '')}"
            )
        return "\n".join(lines)

    def build_messages(self, losers: List[Dict]) -> List[Dict]:
        """Build the chat messages for a given set of losing trades.

        Exposed so tests can assert the prompt contains the trade data without
        making an API call.
        """
        n = len(losers)
        prompt = self.INSTRUCTION_TEMPLATE.format(
            n=n, trades_word="trade" if n == 1 else "trades",
            trades_block=self._format_trades(losers),
        )
        return [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

    async def analyze(self, losers: List[Dict]) -> LossAnalysis | None:
        """Run the analysis. Returns None if there are no losing trades to analyze."""
        if not losers:
            return None
        messages = self.build_messages(losers)
        try:
            return await llm_json(
                messages, LossAnalysis,
                api_key=self.api_key, model=self.model, max_tokens=600,
            )
        except RuntimeError as exc:
            # Degrade to freeform so a JSON hiccup doesn't kill the digest.
            log.warning("LossAnalyzer JSON mode failed (%s); falling back to prose", exc)
            raw = await llm_chat(
                messages, api_key=self.api_key, model=self.model, max_tokens=600
            )
            return LossAnalysis(summary=raw[:400])

    def to_markdown(self, analysis: LossAnalysis) -> str:
        """Render a LossAnalysis as a Telegram-ready Markdown section."""
        lines = ["🔬 *Loss analysis* (recent losing trades):"]
        lines.append(f"   _{analysis.summary}_")
        if analysis.patterns:
            lines.append("   *Patterns:*")
            for p in analysis.patterns:
                lines.append(f"      • {p}")
        if analysis.worst_strategy or analysis.worst_symbol:
            bits = []
            if analysis.worst_strategy:
                bits.append(f"worst strategy: `{analysis.worst_strategy}`")
            if analysis.worst_symbol:
                bits.append(f"worst symbol: `{analysis.worst_symbol}`")
            lines.append("   " + " · ".join(bits))
        if analysis.suggested_adjustments:
            lines.append("   *Suggested adjustments:*")
            for a in analysis.suggested_adjustments:
                lines.append(f"      → {a}")
        return "\n".join(lines)