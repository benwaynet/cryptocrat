"""Multi-source context retriever — adapted from FinGPT RAG.

Retrieves and ranks market context from multiple sources for sentiment analysis
and agent debate.  Simulated sources by default; swap in real APIs for prod.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List


@dataclass
class SourceSnippet:
    """A piece of retrieved context from a single source."""

    source: str                      # e.g. "twitter", "on_chain", "news"
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    confidence: float = 0.0          # retrieval confidence score
    metadata: Dict = field(default_factory=dict)


class CryptoSourceRetriever:
    """Fetch context snippets from multiple sources for a given asset."""

    # Source credibility weights (on-chain > news > social)
    SOURCE_WEIGHTS = {
        "on_chain": 0.30,
        "news": 0.25,
        "twitter": 0.20,
        "telegram": 0.15,
        "reddit": 0.10,
    }

    async def retrieve(self, asset: str, query: str = "", max_snippets: int = 10) -> List[SourceSnippet]:
        """Retrieve ranked snippets from all sources."""
        tasks = [
            self._fetch_twitter(asset, query),
            self._fetch_onchain(asset),
            self._fetch_news(asset),
            self._fetch_telegram(asset),
            self._fetch_reddit(asset),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        snippets: List[SourceSnippet] = []
        for src_list in results:
            if isinstance(src_list, list):
                snippets.extend(src_list)

        for s in snippets:
            s.confidence = self.SOURCE_WEIGHTS.get(s.source, 0.05)

        snippets.sort(key=lambda x: x.confidence, reverse=True)
        return snippets[:max_snippets]

    def format_context_block(self, snippets: List[SourceSnippet]) -> str:
        """Format snippets into an LLM-ready context block."""
        lines = ["=== MULTI-SOURCE CONTEXT ==="]
        for i, s in enumerate(snippets, 1):
            lines.append(f"[{i}] {s.source.upper()} | confidence={s.confidence:.2f}")
            lines.append(f"    {s.content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Source fetchers — simulated. Replace with real APIs in production.
    # ------------------------------------------------------------------

    async def _fetch_twitter(self, asset: str, query: str) -> List[SourceSnippet]:
        # TODO: wire LunarCrush / X API v2
        return [
            SourceSnippet("twitter", f"${asset.upper()} breaking resistance, whale wallets accumulating. Volume up 40%."),
            SourceSnippet("twitter", f"Some ${asset.upper()} shorts getting liquidated on Binance. Funding rate negative."),
        ]

    async def _fetch_onchain(self, asset: str) -> List[SourceSnippet]:
        # TODO: wire Glassnode / Arkham / Dune
        return [
            SourceSnippet("on_chain", f"{asset.upper()} exchange reserves dropped 12% in 7d. Net outflow signals holding."),
            SourceSnippet("on_chain", f"Large {asset.upper()} transfer to Coinbase institutional wallet detected 2h ago."),
        ]

    async def _fetch_news(self, asset: str) -> List[SourceSnippet]:
        # TODO: wire CryptoPanic RSS / CoinDesk API
        return [
            SourceSnippet("news", f"SEC approves spot {asset.upper()} ETF amendment. Trading expected next week."),
            SourceSnippet("news", f"Macro headwinds: DXY rising, risk-off sentiment across commodities."),
        ]

    async def _fetch_telegram(self, asset: str) -> List[SourceSnippet]:
        # TODO: wire Telegram bot monitoring
        return [
            SourceSnippet("telegram", f"Alpha leak: {asset.upper()} launching L2 scaling solution testnet Monday."),
        ]

    async def _fetch_reddit(self, asset: str) -> List[SourceSnippet]:
        # TODO: wire Reddit / PRAW
        return [
            SourceSnippet("reddit", f"r/{asset.upper()} daily: mixed feelings, but dev activity on GitHub increasing."),
        ]
