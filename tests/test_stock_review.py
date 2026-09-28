"""Tests for the stock review system — context retriever, review agent, debate panel, runner."""
import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from cryptocrat.stock_review import _is_stock, _get_stock_symbols, format_review_markdown
from cryptocrat.agents.stock_context import StockSourceRetriever, STOCK_SOURCE_WEIGHTS
from cryptocrat.agents.stock_review import StockReviewAgent, StockReviewResult
from cryptocrat.agents.stock_debate import StockDebatePanel, StockAgentOpinion, _extract_confidence, _extract_evidence
from cryptocrat.agents.context import SourceSnippet
from cryptocrat.utils.config import load_config, StockReviewConfig


# ------------------------------------------------------------------ #
# _is_stock / _get_stock_symbols
# ------------------------------------------------------------------ #

class TestIsStock:
    def test_known_stocks(self):
        assert _is_stock("AAPL") is True
        assert _is_stock("MSFT") is True
        assert _is_stock("GOOGL") is True
        assert _is_stock("NVDA") is True

    def test_known_crypto(self):
        assert _is_stock("BTC") is False
        assert _is_stock("ETH") is False
        assert _is_stock("SOL") is False

    def test_lowercase_treated_as_stock(self):
        """Lowercase tickers are uppercased by _is_stock, so 'aapl' → AAPL → stock."""
        assert _is_stock("aapl") is True

    def test_usd_suffix_not_stock(self):
        assert _is_stock("BTC-USD") is False


class TestGetStockSymbols:
    def test_filters_crypto_from_universe(self):
        cfg = MagicMock()
        cfg.universe = ["BTC", "ETH", "AAPL", "MSFT", "GOOGL"]
        stocks = _get_stock_symbols(cfg)
        assert "AAPL" in stocks
        assert "MSFT" in stocks
        assert "BTC" not in stocks
        assert "ETH" not in stocks

    def test_empty_universe(self):
        cfg = MagicMock()
        cfg.universe = []
        assert _get_stock_symbols(cfg) == []


# ------------------------------------------------------------------ #
# StockSourceRetriever
# ------------------------------------------------------------------ #

class TestStockSourceRetriever:
    def test_source_weights_sum(self):
        """Weights should sum to ~1.0 for ranked confidence."""
        total = sum(STOCK_SOURCE_WEIGHTS.values())
        assert 0.9 <= total <= 1.1

    def test_format_context_block(self):
        retriever = StockSourceRetriever()
        snippets = [
            SourceSnippet(source="fundamentals", content="P/E: 30, Revenue: $100B"),
            SourceSnippet(source="analyst", content="Rating: BUY, Target: $150"),
        ]
        block = retriever.format_context_block(snippets)
        assert "STOCK FUNDAMENTALS CONTEXT" in block
        assert "FUNDAMENTALS" in block
        assert "ANALYST" in block
        assert "P/E: 30" in block

    def test_format_context_block_empty(self):
        retriever = StockSourceRetriever()
        block = retriever.format_context_block([])
        assert "STOCK FUNDAMENTALS CONTEXT" in block


# ------------------------------------------------------------------ #
# StockReviewAgent
# ------------------------------------------------------------------ #

class TestStockReviewAgent:
    def test_parse_output_full(self):
        agent = StockReviewAgent.__new__(StockReviewAgent)
        text = (
            "[RATING]: bullish\n"
            "[SCORE]: 0.75\n"
            "[THESIS]: Strong revenue growth and expanding margins.\n"
            "[PRIMARY_RISK]: High valuation multiples.\n"
            "[TARGET_ASSESSMENT]: Analyst target is reasonable."
        )
        parsed = agent._parse_output(text)
        assert parsed["rating"] == "bullish"
        assert parsed["score"] == 0.75
        assert "Strong revenue growth" in parsed["thesis"]
        assert "High valuation" in parsed["primary_risk"]
        assert "reasonable" in parsed["target_assessment"]

    def test_parse_output_bearish(self):
        agent = StockReviewAgent.__new__(StockReviewAgent)
        text = (
            "[RATING]: bearish\n"
            "[SCORE]: -0.60\n"
            "[THESIS]: Declining margins and rising debt.\n"
            "[PRIMARY_RISK]: Further margin compression.\n"
            "[TARGET_ASSESSMENT]: Target too optimistic."
        )
        parsed = agent._parse_output(text)
        assert parsed["rating"] == "bearish"
        assert parsed["score"] == -0.60

    def test_parse_output_malformed_defaults_neutral(self):
        agent = StockReviewAgent.__new__(StockReviewAgent)
        parsed = agent._parse_output("no structured output here")
        assert parsed["rating"] == "neutral"
        assert parsed["score"] == 0.0


class TestStockReviewResult:
    def test_to_markdown_bullish(self):
        result = StockReviewResult(
            symbol="AAPL", rating="bullish", score=0.65,
            thesis="Strong fundamentals", primary_risk="Valuation",
            target_assessment="Reasonable", sources=[],
        )
        md = result.to_markdown()
        assert "AAPL" in md
        assert "BULLISH" in md
        assert "🟢" in md
        assert "Strong fundamentals" in md

    def test_to_markdown_bearish(self):
        result = StockReviewResult(
            symbol="TSLA", rating="bearish", score=-0.5,
            thesis="Overvalued", primary_risk="Competition",
            target_assessment="Too high", sources=[],
        )
        md = result.to_markdown()
        assert "🔴" in md
        assert "BEARISH" in md

    def test_repr(self):
        result = StockReviewResult(
            symbol="MSFT", rating="neutral", score=0.0,
            thesis="", primary_risk="", target_assessment="", sources=[],
        )
        assert "MSFT" in repr(result)
        assert "neutral" in repr(result)


# ------------------------------------------------------------------ #
# StockDebatePanel helpers
# ------------------------------------------------------------------ #

class TestDebateHelpers:
    def test_extract_confidence_explicit(self):
        text = "Analysis complete. Confidence: 0.85"
        assert _extract_confidence(text) == 0.85

    def test_extract_confidence_percentage(self):
        text = "Confidence: 75"
        assert _extract_confidence(text) == 0.75

    def test_extract_confidence_missing(self):
        assert _extract_confidence("no confidence mentioned") == 0.5

    def test_extract_evidence_list(self):
        text = "- P/E ratio is 30\n- Revenue growing 20%\n- Strong margins"
        evidence = _extract_evidence(text)
        assert len(evidence) == 3
        assert "P/E" in evidence[0]

    def test_extract_evidence_empty(self):
        assert _extract_evidence("no bullet points here") == []


# ------------------------------------------------------------------ #
# format_review_markdown
# ------------------------------------------------------------------ #

class TestFormatReviewMarkdown:
    def test_single_stock(self):
        results = [{
            "review": StockReviewResult(
                symbol="AAPL", rating="bullish", score=0.65,
                thesis="Strong", primary_risk="Valuation",
                target_assessment="OK", sources=[],
            ),
            "debate": None,
        }]
        md = format_review_markdown(results, "2026-06-27")
        assert "Cryptocrat Stock Review" in md
        assert "AAPL" in md
        assert "BULLISH" in md

    def test_empty_results(self):
        md = format_review_markdown([], "2026-06-27")
        assert "No stock symbols" in md

    def test_with_debate(self):
        from cryptocrat.agents.schemas import DebateConsensus
        results = [{
            "review": StockReviewResult(
                symbol="MSFT", rating="neutral", score=0.0,
                thesis="Mixed", primary_risk="Competition",
                target_assessment="Fair", sources=[],
            ),
            "debate": {
                "symbol": "MSFT",
                "topic": "Investment outlook for MSFT",
                "rounds": 2,
                "opinions": [
                    {"agent_id": "a1", "role": "fundamental_analyst",
                     "opinion": "Bullish on Azure growth", "confidence": 0.80, "evidence": ["Revenue up"]},
                ],
                "consensus": DebateConsensus(
                    rating="neutral", confidence=0.70,
                    summary="Neutral long-term; Azure growth offset by competition risk.",
                    uncertainties=["AI monetization timeline"],
                ),
            },
        }]
        md = format_review_markdown(results, "2026-06-27")
        assert "Debate Consensus" in md
        assert "NEUTRAL" in md
        assert "Azure growth" in md
        assert "AI monetization" in md


# ------------------------------------------------------------------ #
# Config
# ------------------------------------------------------------------ #

class TestStockReviewConfig:
    def test_defaults(self):
        cfg = StockReviewConfig()
        assert cfg.enabled is True
        assert cfg.symbols == []
        assert cfg.debate is False
        assert cfg.telegram is True
        assert cfg.mode == "screener"
        assert cfg.top_n == 8

    def test_loads_from_yaml(self):
        cfg = load_config("config.yaml")
        assert cfg.stock_review.enabled is True
        assert "AAPL" in cfg.stock_review.symbols
        assert cfg.stock_review.telegram is True
        assert cfg.stock_review.mode == "screener"
        assert cfg.stock_review.top_n == 8
        assert cfg.crypto_review.enabled is True
        assert cfg.crypto_review.top_n == 10


# ------------------------------------------------------------------ #
# Stock Screener Agent
# ------------------------------------------------------------------ #

class TestStockScreenerAgent:
    def test_quantitative_score_value(self):
        """Value-focused candidate should score well."""
        from cryptocrat.agents.stock_screener import StockMarketDataFetcher
        fetcher = StockMarketDataFetcher.__new__(StockMarketDataFetcher)
        candidate = {
            "pe_ratio": 12.0,
            "forward_pe": 10.0,
            "peg_ratio": 0.8,
            "price_to_book": 1.5,
            "revenue_growth": 15.0,
            "eps_growth": 20.0,
            "rsi_14": 50.0,
            "change_1m": 8.0,
            "roe": 25.0,
            "debt_equity": 0.5,
            "profit_margin": 25.0,
            "target_upside": 20.0,
            "analyst_rating": "buy",
            "sector": "Technology",
            "volume_24h": None,
        }
        score = fetcher._quantitative_score(candidate, {})
        assert score >= 60, f"Good value candidate should score >= 60, got {score}"

    def test_quantitative_score_poor(self):
        """Poor candidate should score lower."""
        from cryptocrat.agents.stock_screener import StockMarketDataFetcher
        fetcher = StockMarketDataFetcher.__new__(StockMarketDataFetcher)
        candidate = {
            "pe_ratio": 80.0,
            "peg_ratio": 5.0,
            "revenue_growth": -5.0,
            "eps_growth": -15.0,
            "rsi_14": 78.0,
            "change_1m": -12.0,
            "roe": 5.0,
            "debt_equity": 4.0,
            "profit_margin": 3.0,
            "analyst_rating": "sell",
            "sector": "Real Estate",
        }
        score = fetcher._quantitative_score(candidate, {"XLRE": {"sector": "Real Estate", "change_pct": -5.0}})
        assert score < 50, f"Poor candidate should score < 50, got {score}"

    def test_quantitative_score_baseline(self):
        """Minimal candidate should get baseline score around 40."""
        from cryptocrat.agents.stock_screener import StockMarketDataFetcher
        fetcher = StockMarketDataFetcher.__new__(StockMarketDataFetcher)
        candidate = {"symbol": "UNKNOWN"}
        score = fetcher._quantitative_score(candidate, {})
        assert 30 <= score <= 50, f"Minimal candidate should score 30-50, got {score}"


class TestStockScreenerFormat:
    def test_format_screener_markdown(self):
        from cryptocrat.stock_review import format_screener_markdown
        from cryptocrat.agents.schemas import StockScreenerOutput, StockCandidate

        result = StockScreenerOutput(
            market_overview="S&P 500 up 1.2% this week.",
            candidates=[
                StockCandidate(
                    symbol="NVDA", name="NVIDIA Corporation", sector="Technology",
                    market_cap=3e12, price=800.0, score=82.0,
                    catalyst="AI infrastructure spending accelerating",
                    risk_flag="High P/E multiple vulnerable to growth slowdown",
                    valuation_signal="overvalued", momentum_signal="bullish",
                ),
            ],
            sectors_favorable=["Technology", "Health Care"],
            sectors_unfavorable=["Utilities", "Real Estate"],
            strategy_note="Rotate into quality growth.",
        )
        md = format_screener_markdown(result, {})
        assert "Stock Screener" in md
        assert "NVDA" in md
        assert "AI infrastructure" in md
        assert "Technology" in md
        assert "Rotate into quality" in md

    def test_format_screener_markdown_empty(self):
        from cryptocrat.stock_review import format_screener_markdown
        from cryptocrat.agents.schemas import StockScreenerOutput

        result = StockScreenerOutput(
            market_overview="Market data unavailable.",
            candidates=[],
            sectors_favorable=[],
            sectors_unfavorable=[],
        )
        md = format_screener_markdown(result, {})
        assert "No candidates" in md


# ------------------------------------------------------------------ #
# Crypto Scanner Agent
# ------------------------------------------------------------------ #

class TestCryptoScannerFormat:
    def test_format_crypto_scanner_markdown(self):
        from cryptocrat.crypto_review import format_crypto_scanner_markdown
        from cryptocrat.agents.schemas import CryptoScannerOutput, CryptoCandidate

        result = CryptoScannerOutput(
            market_overview="Total crypto market cap: $2.5T.",
            candidates=[
                CryptoCandidate(
                    symbol="SOL", price=150.0, change_24h=5.2,
                    volume_24h=2e9, funding_rate=0.0001,
                    oi_change=3.5, score=68.0,
                    catalyst="DeFi TVL surging",
                    risk_flag="Network congestion during peak usage",
                ),
            ],
            btc_dominance_trend="rising",
            risk_environment="risk-on",
        )
        md = format_crypto_scanner_markdown(result, {})
        assert "Crypto Scanner" in md
        assert "SOL" in md
        assert "DeFi TVL" in md
        assert "rising" in md.lower()
        assert "risk-on" in md.lower()

    def test_crypto_candidate_scoring(self):
        from cryptocrat.agents.crypto_scanner import CryptoMarketDataFetcher
        fetcher = CryptoMarketDataFetcher.__new__(CryptoMarketDataFetcher)
        # High-volume, positive momentum
        good = {"volume_24h": 5e9, "change_24h": 5.0, "change_7d": 10.0, "rsi_14": 55.0, "rank": 3}
        score_good = fetcher._quantitative_score(good)
        # Low-volume, negative momentum
        bad = {"volume_24h": 5e6, "change_24h": -8.0, "change_7d": -15.0, "rsi_14": 25.0, "rank": 150}
        score_bad = fetcher._quantitative_score(bad)
        assert score_good > score_bad, f"Good candidate ({score_good}) should score higher than bad ({score_bad})"