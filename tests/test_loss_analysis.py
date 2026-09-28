"""Tests for the LLM loss-analysis pipeline (Item 1).

Covers: prompt building, structured-output mapping, prose fallback,
markdown rendering, the StateDB losing-reflection query, and the
``digest --analyze-losses`` integration.  All offline — LLM is mocked.
"""
import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from cryptocrat.agents.llm import DEFAULT_MODEL
from cryptocrat.agents.loss_analysis import LossAnalyzer
from cryptocrat.agents.schemas import LossAnalysis
from cryptocrat.data.state import StateDB
from cryptocrat.digest import build_loss_analysis_section


# ------------------------------------------------------------------ #
# Prompt building
# ------------------------------------------------------------------ #

class TestLossAnalyzerPrompt:
    def _loser(self, **over):
        base = dict(
            strategy="mean_reversion", symbol="ETH", side="long",
            reason="stop_hit", pnl_usd=-0.12, pnl_pct=-1.2,
            streak_before=-2, entry_price=3000.0, exit_price=2960.0,
            lesson="Stop too tight.",
        )
        base.update(over)
        return base

    def test_format_trades_renders_rows(self):
        a = LossAnalyzer(api_key="dummy")
        block = a._format_trades([self._loser(), self._loser(symbol="BTC")])
        assert "mean_reversion" in block
        assert "ETH" in block and "BTC" in block
        assert "stop_hit" in block
        assert "Stop too tight." in block

    def test_format_trades_empty(self):
        assert LossAnalyzer(api_key="dummy")._format_trades([]) == "(no losing trades)"

    def test_build_messages_contains_trade_data(self):
        a = LossAnalyzer(api_key="dummy")
        losers = [self._loser(strategy="donchian_breakout", symbol="BTC")]
        msgs = a.build_messages(losers)
        assert msgs[0]["role"] == "system"
        assert "donchian_breakout" in msgs[1]["content"]
        assert "BTC" in msgs[1]["content"]
        assert "1 losing trade" in msgs[1]["content"]  # n is rendered

    def test_build_messages_count(self):
        a = LossAnalyzer(api_key="dummy")
        msgs = a.build_messages([self._loser(), self._loser(), self._loser()])
        assert "3 losing trades" in msgs[1]["content"]


# ------------------------------------------------------------------ #
# Analyze (mocked LLM)
# ------------------------------------------------------------------ #

class TestLossAnalyzerAnalyze:
    def test_empty_returns_none(self):
        assert asyncio.run(LossAnalyzer(api_key="dummy").analyze([])) is None

    def test_maps_structured_output(self):
        canned = LossAnalysis(
            summary="Stops too tight across mean-reversion entries.",
            patterns=["ATR stop mult too low in choppy regimes"],
            worst_strategy="mean_reversion",
            worst_symbol="ETH",
            suggested_adjustments=["Raise atr_stop_mult from 1.5 to 2.0 on mean_reversion"],
        )
        analyzer = LossAnalyzer(api_key="dummy")
        losers = [{"strategy": "mean_reversion", "symbol": "ETH", "reason": "stop_hit",
                   "pnl_usd": -0.1, "pnl_pct": -1.0, "streak_before": -1,
                   "entry_price": 3000.0, "exit_price": 2970.0, "side": "long",
                   "lesson": "x"}]
        with patch("cryptocrat.agents.loss_analysis.llm_json",
                   new=AsyncMock(return_value=canned)):
            result = asyncio.run(analyzer.analyze(losers))
        assert result is not None
        assert result.worst_strategy == "mean_reversion"
        assert "ATR stop mult" in result.patterns[0]

    def test_falls_back_to_prose_on_json_failure(self):
        analyzer = LossAnalyzer(api_key="dummy")
        losers = [{"strategy": "ema_cross", "symbol": "BTC", "reason": "cross_exit",
                   "pnl_usd": -0.05, "pnl_pct": -0.5, "streak_before": 0,
                   "entry_price": 60000.0, "exit_price": 59800.0, "side": "long",
                   "lesson": "x"}]
        with patch("cryptocrat.agents.loss_analysis.llm_json",
                   new=AsyncMock(side_effect=RuntimeError("boom"))), \
             patch("cryptocrat.agents.loss_analysis.llm_chat",
                   new=AsyncMock(return_value="Stops too tight on BTC entries.")):
            result = asyncio.run(analyzer.analyze(losers))
        assert isinstance(result, LossAnalysis)
        assert "Stops too tight" in result.summary


# ------------------------------------------------------------------ #
# Markdown rendering
# ------------------------------------------------------------------ #

class TestLossAnalysisMarkdown:
    def test_to_markdown_includes_sections(self):
        a = LossAnalyzer(api_key="dummy")
        analysis = LossAnalysis(
            summary="Repeated stop-outs in choppy ETH action.",
            patterns=["Low-ADX entries whipsaw"],
            worst_strategy="mean_reversion",
            worst_symbol="ETH",
            suggested_adjustments=["Disable mean_reversion when ADX < 15"],
        )
        md = a.to_markdown(analysis)
        assert "Loss analysis" in md
        assert "Repeated stop-outs" in md
        assert "Low-ADX entries whipsaw" in md
        assert "mean_reversion" in md
        assert "Disable mean_reversion" in md


# ------------------------------------------------------------------ #
# StateDB losing-reflection query
# ------------------------------------------------------------------ #

class TestStateDBLosingReflections:
    def _make_db(self, tmp_path):
        db = StateDB(str(tmp_path / "test.db"))
        # Open two positions (FK target for reflections)
        pid_win = db.open_position("ema_cross", "BTC", "long", 60000.0, 2.0, 59000.0)
        pid_lose = db.open_position("mean_reversion", "ETH", "long", 3000.0, 2.0, 2950.0)
        db.add_reflection(
            pos_id=pid_win, strategy="ema_cross", symbol="BTC", side="long",
            entry_price=60000.0, exit_price=61000.0, pnl_usd=0.2, pnl_pct=1.0,
            reason="cross_exit", lesson="worked", streak_before=0,
        )
        db.add_reflection(
            pos_id=pid_lose, strategy="mean_reversion", symbol="ETH", side="long",
            entry_price=3000.0, exit_price=2960.0, pnl_usd=-0.12, pnl_pct=-1.2,
            reason="stop_hit", lesson="too tight", streak_before=-1,
        )
        return db

    def test_returns_only_losers(self, tmp_path):
        db = self._make_db(tmp_path)
        losers = db.get_recent_losing_reflections(limit=50)
        assert len(losers) == 1
        assert losers[0]["symbol"] == "ETH"
        assert losers[0]["pnl_usd"] < 0

    def test_get_recent_reflections_returns_all(self, tmp_path):
        db = self._make_db(tmp_path)
        assert len(db.get_recent_reflections(10)) == 2

    def test_empty_db_no_losers(self, tmp_path):
        db = StateDB(str(tmp_path / "empty.db"))
        assert db.get_recent_losing_reflections(limit=50) == []


# ------------------------------------------------------------------ #
# Digest --analyze-losses integration
# ------------------------------------------------------------------ #

class TestDigestLossSection:
    def test_no_losers(self, tmp_path):
        db = StateDB(str(tmp_path / "empty.db"))
        section = build_loss_analysis_section(db)
        assert "no losing trades" in section.lower()

    def test_with_injected_analyzer(self, tmp_path):
        db = StateDB(str(tmp_path / "t.db"))
        pid = db.open_position("mean_reversion", "ETH", "long", 3000.0, 2.0, 2950.0)
        db.add_reflection(
            pos_id=pid, strategy="mean_reversion", symbol="ETH", side="long",
            entry_price=3000.0, exit_price=2960.0, pnl_usd=-0.12, pnl_pct=-1.2,
            reason="stop_hit", lesson="too tight", streak_before=-1,
        )
        analysis = LossAnalysis(
            summary="ETH mean-reversion stops too tight.",
            patterns=["whipsaw in low ADX"],
            worst_strategy="mean_reversion", worst_symbol="ETH",
            suggested_adjustments=["Raise atr_stop_mult to 2.0"],
        )
        analyzer = LossAnalyzer(api_key="dummy")
        analyzer.analyze = AsyncMock(return_value=analysis)
        section = build_loss_analysis_section(db, analyzer=analyzer)
        assert "Loss analysis" in section
        assert "ETH mean-reversion" in section
        assert "Raise atr_stop_mult" in section