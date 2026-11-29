"""Golden-case agent evaluation — catches rating regressions in CI.

Two tiers, matching :mod:`cryptocrat.agents.golden_cases`:

- **Plumbing tests (default, CI-safe):** mock the LLM call so no network or
  API spend is needed. Assert the agent maps a canned structured output
  through to the correct ``StockReviewResult`` and renders it. This catches
  regressions in the schema→result→markdown path across refactors — the kind
  of bug that would otherwise silently change every rating.

- **Live stability tests (opt-in):** marked ``@pytest.mark.live`` and skipped
  unless ``CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1`` is set. These call real LLM
  (temperature 0, pinned model) on the frozen golden contexts and assert the
  *direction* of the returned rating matches expectation. This is the test
  that actually catches model drift; it costs credits and needs the network,
  so it is off by default. Run with::

      CRYPTOCRAT_RUN_LIVE_AGENT_EVAL=1 OPENROUTER_API_KEY=... \
      .venv/bin/python -m pytest tests/test_agent_eval.py -m live
"""
import asyncio
import os
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from cryptocrat.agents.golden_cases import GOLDEN_CASES, GoldenCase, get_case
from cryptocrat.agents.schemas import StockReviewOutput
from cryptocrat.agents.stock_review import StockReviewAgent, StockReviewResult


# ------------------------------------------------------------------ #
# Plumbing: schema validation
# ------------------------------------------------------------------ #

class TestStockReviewOutputSchema:
    def test_valid_bullish(self):
        out = StockReviewOutput.model_validate({
            "rating": "bullish", "score": 0.7, "thesis": "Growing.",
            "primary_risk": "Valuation", "target_assessment": "Fair",
        })
        assert out.rating == "bullish" and out.score == 0.7

    def test_rejects_invalid_rating(self):
        with pytest.raises(Exception):
            StockReviewOutput.model_validate({
                "rating": "super_bullish", "score": 0.7, "thesis": "x",
                "primary_risk": "x", "target_assessment": "x",
            })

    def test_rejects_missing_field(self):
        with pytest.raises(Exception):
            StockReviewOutput.model_validate({"rating": "bullish", "score": 0.7})


# ------------------------------------------------------------------ #
# Plumbing: golden cases map through correctly (mocked LLM)
# ------------------------------------------------------------------ #

def _canned_output(case: GoldenCase) -> StockReviewOutput:
    return StockReviewOutput(
        rating=case.canned_rating,
        score=case.canned_score,
        thesis=case.canned_thesis,
        primary_risk=case.canned_primary_risk,
        target_assessment=case.canned_target_assessment,
    )


class TestGoldenCasePlumbing:
    @pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c.symbol for c in GOLDEN_CASES])
    def test_review_maps_to_expected_rating(self, case):
        """Mocked LLM returns the canned output; agent must build the right result.

        This is the regression guard: if a refactor breaks the schema→result
        mapping or markdown rendering, this fails immediately in CI.
        """
        agent = StockReviewAgent(api_key="dummy-key")
        with patch(
            "cryptocrat.agents.stock_review.llm_json",
            new=AsyncMock(return_value=_canned_output(case)),
        ), patch(
            "cryptocrat.agents.stock_review.StockSourceRetriever.retrieve",
            new=AsyncMock(return_value=case.snippets),
        ):
            result = asyncio.run(agent.review(case.symbol))

        assert isinstance(result, StockReviewResult)
        assert result.symbol == case.symbol
        assert result.rating == case.expected_direction
        assert result.score == pytest.approx(case.canned_score)
        # Markdown renders the rating + emoji for the direction
        md = result.to_markdown()
        assert case.symbol in md
        assert case.expected_direction.upper() in md
        assert case.canned_thesis in md

    def test_from_output_preserves_fields(self):
        out = StockReviewOutput(
            rating="bearish", score=-0.42, thesis="Margins falling",
            primary_risk="Debt", target_assessment="Too high",
        )
        r = StockReviewResult.from_output("TSLA", out, sources=[])
        assert r.rating == "bearish" and r.score == -0.42
        assert r.thesis == "Margins falling"
        assert r.raw_output  # raw_output populated from model_dump_json

    def test_get_case_lookup(self):
        assert get_case("aapl").symbol == "AAPL"
        assert get_case("MSFT").expected_direction == "neutral"
        assert get_case("NOPE") is None


# ------------------------------------------------------------------ #
# Live stability: real LLM, direction must match (opt-in)
# ------------------------------------------------------------------ #

live = pytest.mark.live
LIVE_FLAG = "CRYPTOCRAT_RUN_LIVE_AGENT_EVAL"

def _live_enabled() -> bool:
    return os.getenv(LIVE_FLAG) == "1" and bool(os.getenv("OPENROUTER_API_KEY"))


@live
@pytest.mark.skipif(not _live_enabled(), reason=f"set {LIVE_FLAG}=1 and OPENROUTER_API_KEY to run")
@pytest.mark.parametrize("case", GOLDEN_CASES, ids=[c.symbol for c in GOLDEN_CASES])
def test_live_rating_direction_matches(case):
    """Call real LLM on the frozen context; the rating direction must match.

    With temperature=0 and a pinned model the inputs are deterministic, so a
    direction flip signals model drift or a prompt regression. Skipped unless
    explicitly opted in.
    """
    agent = StockReviewAgent()
    with patch(
        "cryptocrat.agents.stock_review.StockSourceRetriever.retrieve",
        new=AsyncMock(return_value=case.snippets),
    ):
        result = asyncio.run(agent.review(case.symbol))
    assert result.rating == case.expected_direction, (
        f"{case.symbol}: expected {case.expected_direction}, got {result.rating} "
        f"(score {result.score:+.2f})"
    )