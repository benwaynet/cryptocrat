"""Stock review runner — CLI entry point + cron job.

Two modes:
  1. **Screener mode** (default): Discovers NEW investment opportunities across
     the market using real data (yfinance fundamentals + sector ETFs + LLM analysis).
  2. **Watchlist mode** (`--watchlist`): Reviews specific stocks from config
     (the old behavior), useful for monitoring positions you already own.

Both modes use real yfinance data and multi-agent LLM analysis via Ollama Cloud.

Usage:
  python -m cryptocrat.stock_review                    # screener mode (discover stocks)
  python -m cryptocrat.stock_review --watchlist         # review watchlist stocks
  python -m cryptocrat.stock_review --symbol AAPL       # review single stock
  python -m cryptocrat.stock_review --debate            # include multi-agent debate
  python -m cryptocrat.stock_review --no-telegram       # print to stdout only
  python -m cryptocrat.stock_review --top 8             # screener returns top 8 candidates
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running as `python -m cryptocrat.stock_review` from project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cryptocrat.utils.config import load_config
from cryptocrat.notify.telegram import Notifier
from cryptocrat.agents.stock_review import StockReviewAgent, StockReviewResult
from cryptocrat.agents.stock_debate import StockDebatePanel
from cryptocrat.agents.stock_context import SourceSnippet
from cryptocrat.agents.stock_screener import StockScreenerAgent, StockMarketDataFetcher
from cryptocrat.agents.schemas import StockScreenerOutput


# Known crypto symbols that should NOT be treated as stocks
_CRYPTO_SYMBOLS = {"BTC", "ETH", "SOL", "AVAX", "MATIC", "LINK", "DOT", "ADA", "XRP", "DOGE", "SHIB", "UNI", "ATOM", "LTC"}

# Known stock symbols (for fast lookup)
_STOCK_SYMBOLS = {"AAPL", "MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "META", "SPY", "QQQ"}


def _is_stock(symbol: str) -> bool:
    """Heuristic: uppercase letters only (no -USD suffix) and not a known crypto → stock ticker."""
    sym = symbol.upper()
    if sym in _CRYPTO_SYMBOLS:
        return False
    return sym in _STOCK_SYMBOLS or (
        symbol.isalpha() and symbol.upper() == symbol and "-USD" not in symbol
    )


def _get_stock_symbols(cfg) -> list[str]:
    """Extract stock symbols from config universe."""
    return [s for s in cfg.universe if _is_stock(s)]


# ---------------------------------------------------------------------------
# Screener mode
# ---------------------------------------------------------------------------

async def run_screener(
    top_n: int = 8,
    extra_symbols: list[str] | None = None,
    telegram: bool = True,
    cfg=None,
) -> str:
    """Run the stock screener to discover new investment opportunities."""
    api_key = os.getenv("OLLAMA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OLLAMA_API_KEY environment variable not set. "
            "Add it to .env: OLLAMA_API_KEY=your_key_here"
        )

    print("📈 Stock Screener: scanning market for opportunities...", flush=True)

    # Fetch real market data
    fetcher = StockMarketDataFetcher()
    market_data = await fetcher.fetch_market_data(extra_symbols=extra_symbols, top_n=top_n)

    # Run LLM screener
    scanner = StockScreenerAgent(api_key=api_key)
    result = await scanner.screen(market_data)

    # Format output
    markdown = format_screener_markdown(result, market_data)

    if telegram and cfg:
        notifier = Notifier(enabled=cfg.telegram.enabled)
        if notifier._bot and notifier.chat_id:
            await notifier._send(markdown)
        else:
            print(f"[TG-stub] {markdown[:200]}")

    return markdown


def format_screener_markdown(result: StockScreenerOutput, market_data: dict) -> str:
    """Format screener output as Telegram-ready Markdown."""
    lines = [
        f"🔍 *Stock Screener* — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]

    # Market overview
    if result.market_overview:
        lines.append(f"📊 *Market*: {result.market_overview}")
        lines.append("")

    # Candidates
    if result.candidates:
        lines.append(f"🏆 *Top Investment Candidates* ({len(result.candidates)}):")
        lines.append("")
        for c in result.candidates:
            score_emoji = "🟢" if c.score >= 70 else "🟡" if c.score >= 50 else "🔴"
            val_emoji = {"undervalued": "💎", "fair": "⚖️", "overvalued": "⚠️"}.get(c.valuation_signal, "")
            mom_emoji = {"bullish": "📈", "bearish": "📉", "neutral": "➡️"}.get(c.momentum_signal, "")

            mcap_str = f"${c.market_cap/1e9:.1f}B" if c.market_cap > 1e9 else f"${c.market_cap/1e6:.0f}M" if c.market_cap else ""

            lines.append(
                f"{score_emoji} *{c.symbol}* — {c.name} "
                f"({c.sector})"
            )
            lines.append(
                f"   Score: {c.score:.0f}/100 {val_emoji} {mom_emoji} "
                f"| MCap: {mcap_str}"
            )
            lines.append(f"   💡 {c.catalyst}")
            lines.append(f"   ⚠️ {c.risk_flag}")
            lines.append("")
    else:
        lines.append("No candidates identified in this scan.")
        lines.append("")

    # Sector calls
    if result.sectors_favorable:
        lines.append(f"✅ *Favorable sectors*: {', '.join(result.sectors_favorable)}")
    if result.sectors_unfavorable:
        lines.append(f"❌ *Unfavorable sectors*: {', '.join(result.sectors_unfavorable)}")

    if result.strategy_note:
        lines.append("")
        lines.append(f"📝 *Strategy*: {result.strategy_note}")

    lines.append("")
    lines.append("_Data: Yahoo Finance (yfinance) · Analysis: Ollama Cloud LLM_")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Watchlist review mode (original behavior)
# ---------------------------------------------------------------------------

async def review_single_stock(symbol: str, agent: StockReviewAgent,
                              debate_panel: StockDebatePanel | None = None) -> dict:
    """Run full review for one stock. Returns dict with review + optional debate."""
    result = await agent.review(symbol)

    debate_result = None
    if debate_panel:
        context = agent.retriever.format_context_block(result.sources)
        debate_result = await debate_panel.debate(symbol, context)

    return {"review": result, "debate": debate_result}


def format_review_markdown(symbol_results: list[dict], run_date: str) -> str:
    """Format watchlist stock reviews into a Telegram-ready Markdown message."""
    lines = [
        f"📈 *Cryptocrat Stock Review* — {run_date}",
        "",
    ]

    for entry in symbol_results:
        review = entry["review"]
        lines.append(review.to_markdown())

        if entry.get("debate"):
            debate = entry["debate"]
            lines.append(f"   🏛️ *Debate Consensus*:")
            consensus = debate.get("consensus")
            if consensus is not None and not isinstance(consensus, str):
                lines.append(f"      Debate Rating: {consensus.rating.upper()}")
                summary = consensus.summary.replace("\n", " ")[:300]
                lines.append(f"      {summary}")
                if consensus.uncertainties:
                    lines.append(f"      Uncertainties: {', '.join(consensus.uncertainties[:3])}")
            elif consensus:
                import re
                rating_match = re.search(r"\[RATING\]:\s*(bullish|bearish|neutral)", consensus, re.IGNORECASE)
                if rating_match:
                    lines.append(f"      Debate Rating: {rating_match.group(1).upper()}")
                consensus_clean = consensus.replace("\n", " ")[:300]
                lines.append(f"      {consensus_clean}...")

            for op in debate.get("opinions", []):
                lines.append(
                    f"      · {op['role']}: confidence {op['confidence']:.2f}"
                )

        lines.append("")

    if not symbol_results:
        lines.append("No stock symbols configured for review.")
    else:
        lines.append("_Data source: Yahoo Finance (yfinance) · Analysis: Ollama Cloud LLM_")

    return "\n".join(lines)


async def run_watchlist(
    symbols: list[str],
    debate: bool = False,
    telegram: bool = True,
    cfg=None,
) -> str:
    """Run watchlist review pipeline and return the formatted markdown."""
    api_key = os.getenv("OLLAMA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OLLAMA_API_KEY environment variable not set. "
            "Add it to .env: OLLAMA_API_KEY=your_key_here"
        )

    agent = StockReviewAgent(api_key=api_key)
    debate_panel = StockDebatePanel(api_key=api_key) if debate else None

    results = []
    for i, symbol in enumerate(symbols):
        print(f"  Reviewing {symbol}...", flush=True)
        try:
            entry = await review_single_stock(symbol, agent, debate_panel)
            results.append(entry)
            print(f"  ✓ {symbol}: {entry['review'].rating} (score: {entry['review'].score:+.2f})", flush=True)
        except Exception as e:
            print(f"  ✗ {symbol}: {e}", flush=True)
            results.append({
                "review": StockReviewResult(
                    symbol=symbol, rating="neutral", score=0.0,
                    thesis=f"Review failed: {e}", primary_risk="N/A",
                    target_assessment="N/A", sources=[],
                ),
                "debate": None,
            })
        # Rate limit between stocks to avoid API throttling
        if i < len(symbols) - 1:
            await asyncio.sleep(15)

    run_date = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    markdown = format_review_markdown(results, run_date)

    if telegram and cfg:
        notifier = Notifier(enabled=cfg.telegram.enabled)
        if notifier._bot and notifier.chat_id:
            await notifier._send(markdown)
        else:
            print(f"[TG-stub] {markdown[:200]}")

    return markdown


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stock screener and reviewer with LLM analysis")
    parser.add_argument("--mode", choices=["screener", "watchlist"], default="screener",
                        help="Mode: 'screener' (discover new stocks) or 'watchlist' (review existing)")
    parser.add_argument("--symbol", "-s", action="append",
                        help="Stock symbol(s) to review (watchlist mode only)")
    parser.add_argument("--debate", "-d", action="store_true",
                        help="Include multi-agent debate (watchlist mode only)")
    parser.add_argument("--top", "-t", type=int, default=8,
                        help="Number of top candidates in screener mode (default: 8)")
    parser.add_argument("--no-telegram", action="store_true",
                        help="Print to stdout only, don't send to Telegram")
    args = parser.parse_args()

    cfg = load_config("config.yaml")

    if args.mode == "screener":
        extra_symbols = [s.upper() for s in args.symbol] if args.symbol else None
        markdown = asyncio.run(run_screener(
            top_n=args.top,
            extra_symbols=extra_symbols,
            telegram=not args.no_telegram,
            cfg=cfg,
        ))
    else:
        # Watchlist mode
        if args.symbol:
            symbols = [s.upper() for s in args.symbol]
        elif cfg.stock_review.symbols:
            symbols = [s.upper() for s in cfg.stock_review.symbols if _is_stock(s)]
        else:
            symbols = _get_stock_symbols(cfg)

        if not symbols:
            print("No stock symbols found. Use --symbol or add stocks to config.yaml stock_review.symbols.")
            sys.exit(1)

        print(f"Watchlist Review: analyzing {symbols}")
        if args.debate:
            print("Multi-agent debate: ENABLED")

        markdown = asyncio.run(run_watchlist(
            symbols=symbols,
            debate=args.debate,
            telegram=not args.no_telegram,
            cfg=cfg,
        ))

    print("\n" + "=" * 60)
    print(markdown)


if __name__ == "__main__":
    main()