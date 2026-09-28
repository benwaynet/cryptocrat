"""Crypto scanner runner — CLI entry point + cron job.

Discovers crypto investment opportunities across the market using real data
(CoinGecko + FailoverClient + LLM analysis).

Unlike the old SentimentAgent which just classified one known asset using
simulated data, this scanner screens the entire crypto universe for attractive
setups and recommends new positions.

Usage:
  python -m cryptocrat.crypto_review                     # scan crypto market
  python -m cryptocrat.crypto_review --no-telegram        # print to stdout only
  python -m cryptocrat.crypto_review --top 10            # top 10 candidates
  python -m cryptocrat.crypto_review --symbol SOL AVAX   # include extra symbols
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cryptocrat.utils.config import load_config
from cryptocrat.notify.telegram import Notifier
from cryptocrat.agents.crypto_scanner import CryptoScannerAgent, CryptoMarketDataFetcher
from cryptocrat.agents.schemas import CryptoScannerOutput


async def run_crypto_scanner(
    top_n: int = 10,
    extra_symbols: list[str] | None = None,
    telegram: bool = True,
    cfg=None,
) -> str:
    """Run the crypto scanner and return formatted markdown."""
    api_key = os.getenv("OLLAMA_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OLLAMA_API_KEY environment variable not set. "
            "Add it to .env: OLLAMA_API_KEY=your_key_here"
        )

    print("🔍 Crypto Scanner: scanning market for opportunities...", flush=True)

    # Fetch real market data (CoinGecko + FailoverClient if available)
    failover_client = None
    try:
        from cryptocrat.data.failover import FailoverClient
        failover_client = FailoverClient(
            hl_url=cfg.hyperliquid.base_url if cfg else "",
            universe=cfg.universe if cfg else ["BTC", "ETH"],
        )
    except Exception:
        print("  ⚠️ FailoverClient unavailable, using CoinGecko data only", flush=True)

    fetcher = CryptoMarketDataFetcher(failover_client=failover_client)
    market_data = await fetcher.fetch_market_data(
        extra_symbols=extra_symbols,
        top_n=top_n,
    )

    # Close failover client if we opened it
    if failover_client and hasattr(failover_client, 'close'):
        try:
            failover_client.close()
        except Exception:
            pass

    # Run LLM scanner
    scanner = CryptoScannerAgent(api_key=api_key)
    result = await scanner.scan(market_data)

    # Format output
    markdown = format_crypto_scanner_markdown(result, market_data)

    if telegram and cfg:
        notifier = Notifier(enabled=cfg.telegram.enabled)
        if notifier._bot and notifier.chat_id:
            await notifier._send(markdown)
        else:
            print(f"[TG-stub] {markdown[:200]}")

    return markdown


def format_crypto_scanner_markdown(result: CryptoScannerOutput, market_data: dict) -> str:
    """Format crypto scanner output as Telegram-ready Markdown."""
    lines = [
        f"🔍 *Crypto Scanner* — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]

    # Market overview
    if result.market_overview:
        lines.append(f"📊 *Market*: {result.market_overview}")
        lines.append("")

    # BTC dominance trend
    dom_emoji = {"rising": "📈", "falling": "📉", "stable": "➡️"}.get(result.btc_dominance_trend, "")
    risk_emoji = {"risk-on": "🟢", "risk-off": "🔴", "neutral": "🟡"}.get(result.risk_environment, "")
    lines.append(f"₿ BTC Dominance: {dom_emoji} {result.btc_dominance_trend.title()}")
    lines.append(f"🎯 Risk Environment: {risk_emoji} {result.risk_environment.title()}")
    lines.append("")

    # Candidates
    if result.candidates:
        lines.append(f"🏆 *Top Crypto Opportunities* ({len(result.candidates)}):")
        lines.append("")
        for c in result.candidates:
            score_emoji = "🟢" if c.score >= 70 else "🟡" if c.score >= 50 else "🔴"
            price_str = f"${c.price:,.2f}" if c.price >= 1 else f"${c.price:.4f}"
            change_str = f" ({c.change_24h:+.1f}% 24h)" if c.change_24h else ""

            lines.append(
                f"{score_emoji} *{c.symbol}* — {price_str}{change_str}"
            )
            lines.append(f"   Score: {c.score:.0f}/100 | Vol: ${c.volume_24h/1e9:.2f}B" if c.volume_24h > 1e9
                        else f"   Score: {c.score:.0f}/100 | Vol: ${c.volume_24h/1e6:.1f}M" if c.volume_24h else
                        f"   Score: {c.score:.0f}/100")
            if c.funding_rate:
                lines.append(f"   Funding: {c.funding_rate:+.6f} | OI Δ: {c.oi_change:+.1f}%")
            lines.append(f"   💡 {c.catalyst}")
            lines.append(f"   ⚠️ {c.risk_flag}")
            lines.append("")
    else:
        lines.append("No crypto candidates identified in this scan.")
        lines.append("")

    lines.append("_Data: CoinGecko + FailoverClient · Analysis: Ollama Cloud LLM_")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Crypto market scanner for investment opportunities")
    parser.add_argument("--top", "-t", type=int, default=10,
                        help="Number of top candidates (default: 10)")
    parser.add_argument("--symbol", "-s", action="append",
                        help="Extra crypto symbol(s) to include in scan")
    parser.add_argument("--no-telegram", action="store_true",
                        help="Print to stdout only, don't send to Telegram")
    args = parser.parse_args()

    cfg = load_config("config.yaml")

    extra_symbols = [s.upper() for s in args.symbol] if args.symbol else None

    markdown = asyncio.run(run_crypto_scanner(
        top_n=args.top,
        extra_symbols=extra_symbols,
        telegram=not args.no_telegram,
        cfg=cfg,
    ))

    print("\n" + "=" * 60)
    print(markdown)


if __name__ == "__main__":
    main()