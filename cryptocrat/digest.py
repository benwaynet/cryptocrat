"""Daily digest — runs as a cron job, posts to Telegram.

Cron expression: 0 8 * * *   (8am daily)

With ``--analyze-losses`` the digest also runs a batch LLM analysis of recent
losing trades (see :mod:`cryptocrat.agents.loss_analysis`) and appends the
findings.  Requires ``OLLAMA_API_KEY``; degrades gracefully to a skip note if
the key is missing or no losing trades exist.
"""
from __future__ import annotations
import argparse
import asyncio
import sys
import os
from datetime import datetime, timezone
from pathlib import Path

# Allow running as `python -m cryptocrat.digest` from the project root
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cryptocrat.utils.config import load_config
from cryptocrat.data.state import StateDB
from cryptocrat.notify.telegram import Notifier


def _build_reflection_summary(state: StateDB) -> str:
    """Include last 3 reflections in the digest."""
    refs = state.get_recent_reflections(3)
    if not refs:
        return "📚 No reflections yet — awaiting first closed trade."
    lines = ["📚 *Recent reflections* (last 3):"]
    for r in refs:
        emoji = "🟢" if r["pnl_usd"] > 0 else "🔴"
        lines.append(
            f"   {emoji} `{r['symbol']}` {r['reason']}  "
            f"pnl `${r['pnl_usd']:+.4f}`  streak: {r['streak_before']}\n"
            f"      _{r['lesson']}_"
        )
    return "\n".join(lines)


# Symbols treated as equities (vs crypto)
_STOCK_SYMBOLS = {"AAPL", "MSFT", "GOOGL", "NVDA", "TSLA", "AMZN", "META", "SPY", "QQQ"}

def _is_stock(symbol: str) -> bool:
    """Heuristic: uppercase letters only (no -USD suffix) → stock ticker."""
    return symbol.upper() in _STOCK_SYMBOLS or (
        symbol.isalpha() and symbol.upper() == symbol and "-USD" not in symbol
    )


def build_digest(cfg, state: StateDB) -> str:
    """Build the daily digest text. Markdown formatted for Telegram."""
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    equity = state.get_equity(cfg.risk.starting_equity_usd)
    pnl = equity - cfg.risk.starting_equity_usd
    pnl_pct = (pnl / cfg.risk.starting_equity_usd) * 100

    today_pnl = state.get_today_pnl()
    n_trades_today = state.get_today_trade_count()

    open_pos = state.get_open_positions()
    recent = state.get_recent_trades(10)

    # Split by asset class
    crypto_open = [p for p in open_pos if not _is_stock(p["symbol"])]
    stock_open = [p for p in open_pos if _is_stock(p["symbol"])]

    lines = [
        f"📊 *cryptocrat daily digest* — {today}",
        "",
        f"💰 Equity:  `${equity:,.4f}`  (started `${cfg.risk.starting_equity_usd}`)",
        f"📈 All-time PnL: `${pnl:+.4f}`  ({pnl_pct:+.2f}%)",
        f"📅 Today: `${today_pnl:+.4f}`  ·  {n_trades_today} trades",
        "",
    ]

    if crypto_open:
        lines.append(f"🔓 *Crypto positions* ({len(crypto_open)}):")
        for p in crypto_open:
            age = ""
            if p.get("entry_at"):
                try:
                    entry = datetime.fromisoformat(p["entry_at"])
                    hours = (datetime.now(timezone.utc) - entry).total_seconds() / 3600
                    age = f"  ({hours:.1f}h old)"
                except Exception:
                    pass
            lines.append(
                f"   • `{p['strategy']}` `{p['symbol']}` `{p['side']}` "
                f"@ `${p['entry_price']:,.4f}` size `${p['size_usd']:.2f}`{age}"
            )
    if stock_open:
        lines.append(f"📊 *Stock positions* ({len(stock_open)}):")
        for p in stock_open:
            age = ""
            if p.get("entry_at"):
                try:
                    entry = datetime.fromisoformat(p["entry_at"])
                    hours = (datetime.now(timezone.utc) - entry).total_seconds() / 3600
                    age = f"  ({hours:.1f}h old)"
                except Exception:
                    pass
            lines.append(
                f"   • `{p['strategy']}` `{p['symbol']}` `{p['side']}` "
                f"@ `${p['entry_price']:,.4f}` size `${p['size_usd']:.2f}`{age}"
            )
    if not crypto_open and not stock_open:
        lines.append("🔒 No open positions.")

    lines.append("")

    if recent:
        lines.append("📋 *Recent trades* (last 10):")
        for t in recent[:10]:
            ts = t.get("ts", "")[:16].replace("T", " ")
            action_emoji = {"open": "🟢", "close": "⚪", "stop": "🛑"}.get(t.get("action", ""), "·")
            pnl_str = f"  pnl `${t.get('pnl_usd', 0):+.4f}`" if t.get("pnl_usd") else ""
            lines.append(
                f"   {action_emoji} `{ts}` {t.get('strategy','?')} {t.get('symbol','?')} "
                f"{t.get('action','?')} @ `${t.get('price',0):,.4f}`{pnl_str}"
            )
    else:
        lines.append("📋 No trades yet.")

    lines.append("")
    lines.append(_build_reflection_summary(state))
    lines.append("")
    lines.append("What I learned: every closed trade generates a reflection. Streak tracking active.")

    return "\n".join(lines)


def build_loss_analysis_section(state: StateDB, *, analyzer=None,
                                days: int | None = None, limit: int = 50) -> str:
    """Build the LLM loss-analysis section for the digest.

    Fetches recent losing reflections, runs the batch analyzer, and returns a
    Markdown section.  ``analyzer`` may be injected by tests; otherwise a
    :class:`~cryptocrat.agents.loss_analysis.LossAnalyzer` is created.

    Degrades gracefully: returns a skip note if there are no losing trades,
    the key is missing, or the Ollama Cloud call fails — so the digest never crashes
    on the optional analysis.
    """
    losers = state.get_recent_losing_reflections(limit=limit, days=days)
    if not losers:
        return "🔬 *Loss analysis*: no losing trades to analyze yet."

    if analyzer is None:
        from cryptocrat.agents.loss_analysis import LossAnalyzer
        analyzer = LossAnalyzer()

    try:
        analysis = asyncio.run(analyzer.analyze(losers))
    except RuntimeError as exc:
        return f"🔬 *Loss analysis*: skipped (`{exc}`)"
    if analysis is None:
        return "🔬 *Loss analysis*: no losing trades to analyze yet."
    return analyzer.to_markdown(analysis)


def main():
    parser = argparse.ArgumentParser(description="Post the daily cryptocrat digest to Telegram")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--analyze-losses", action="store_true",
                        help="Append an LLM analysis of recent losing trades (requires OLLAMA_API_KEY)")
    parser.add_argument("--loss-days", type=int, default=None,
                        help="Only analyze losing trades from the last N days (default: all history)")
    parser.add_argument("--loss-limit", type=int, default=50,
                        help="Max losing trades to feed the analyzer (default 50)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    state = StateDB(cfg.paths.state_db)
    notifier = Notifier(enabled=cfg.telegram.enabled)
    digest = build_digest(cfg, state)

    if args.analyze_losses:
        digest += "\n\n" + build_loss_analysis_section(
            state, days=args.loss_days, limit=args.loss_limit
        )

    notifier.send_sync(digest)
    print(digest)


if __name__ == "__main__":
    main()
