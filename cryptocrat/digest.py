"""Daily digest — runs as a cron job, posts to Telegram.

Cron expression: 0 8 * * *   (8am daily)
"""
from __future__ import annotations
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

    lines = [
        f"📊 *cryptocrat daily digest* — {today}",
        "",
        f"💰 Equity:  `${equity:,.4f}`  (started `${cfg.risk.starting_equity_usd}`)",
        f"📈 All-time PnL: `${pnl:+.4f}`  ({pnl_pct:+.2f}%)",
        f"📅 Today: `${today_pnl:+.4f}`  ·  {n_trades_today} trades",
        "",
    ]

    if open_pos:
        lines.append(f"🔓 *Open positions* ({len(open_pos)}):")
        for p in open_pos:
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
    else:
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
    lines.append("_What I learned: every closed trade generates a reflection. Streak tracking active._")

    return "\n".join(lines)


def main():
    cfg = load_config("config.yaml")
    state = StateDB(cfg.paths.state_db)
    notifier = Notifier(enabled=cfg.telegram.enabled)
    digest = build_digest(cfg, state)
    notifier.send_sync(digest)
    print(digest)


if __name__ == "__main__":
    main()
