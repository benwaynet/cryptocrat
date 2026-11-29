"""Stock context retriever — pulls REAL fundamentals data from yfinance.

Unlike the crypto retriever (which uses simulated sources), this fetches
actual company financials, analyst ratings, price action, and key metrics
via the yfinance library.

Output: ranked SourceSnippets ready for the stock review / debate agents.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Dict, List

from cryptocrat.agents.context import SourceSnippet

log = logging.getLogger(__name__)

# Source credibility weights for equities
# Fundamentals (real financials) > analyst consensus > price action > news
STOCK_SOURCE_WEIGHTS = {
    "fundamentals": 0.35,
    "analyst": 0.25,
    "price_action": 0.20,
    "financial_health": 0.15,
    "news": 0.05,
}


class StockSourceRetriever:
    """Fetch real stock context snippets from yfinance for a given ticker."""

    def __init__(self) -> None:
        try:
            import yfinance as yf  # noqa: F401
        except ImportError:
            raise ImportError(
                "yfinance is not installed. Install with: uv pip install yfinance"
            )

    async def retrieve(self, symbol: str, max_snippets: int = 12) -> List[SourceSnippet]:
        """Retrieve ranked snippets from yfinance for a stock ticker."""
        tasks = [
            self._fetch_fundamentals(symbol),
            self._fetch_analyst(symbol),
            self._fetch_price_action(symbol),
            self._fetch_financial_health(symbol),
            self._fetch_news(symbol),
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        snippets: List[SourceSnippet] = []
        for src_list in results:
            if isinstance(src_list, list):
                snippets.extend(src_list)
            elif isinstance(src_list, Exception):
                log.warning(f"StockSourceRetriever fetch error for {symbol}: {src_list}")

        for s in snippets:
            s.confidence = STOCK_SOURCE_WEIGHTS.get(s.source, 0.05)

        snippets.sort(key=lambda x: x.confidence, reverse=True)
        return snippets[:max_snippets]

    def format_context_block(self, snippets: List[SourceSnippet]) -> str:
        """Format snippets into an LLM-ready context block."""
        # Keep only the highest-confidence sources to stay inside the model's context/token budget.
        priority = {"fundamentals", "analyst", "financial_health"}
        filtered = [s for s in snippets if s.source in priority]
        # Sort by weight and take top 3; if a category is missing, backfill from the rest.
        filtered.sort(key=lambda x: x.confidence, reverse=True)
        chosen = filtered[:3]
        if len(chosen) < 3:
            extras = [s for s in snippets if s.source not in priority]
            extras.sort(key=lambda x: x.confidence, reverse=True)
            chosen.extend(extras[: 3 - len(chosen)])

        lines = ["=== STOCK FUNDAMENTALS CONTEXT ==="]
        for i, s in enumerate(chosen, 1):
            lines.append(f"[{i}] {s.source.upper()} | confidence={s.confidence:.2f}")
            # Truncate very long snippets to avoid token spikes
            content = s.content
            if len(content) > 800:
                content = content[:797] + "..."
            lines.append(f"    {content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Real data fetchers via yfinance (runs in thread executor)
    # ------------------------------------------------------------------ #

    async def _run_sync(self, fn, *args):
        """Run a blocking yfinance call in a thread."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fn, *args)

    async def _fetch_fundamentals(self, symbol: str) -> List[SourceSnippet]:
        """Company profile + key valuation metrics."""
        def _fetch():
            import yfinance as yf
            t = yf.Ticker(symbol)
            info = t.info or {}
            name = info.get("longName", symbol)
            sector = info.get("sector", "N/A")
            industry = info.get("industry", "N/A")
            mcap = info.get("marketCap", 0)
            mcap_str = f"${mcap/1e9:.1f}B" if mcap and mcap > 1e9 else f"${mcap/1e6:.0f}M" if mcap else "N/A"

            pe = info.get("trailingPE", "N/A")
            fwd_pe = info.get("forwardPE", "N/A")
            pb = info.get("priceToBook", "N/A")
            div_yield = info.get("dividendYield", 0)
            div_str = f"{div_yield*100:.2f}%" if div_yield else "0%"
            beta = info.get("beta", "N/A")
            price = info.get("currentPrice", "N/A")
            target = info.get("targetMeanPrice", "N/A")
            high52 = info.get("fiftyTwoWeekHigh", "N/A")
            low52 = info.get("fiftyTwoWeekLow", "N/A")

            rev = info.get("totalRevenue", 0)
            rev_str = f"${rev/1e9:.1f}B" if rev and rev > 1e9 else f"${rev/1e6:.0f}M" if rev else "N/A"
            ni = info.get("netIncomeToCommon", 0)
            ni_str = f"${ni/1e9:.1f}B" if ni and ni > 1e9 else f"${ni/1e6:.0f}M" if ni else "N/A"
            op_margin = info.get("operatingMargins", 0)
            op_margin_str = f"{op_margin*100:.1f}%" if op_margin else "N/A"
            rev_growth = info.get("revenueGrowth", 0)
            rev_growth_str = f"{rev_growth*100:.1f}%" if rev_growth else "N/A"
            eps_growth = info.get("earningsGrowth", 0)
            eps_growth_str = f"{eps_growth*100:.1f}%" if eps_growth else "N/A"

            content = (
                f"Company: {name} ({symbol}) | Sector: {sector} | Industry: {industry}\n"
                f"Market Cap: {mcap_str} | Price: ${price} | 52w Range: ${low52} - ${high52}\n"
                f"Valuation: P/E (trailing)={pe}, P/E (forward)={fwd_pe}, P/B={pb}, Div Yield={div_str}, Beta={beta}\n"
                f"Analyst Target: ${target} | "
                f"Revenue: {rev_str} (growth {rev_growth_str}) | Net Income: {ni_str}\n"
                f"Operating Margin: {op_margin_str} | EPS Growth: {eps_growth_str}"
            )
            return [SourceSnippet(
                source="fundamentals",
                content=content,
                metadata={"symbol": symbol, "name": name},
            )]
        return await self._run_sync(_fetch)

    async def _fetch_analyst(self, symbol: str) -> List[SourceSnippet]:
        """Analyst recommendations + price targets."""
        def _fetch():
            import yfinance as yf
            t = yf.Ticker(symbol)
            info = t.info or {}
            rec = info.get("recommendationKey", "N/A")
            n_analysts = info.get("numberOfAnalystOpinions", 0)
            target_mean = info.get("targetMeanPrice", 0)
            target_high = info.get("targetHighPrice", 0)
            target_low = info.get("targetLowPrice", 0)
            target_median = info.get("targetMedianPrice", 0)
            current = info.get("currentPrice", 0)

            content_parts = [f"Analyst Recommendation: {rec.upper()} ({n_analysts} analysts)"]
            if target_mean and current:
                upside = ((target_mean - current) / current) * 100
                content_parts.append(
                    f"Price Targets — Mean: ${target_mean:.2f}, Median: ${target_median:.2f}, "
                    f"Range: ${target_low:.2f}-${target_high:.2f}"
                )
                content_parts.append(f"Implied upside/downside from current ${current:.2f}: {upside:+.1f}%")

            # Try to get recommendation history
            try:
                rec_hist = t.recommendations_summary
                if rec_hist is not None and not rec_hist.empty:
                    recent = rec_hist.iloc[-1] if len(rec_hist) > 0 else None
                    if recent is not None:
                        strong_buy = recent.get("strongBuy", 0)
                        buy = recent.get("buy", 0)
                        hold = recent.get("hold", 0)
                        sell = recent.get("sell", 0)
                        strong_sell = recent.get("strongSell", 0)
                        content_parts.append(
                            f"BREAKDOWN: Strong Buy={strong_buy}, Buy={buy}, Hold={hold}, Sell={sell}, Strong Sell={strong_sell}"
                        )
            except Exception:
                pass

            return [SourceSnippet(
                source="analyst",
                content="\n".join(content_parts),
                metadata={"symbol": symbol},
            )]
        return await self._run_sync(_fetch)

    async def _fetch_price_action(self, symbol: str) -> List[SourceSnippet]:
        """Recent price action + technical snapshot."""
        def _fetch():
            import yfinance as yf
            import pandas as pd
            t = yf.Ticker(symbol)
            hist = t.history(period="3mo", interval="1d")
            if hist.empty:
                return [SourceSnippet(source="price_action", content=f"No price history for {symbol}")]

            current = float(hist["Close"].iloc[-1])
            # Calculate returns
            def _ret(days):
                if len(hist) >= days + 1:
                    return ((current - float(hist["Close"].iloc[-(days+1)])) / float(hist["Close"].iloc[-(days+1)])) * 100
                return None

            r_5d = _ret(5)
            r_20d = _ret(20)
            r_60d = _ret(60)

            # 50-day and 200-day SMA (approx from 3mo data)
            sma50 = float(hist["Close"].rolling(50).mean().iloc[-1]) if len(hist) >= 50 else None
            sma20 = float(hist["Close"].rolling(20).mean().iloc[-1]) if len(hist) >= 20 else None

            # RSI 14
            delta = hist["Close"].diff()
            gain = delta.clip(lower=0)
            loss = delta.clip(upper=0).abs()
            avg_gain = gain.rolling(14).mean()
            avg_loss = loss.rolling(14).mean()
            rs = avg_gain / avg_loss
            rsi = float(100 - (100 / (1 + rs)).iloc[-1]) if not rs.iloc[-1:].isna().all() else None

            # Volume trend
            vol_now = float(hist["Volume"].iloc[-1])
            vol_avg_20 = float(hist["Volume"].iloc[-20:].mean()) if len(hist) >= 20 else vol_now
            vol_ratio = vol_now / vol_avg_20 if vol_avg_20 > 0 else 1.0

            parts = [f"Current Price: ${current:.2f}"]
            if r_5d is not None: parts.append(f"5d return: {r_5d:+.1f}%")
            if r_20d is not None: parts.append(f"20d return: {r_20d:+.1f}%")
            if r_60d is not None: parts.append(f"60d return: {r_60d:+.1f}%")
            if sma20: parts.append(f"SMA20: ${sma20:.2f} ({'above' if current > sma20 else 'below'})")
            if sma50: parts.append(f"SMA50: ${sma50:.2f} ({'above' if current > sma50 else 'below'})")
            if rsi: parts.append(f"RSI(14): {rsi:.0f} ({'overbought' if rsi > 70 else 'oversold' if rsi < 30 else 'neutral'})")
            parts.append(f"Volume: {vol_ratio:.1f}x 20d avg")

            return [SourceSnippet(
                source="price_action",
                content="\n".join(parts),
                metadata={"symbol": symbol, "current_price": current},
            )]
        return await self._run_sync(_fetch)

    async def _fetch_financial_health(self, symbol: str) -> List[SourceSnippet]:
        """Balance sheet / profitability health metrics."""
        def _fetch():
            import yfinance as yf
            t = yf.Ticker(symbol)
            info = t.info or {}

            roe = info.get("returnOnEquity", 0)
            roe_str = f"{roe*100:.1f}%" if roe else "N/A"
            debt_equity = info.get("debtToEquity", 0)
            de_str = f"{debt_equity:.1f}" if debt_equity else "N/A"
            cash = info.get("totalCash", 0)
            debt = info.get("totalDebt", 0)
            cash_str = f"${cash/1e9:.1f}B" if cash and cash > 1e9 else f"${cash/1e6:.0f}M" if cash else "N/A"
            debt_str = f"${debt/1e9:.1f}B" if debt and debt > 1e9 else f"${debt/1e6:.0f}M" if debt else "N/A"
            profit_margin = info.get("profitMargins", 0)
            pm_str = f"{profit_margin*100:.1f}%" if profit_margin else "N/A"
            short_float = info.get("shortPercentOfFloat", 0)
            short_str = f"{short_float*100:.2f}%" if short_float else "N/A"
            inst_held = info.get("heldPercentInstitutions", 0)
            inst_str = f"{inst_held*100:.1f}%" if inst_held else "N/A"
            insider_held = info.get("heldPercentInsiders", 0)
            insider_str = f"{insider_held*100:.1f}%" if insider_held else "N/A"
            current_ratio = info.get("currentRatio", 0)
            cr_str = f"{current_ratio:.2f}" if current_ratio else "N/A"
            quick_ratio = info.get("quickRatio", 0)
            qr_str = f"{quick_ratio:.2f}" if quick_ratio else "N/A"

            # Net cash position
            net_cash = (cash - debt) if cash and debt else 0
            net_cash_str = f"${net_cash/1e9:.1f}B" if abs(net_cash) > 1e9 else f"${net_cash/1e6:.0f}M"

            content = (
                f"Return on Equity: {roe_str} | Profit Margin: {pm_str}\n"
                f"Debt/Equity: {de_str} | Cash: {cash_str} | Debt: {debt_str} | Net Cash: {net_cash_str}\n"
                f"Current Ratio: {cr_str} | Quick Ratio: {qr_str}\n"
                f"Short % of Float: {short_str} | Inst. Held: {inst_str} | Insider Held: {insider_str}"
            )
            return [SourceSnippet(
                source="financial_health",
                content=content,
                metadata={"symbol": symbol},
            )]
        return await self._run_sync(_fetch)

    async def _fetch_news(self, symbol: str) -> List[SourceSnippet]:
        """Recent news headlines from yfinance."""
        def _fetch():
            import yfinance as yf
            t = yf.Ticker(symbol)
            snippets = []
            try:
                news = t.news
                if news:
                    for item in news[:5]:
                        title = item.get("title", "")
                        publisher = item.get("publisher", "Unknown")
                        # yfinance news sometimes has a 'providerPublishTime' epoch
                        ts = item.get("providerPublishTime", "")
                        if isinstance(ts, (int, float)):
                            ts = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
                        content = f"[{publisher}] {title} ({ts})"
                        snippets.append(SourceSnippet(
                            source="news",
                            content=content,
                            metadata={"symbol": symbol},
                        ))
            except Exception as e:
                log.debug(f"News fetch failed for {symbol}: {e}")

            if not snippets:
                snippets.append(SourceSnippet(
                    source="news",
                    content=f"No recent news headlines available for {symbol}",
                    metadata={"symbol": symbol},
                ))
            return snippets
        return await self._run_sync(_fetch)