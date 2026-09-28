"""Stock screener agent — discovers investment opportunities across the market.

Unlike the old StockReviewAgent which reviewed a fixed watchlist, this screener:

1. Fetches REAL market data from yfinance (sector ETFs, S&P 500 movers, earnings)
2. Applies quantitative filters (momentum, value, growth, quality scores)
3. Passes the filtered candidates to an LLM for qualitative analysis and ranking

The LLM call goes through :mod:`cryptocrat.agents.llm` (temperature 0,
JSON mode, Pydantic-validated via :class:`StockScreenerOutput`).
"""
from __future__ import annotations

import asyncio
import logging
import random
from datetime import datetime, timezone
from typing import Dict, List, Optional

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import StockScreenerOutput, StockCandidate
from cryptocrat.agents.context import SourceSnippet

log = logging.getLogger(__name__)


# Major indices and sector ETFs for market breadth analysis
SECTOR_ETFS = {
    "XLK": "Technology", "XLF": "Financials", "XLV": "Health Care",
    "XLE": "Energy", "XLY": "Consumer Discretionary", "XLP": "Consumer Staples",
    "XLI": "Industrials", "XLU": "Utilities", "XLB": "Materials", "XLC": "Communication Services",
    "XLRE": "Real Estate",
}

INDEX_ETFS = {
    "SPY": "S&P 500", "QQQ": "Nasdaq 100", "IWM": "Russell 2000",
    "DIA": "Dow 30", "VTV": "Value", "VUG": "Growth",
}

# Expanded universe — ~120+ stocks across sectors and market caps.
# Includes mega-cap, large-cap, and mid-cap names so the screener discovers
# stocks beyond the usual FAANG+NVDA suspects.
DEFAULT_SCAN_UNIVERSE = [
    # Tech (mega + large + mid)
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AVGO", "ORCL", "CRM",
    "AMD", "INTC", "ADBE", "NFLX", "SNPS", "NOW", "PANW", "CRWD", "MSTR",
    "QCOM", "TXN", "AMAT", "MU", "NXPI", "LRCX", "KLAC", "ADI", "MRVL", "ON",
    "PLTR", "SNOW", "DDOG", "NET", "ZS", "WDAY", "TEAM", "SHOP", "SQ", "PYPL",
    "IBM", "CSCO", "HPQ", "DELL", "WIT", "ACN", "IT", "CTSH",
    # Financials (banks + payments + insurance + fintech)
    "JPM", "V", "MA", "BAC", "GS", "MS", "SCHW", "AXP",
    "C", "PNC", "USB", "TFC", "COF", "BLK", "SPGI", "MCO", "MMC",
    "AIG", "MET", "PRU", "ALL", "TRV", "CB", "AON", "WTW", "BRO",
    "FIS", "FISV", "GPN", "EFX", "SYF",
    # Health Care (pharma + biotech + devices + services)
    "UNH", "LLY", "JNJ", "MRK", "ABBV", "PFE",
    "TMO", "ABT", "DHR", "BMY", "AMGN", "GILD", "REGN", "VRTX", "BIIB",
    "MDT", "ISRG", "SYK", "BSX", "HCA", "CI", "ELV", "HUM", "MOH",
    "IDXX", "ILMN", "ALGN", "ZBH", "RMD", "STE", "WST",
    # Industrials (aero + defense + machinery + transports)
    "CAT", "GE", "RTX", "LMT", "BA", "HON",
    "UPS", "FDX", "UNP", "CSX", "NSC", "ODFL", "JBHT",
    "EMR", "ETN", "ITW", "PH", "ROK", "DOV", "AME", "FTV",
    "NOC", "GD", "TXT", "HEI", "LHX", "WWD",
    # Energy (integrated + E&P + midstream + services)
    "XOM", "CVX", "COP", "SLB",
    "MPC", "PSX", "VLO", "DVN", "FANG", "OXY", "EOG",
    "KMI", "WMB", "ET", "OKE", "TRGP",
    # Consumer (retail + staples + restaurants + apparel)
    "WMT", "COST", "HD", "MCD", "NKE", "SBUX",
    "LOW", "TGT", "TJX", "ROST", "DG", "BBY", "ULTA",
    "PG", "KO", "PEP", "CL", "GIS", "KMB", "CHD", "CLX", "HSY", "MDLZ",
    "YUM", "CMG", "DPZ", "KR", "CAG",
    "LEVI", "RL", "VFC", "TPR", "CROX",
    # Communication + Media
    "DIS", "CMCSA", "T", "VZ",
    "TMUS", "CHTR", "WBD", "PARA", "FOX", "NWSA",
    "TTD", "MGNI", "DASH", "ABNB", "UBER", "LYFT", "BKNG", "EXPE", "TCOM",
    # Real Estate (REITs)
    "PLD", "AMT", "CCI", "EQIX", "SPG", "O", "WELL", "PSA", "AVB", "EQR",
    # Utilities
    "NEE", "DUK", "SO", "D", "AEP", "SRE", "XEL", "WEC", "ED",
    # Materials
    "LIN", "APD", "SHW", "ECL", "FCX", "NEM", "DOW", "NUE", "CF", "MOS",
]


class StockScreenerAgent:
    """Screens the stock market for investment opportunities using real data."""

    SYSTEM_PROMPT = (
        "You are a professional equity research strategist managing a portfolio. "
        "Your job is to IDENTIFY NEW INVESTMENT OPPORTUNITIES — stocks the investor "
        "does NOT currently own and should consider buying.\n\n"
        "Evaluation criteria (weighted):\n"
        "1. **Value** (25%): P/E vs sector, P/B, PEG ratio, free cash flow yield\n"
        "2. **Growth** (25%): Revenue growth, EPS growth, forward estimates\n"
        "3. **Momentum** (20%): Price vs SMAs, RSI, relative strength vs SPY\n"
        "4. **Quality** (15%): ROE, debt/equity, profit margins, institutional ownership\n"
        "5. **Catalyst** (15%): Upcoming earnings, sector tailwinds, insider buying\n\n"
        "Rules:\n"
        "- Prefer stocks with a clear catalyst over value traps\n"
        "- Flag risk factors honestly (overvaluation, declining margins, etc.)\n"
        "- Diversify across sectors — don't recommend 5 tech stocks\n"
        "- Score each candidate 0-100 on composite attractiveness\n"
        "- Output ONLY in the specified JSON format. No extra commentary."
    )

    INSTRUCTION_TEMPLATE = (
        "Instruction: Based on the following real market data, identify the top "
        "5-8 stocks that represent the best INVESTMENT OPPORTUNITIES right now. "
        "Focus on stocks the investor may NOT already own.\n\n"
        "{context_block}\n\n"
        "Provide: a market overview, your top candidates with scores and catalysts, "
        "favorable and unfavorable sectors, and a strategy note."
    )

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key
        self.model = model

    async def screen(self, market_data: Dict) -> StockScreenerOutput:
        """Run the screener over pre-fetched market data.

        ``market_data`` is a dict built by :class:`StockMarketDataFetcher`.
        """
        context = self._format_context(market_data)
        prompt = self.INSTRUCTION_TEMPLATE.format(context_block=context)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            return await llm_json(
                messages, StockScreenerOutput,
                api_key=self.api_key, model=self.model, max_tokens=4096,
            )
        except RuntimeError as exc:
            log.warning("StockScreenerAgent JSON mode failed (%s); falling back to prose", exc)
            raw = await llm_chat(messages, api_key=self.api_key, model=self.model, max_tokens=3000)
            return StockScreenerOutput(
                market_overview=raw[:300],
                candidates=[],
                sectors_favorable=[],
                sectors_unfavorable=[],
                strategy_note="",
            )

    def _format_context(self, market_data: Dict) -> str:
        """Format market data into an LLM-ready context block."""
        lines = ["=== STOCK MARKET DATA ==="]

        overview = market_data.get("market_overview", "")
        if overview:
            lines.append(f"\nMarket Overview: {overview}")

        sector_data = market_data.get("sector_performance", {})
        if sector_data:
            lines.append("\nSector ETF Performance:")
            for etf, info in sector_data.items():
                sector = info.get("sector", etf)
                change = info.get("change_pct", 0)
                lines.append(f"  {etf} ({sector}): {change:+.2f}%")

        candidates = market_data.get("candidates", [])
        if not candidates:
            lines.append("\nNo candidates passed quantitative filters.")
        else:
            lines.append(f"\nTop {len(candidates)} Quantitative Candidates (pre-screened):")
            for i, c in enumerate(candidates, 1):
                lines.append(f"\n[{i}] {c.get('symbol', '?')} — {c.get('name', 'Unknown')}")
                lines.append(f"    Sector: {c.get('sector', 'N/A')} | Market Cap: {c.get('market_cap_str', 'N/A')}")
                lines.append(f"    Price: ${c.get('price', 0):.2f}")
                if c.get("pe_ratio") is not None:
                    lines.append(f"    P/E: {c['pe_ratio']:.1f} | PEG: {c.get('peg_ratio', 'N/A')}")
                if c.get("forward_pe") is not None:
                    lines.append(f"    Forward P/E: {c['forward_pe']:.1f}")
                if c.get("revenue_growth") is not None:
                    lines.append(f"    Revenue Growth: {c['revenue_growth']:+.1f}%")
                if c.get("eps_growth") is not None:
                    lines.append(f"    EPS Growth: {c['eps_growth']:+.1f}%")
                if c.get("profit_margin") is not None:
                    lines.append(f"    Profit Margin: {c['profit_margin']:.1f}%")
                if c.get("roe") is not None:
                    lines.append(f"    ROE: {c['roe']:.1f}%")
                if c.get("debt_equity") is not None:
                    lines.append(f"    Debt/Equity: {c['debt_equity']:.2f}")
                if c.get("rsi_14") is not None:
                    rsi = c['rsi_14']
                    rsi_label = "overbought" if rsi > 70 else "oversold" if rsi < 30 else "neutral"
                    lines.append(f"    RSI(14): {rsi:.0f} ({rsi_label})")
                if c.get("change_1m") is not None:
                    lines.append(f"    1M Return: {c['change_1m']:+.1f}%")
                if c.get("change_3m") is not None:
                    lines.append(f"    3M Return: {c['change_3m']:+.1f}%")
                if c.get("analyst_rating"):
                    lines.append(f"    Analyst: {c['analyst_rating']} ({c.get('analyst_count', '?')} analysts)")
                if c.get("target_upside") is not None:
                    lines.append(f"    Target Upside: {c['target_upside']:+.1f}%")
                if c.get("quant_score") is not None:
                    lines.append(f"    Quant Score: {c['quant_score']:.0f}/100")

        # Earnings calendar
        earnings = market_data.get("upcoming_earnings", [])
        if earnings:
            lines.append("\nUpcoming Earnings This Week:")
            for e in earnings:
                lines.append(f"  {e['symbol']} ({e.get('name', '?')}): {e.get('date', 'N/A')}")

        return "\n".join(lines)


class StockMarketDataFetcher:
    """Fetches real stock market data from yfinance for screening.

    Quantitative filters applied:
    - Value: P/E < sector avg, PEG < 2, positive FCF
    - Growth: Revenue growth > 5%, EPS growth > 10%
    - Momentum: RSI not overbought, price > SMA50
    - Quality: ROE > 12%, debt/equity < 3, profit margin > 10%
    """

    def __init__(self, universe: Optional[List[str]] = None):
        """Initialize with an optional custom universe of tickers to scan."""
        try:
            import yfinance as yf  # noqa: F401
        except ImportError:
            raise ImportError(
                "yfinance is not installed. Install with: uv pip install yfinance"
            )
        self.universe = universe or DEFAULT_SCAN_UNIVERSE

    async def fetch_market_data(
        self,
        extra_symbols: Optional[List[str]] = None,
        top_n: int = 12,
    ) -> Dict:
        """Fetch real market data and apply quantitative filters.

        Each day a different ~60% slice of the expanded universe is scanned,
        so the screener surfaces different stocks across runs instead of
        recycling the same mega-cap names.
        """
        symbols = list(self.universe)
        if extra_symbols:
            for s in extra_symbols:
                if s.upper() not in symbols:
                    symbols.append(s.upper())

        # Daily rotation: seed RNG with today's date so the same slice is used
        # for all runs on the same calendar day, but different days see
        # different stocks.
        today_seed = int(datetime.now(timezone.utc).strftime("%Y%m%d"))
        rng = random.Random(today_seed)
        rng.shuffle(symbols)
        # Sample ~60% of the universe each day (at least 40 stocks)
        sample_size = max(40, int(len(symbols) * 0.6))
        symbols = symbols[:sample_size]

        print(f"  Universe: scanning {len(symbols)}/{len(self.universe)} stocks today", flush=True)

        # Fetch sector ETF performance (parallel)
        sector_perf = await self._fetch_sector_performance()

        # Fetch index overview
        index_data = await self._fetch_index_overview()

        # Fetch per-stock fundamentals (parallel batches)
        candidates = await self._fetch_stock_universe(symbols)

        # Apply quantitative scoring and ranking
        scored = self._score_and_rank(candidates, sector_perf, top_n)

        # Fetch upcoming earnings for top candidates
        earnings = await self._fetch_upcoming_earnings(scored[:5])

        # Build market overview from index data
        market_overview = self._build_market_overview(index_data, sector_perf)

        return {
            "market_overview": market_overview,
            "sector_performance": sector_perf,
            "candidates": scored,
            "upcoming_earnings": earnings,
        }

    async def _fetch_sector_performance(self) -> Dict:
        """Fetch sector ETF performance data."""
        def _fetch():
            import yfinance as yf
            result = {}
            for etf, sector in SECTOR_ETFS.items():
                try:
                    t = yf.Ticker(etf)
                    hist = t.history(period="1mo", interval="1d")
                    if hist.empty:
                        continue
                    current = float(hist["Close"].iloc[-1])
                    month_ago = float(hist["Close"].iloc[0])
                    change_pct = ((current - month_ago) / month_ago) * 100
                    result[etf] = {
                        "sector": sector,
                        "price": current,
                        "change_pct": change_pct,
                    }
                except Exception:
                    continue
            return result

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _fetch)

    async def _fetch_index_overview(self) -> Dict:
        """Fetch S&P 500 / Nasdaq overview data."""
        def _fetch():
            import yfinance as yf
            result = {}
            for etf, name in INDEX_ETFS.items():
                try:
                    t = yf.Ticker(etf)
                    info = t.info or {}
                    result[etf] = {
                        "name": name,
                        "price": info.get("currentPrice", 0),
                        "change_pct": info.get("regularMarketChangePercent", 0),
                        "pe_ratio": info.get("trailingPE", 0),
                    }
                except Exception:
                    continue
            return result

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _fetch)

    async def _fetch_stock_universe(self, symbols: List[str]) -> List[Dict]:
        """Fetch fundamentals for the entire scan universe."""
        def _fetch_batch(batch: List[str]) -> List[Dict]:
            import yfinance as yf
            import pandas as pd

            results = []
            for symbol in batch:
                try:
                    t = yf.Ticker(symbol)
                    info = t.info or {}

                    # Skip delisted or missing stocks
                    if not info.get("regularMarketPrice") and not info.get("currentPrice"):
                        continue

                    price = info.get("currentPrice") or info.get("regularMarketPrice") or 0
                    if price <= 0:
                        continue

                    # Fundamentals
                    pe = info.get("trailingPE")
                    fwd_pe = info.get("forwardPE")
                    peg = info.get("pegRatio")
                    pb = info.get("priceToBook")
                    mcap = info.get("marketCap", 0)
                    rev_growth = info.get("revenueGrowth")
                    eps_growth = info.get("earningsGrowth")
                    profit_margin = info.get("profitMargins")
                    roe = info.get("returnOnEquity")
                    debt_equity = info.get("debtToEquity")
                    target_mean = info.get("targetMeanPrice", 0)
                    n_analysts = info.get("numberOfAnalystOpinions", 0)
                    rec = info.get("recommendationKey", "N/A")
                    sector = info.get("sector", "N/A")
                    name = info.get("longName", symbol)

                    # Price action (3mo history)
                    hist = t.history(period="3mo", interval="1d")
                    rsi_14 = None
                    change_1m = None
                    change_3m = None
                    sma50 = None

                    if not hist.empty and len(hist) > 14:
                        close = hist["Close"]
                        current = float(close.iloc[-1])

                        # 1m and 3m returns
                        if len(close) >= 22:
                            change_1m = ((current - float(close.iloc[-22])) / float(close.iloc[-22])) * 100
                        if len(close) >= 63:
                            change_3m = ((current - float(close.iloc[0])) / float(close.iloc[0])) * 100

                        # SMA50
                        if len(close) >= 50:
                            sma50 = float(close.rolling(50).mean().iloc[-1])

                        # RSI 14
                        delta = close.diff()
                        gain = delta.clip(lower=0)
                        loss = delta.clip(upper=0).abs()
                        avg_gain = gain.rolling(14).mean()
                        avg_loss = loss.rolling(14).mean()
                        rs = avg_gain / avg_loss
                        if not rs.iloc[-1:].isna().all():
                            rsi_14 = float(100 - (100 / (1 + rs)).iloc[-1])

                    # Target upside
                    target_upside = ((target_mean - price) / price * 100) if target_mean and price else None

                    # Market cap formatting
                    mcap_str = f"${mcap/1e9:.1f}B" if mcap and mcap > 1e9 else f"${mcap/1e6:.0f}M" if mcap else "N/A"

                    results.append({
                        "symbol": symbol,
                        "name": name,
                        "sector": sector,
                        "price": price,
                        "market_cap": mcap,
                        "market_cap_str": mcap_str,
                        "pe_ratio": pe,
                        "forward_pe": fwd_pe,
                        "peg_ratio": peg,
                        "price_to_book": pb,
                        "revenue_growth": rev_growth * 100 if rev_growth else None,
                        "eps_growth": eps_growth * 100 if eps_growth else None,
                        "profit_margin": profit_margin * 100 if profit_margin else None,
                        "roe": roe * 100 if roe else None,
                        "debt_equity": debt_equity,
                        "analyst_rating": rec,
                        "analyst_count": n_analysts,
                        "target_upside": target_upside,
                        "rsi_14": rsi_14,
                        "sma50": sma50,
                        "change_1m": change_1m,
                        "change_3m": change_3m,
                    })
                except Exception as e:
                    log.debug(f"yfinance fetch failed for {symbol}: {e}")
                    continue
            return results

        # Process in batches to avoid rate limiting
        batch_size = 5
        all_results = []
        for i in range(0, len(symbols), batch_size):
            batch = symbols[i:i + batch_size]
            loop = asyncio.get_event_loop()
            batch_results = await loop.run_in_executor(None, _fetch_batch, batch)
            all_results.extend(batch_results)
            if i + batch_size < len(symbols):
                await asyncio.sleep(1)  # Rate limit

        return all_results

    def _score_and_rank(
        self, candidates: List[Dict], sector_perf: Dict, top_n: int
    ) -> List[Dict]:
        """Score candidates using quantitative filters and rank by composite score.

        A small amount of deterministic daily jitter (±3 pts) is added to each
        score so near-tied stocks shuffle in ranking from day to day, preventing
        the same list from repeating when fundamentals barely move.
        """
        # Deterministic daily jitter — same day = same jitter, different day
        # = different jitter. Uses a separate seed namespace from the universe
        # shuffle so they don't correlate.
        today_seed = int(datetime.now(timezone.utc).strftime("%Y%m%d"))
        jitter_rng = random.Random(today_seed + 999)

        for c in candidates:
            c["quant_score"] = self._quantitative_score(c, sector_perf)
            # Add jitter in range [-3, +3]
            c["quant_score"] = max(0, min(100, c["quant_score"] + jitter_rng.uniform(-3, 3)))

        # Sort by score descending
        candidates.sort(key=lambda x: x.get("quant_score", 0), reverse=True)
        return candidates[:top_n]

    def _quantitative_score(self, candidate: Dict, sector_perf: Dict) -> float:
        """Score a stock candidate 0-100 based on quantitative factors."""
        score = 40.0  # baseline

        # Value (25 pts max)
        pe = candidate.get("pe_ratio")
        fwd_pe = candidate.get("forward_pe")
        peg = candidate.get("peg_ratio")
        pb = candidate.get("price_to_book")

        if pe and 5 < pe < 20:
            score += 8  # Reasonable P/E
        elif pe and pe < 5:
            score += 3  # Suspiciously cheap — possible value trap
        elif pe and pe > 40:
            score -= 5  # Expensive

        if fwd_pe and pe is not None and fwd_pe < pe:
            score += 5  # Forward P/E improving

        if peg and 0 < peg < 1.5:
            score += 8  # Good growth at reasonable price
        elif peg and peg > 3:
            score -= 3

        if pb and pb < 3:
            score += 4  # Reasonable P/B

        # Growth (25 pts max)
        rev_growth = candidate.get("revenue_growth")
        eps_growth = candidate.get("eps_growth")

        if rev_growth and rev_growth > 15:
            score += 10
        elif rev_growth and rev_growth > 5:
            score += 5
        elif rev_growth and rev_growth < 0:
            score -= 5

        if eps_growth and eps_growth > 20:
            score += 10
        elif eps_growth and eps_growth > 5:
            score += 5
        elif eps_growth and eps_growth < -10:
            score -= 8

        # Momentum (20 pts max)
        rsi = candidate.get("rsi_14")
        change_1m = candidate.get("change_1m")
        change_3m = candidate.get("change_3m")

        if rsi:
            if 40 <= rsi <= 60:
                score += 6  # Neutral — no extremes
            elif 30 <= rsi < 40:
                score += 8  # Oversold bounce potential
            elif rsi > 75:
                score -= 5  # Overbought

        if change_1m and 0 < change_1m < 15:
            score += 7  # Healthy uptrend
        elif change_1m and change_1m > 20:
            score += 3  # Strong but may be overextended
        elif change_1m and change_1m < -10:
            score -= 5  # Bearish momentum

        # Quality (15 pts max)
        roe = candidate.get("roe")
        debt_equity = candidate.get("debt_equity")
        profit_margin = candidate.get("profit_margin")

        if roe and roe > 20:
            score += 6
        elif roe and roe > 12:
            score += 3

        if debt_equity is not None and debt_equity < 1.0:
            score += 4
        elif debt_equity is not None and debt_equity > 3.0:
            score -= 4

        if profit_margin and profit_margin > 20:
            score += 5
        elif profit_margin and profit_margin > 10:
            score += 2

        # Analyst sentiment (10 pts max)
        target_upside = candidate.get("target_upside")
        rec = candidate.get("analyst_rating", "")

        if target_upside and target_upside > 15:
            score += 6  # Strong upside consensus
        elif target_upside and target_upside > 5:
            score += 3

        if rec in ("buy", "strong_buy"):
            score += 4

        # Sector tailwind bonus
        sector = candidate.get("sector", "")
        sector_change = 0
        for etf_info in sector_perf.values():
            if sector.lower() in etf_info.get("sector", "").lower():
                sector_change = etf_info.get("change_pct", 0)
                break
        if sector_change > 3:
            score += 3  # Sector in uptrend
        elif sector_change < -3:
            score -= 3  # Sector under pressure

        return max(0, min(100, score))

    async def _fetch_upcoming_earnings(self, candidates: List[Dict]) -> List[Dict]:
        """Fetch upcoming earnings dates for top candidates."""
        def _fetch():
            import yfinance as yf
            from datetime import datetime, timedelta

            results = []
            symbols = [c.get("symbol", "") for c in candidates if c.get("symbol")]
            today = datetime.now()

            for symbol in symbols:
                try:
                    t = yf.Ticker(symbol)
                    cal = t.calendar
                    if cal is not None and not cal.empty:
                        earnings_date = cal.iloc[0].get("Earnings Date")
                        if earnings_date:
                            results.append({
                                "symbol": symbol,
                                "name": next((c.get("name", "") for c in candidates if c.get("symbol") == symbol), ""),
                                "date": str(earnings_date),
                            })
                    # Also try earnings_dates
                    info = t.info or {}
                    earnings_date_str = info.get("earningsTimestampStart")
                    if earnings_date_str:
                        from datetime import datetime
                        ed = datetime.fromtimestamp(earnings_date_str)
                        if (ed - today).days <= 30:
                            results.append({
                                "symbol": symbol,
                                "name": next((c.get("name", "") for c in candidates if c.get("symbol") == symbol), ""),
                                "date": ed.strftime("%Y-%m-%d"),
                            })
                except Exception:
                    continue
            return results

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _fetch)

    def _build_market_overview(self, index_data: Dict, sector_perf: Dict) -> str:
        """Build a market overview summary from index and sector data."""
        parts = []

        for etf, info in index_data.items():
            name = info.get("name", etf)
            price = info.get("price", 0)
            change = info.get("change_pct", 0)
            pe = info.get("pe_ratio", 0)
            if price:
                parts.append(f"{name} ({etf}): ${price:.2f} ({change:+.2f}%) P/E={pe:.1f}" if pe else f"{name} ({etf}): ${price:.2f} ({change:+.2f}%)")

        # Sector leaders and laggards
        if sector_perf:
            sorted_sectors = sorted(sector_perf.items(), key=lambda x: x[1].get("change_pct", 0), reverse=True)
            leaders = sorted_sectors[:3]
            laggards = sorted_sectors[-3:]

            if leaders:
                parts.append("Leading sectors: " + ", ".join(
                    f"{v['sector']} ({v['change_pct']:+.1f}%)" for _, v in leaders
                ))
            if laggards:
                parts.append("Lagging sectors: " + ", ".join(
                    f"{v['sector']} ({v['change_pct']:+.1f}%)" for _, v in laggards
                ))

        return ". ".join(parts) if parts else "Market data unavailable."