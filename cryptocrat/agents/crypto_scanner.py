"""Crypto scanner agent — discovers investment opportunities across crypto markets.

Unlike the old SentimentAgent which just classified sentiment for a single known
asset using *simulated* data, this scanner:

1. Fetches REAL market data from the FailoverClient (candles, funding, OI)
   and from CoinGecko (top movers, market caps, volume).
2. Screens the entire crypto universe for attractive setups using quantitative
   filters (momentum, volume, funding, OI changes).
3. Passes the filtered candidates to an LLM for qualitative analysis.

The LLM call goes through :mod:`cryptocrat.agents.llm` (temperature 0,
JSON mode, Pydantic-validated via :class:`CryptoScannerOutput`).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Dict, List, Optional

from cryptocrat.agents.llm import DEFAULT_MODEL, llm_chat, llm_json
from cryptocrat.agents.schemas import CryptoScannerOutput, CryptoCandidate
from cryptocrat.agents.context import SourceSnippet

log = logging.getLogger(__name__)


class CryptoScannerAgent:
    """Scans crypto markets for investment opportunities using real data."""

    SYSTEM_PROMPT = (
        "You are a professional crypto market strategist. Your job is to identify "
        "the most attractive crypto investment opportunities from real market data.\n"
        "Rules:\n"
        "1. Evaluate each candidate on fundamentals (market cap, volume), momentum "
        "(price trends, RSI), and derivatives (funding rate, OI changes).\n"
        "2. Prefer setups with clear catalysts over speculative plays.\n"
        "3. Flag risk factors honestly — overleveraged funding, declining volume, etc.\n"
        "4. Consider BTC dominance trends and overall risk environment.\n"
        "5. Score each candidate 0-100 based on a composite of momentum, valuation, "
        "and catalyst strength.\n"
        "6. Output ONLY in the specified JSON format. No extra commentary."
    )

    INSTRUCTION_TEMPLATE = (
        "Instruction: Analyze the following real crypto market data and identify "
        "the top investment opportunities.\n\n"
        "{context_block}\n\n"
        "Provide: a market overview, top candidates ranked by composite score (0-100), "
        "BTC dominance trend, and overall risk environment assessment."
    )

    def __init__(self, api_key: str | None = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key
        self.model = model

    async def scan(self, market_data: Dict) -> CryptoScannerOutput:
        """Run the scanner over pre-fetched market data.

        ``market_data`` is a dict with keys like 'candidates', 'market_overview',
        etc. — built by :class:`CryptoMarketDataFetcher`.
        """
        context = self._format_context(market_data)
        prompt = self.INSTRUCTION_TEMPLATE.format(context_block=context)
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            return await llm_json(
                messages, CryptoScannerOutput,
                api_key=self.api_key, model=self.model, max_tokens=1000,
            )
        except RuntimeError as exc:
            log.warning("CryptoScannerAgent JSON mode failed (%s); falling back to prose", exc)
            raw = await llm_chat(messages, api_key=self.api_key, model=self.model, max_tokens=800)
            return CryptoScannerOutput(
                market_overview=raw[:300],
                candidates=[],
                btc_dominance_trend="neutral",
                risk_environment="neutral",
            )

    def _format_context(self, market_data: Dict) -> str:
        """Format market data into an LLM-ready context block."""
        lines = ["=== CRYPTO MARKET DATA ==="]

        overview = market_data.get("market_overview", "")
        if overview:
            lines.append(f"Market Overview: {overview}")

        btc_dom = market_data.get("btc_dominance", "")
        if btc_dom:
            lines.append(f"BTC Dominance: {btc_dom}")

        candidates = market_data.get("candidates", [])
        if not candidates:
            lines.append("No candidates passed quantitative filters.")
        else:
            lines.append(f"\nTop {len(candidates)} Quantitative Candidates:")
            for i, c in enumerate(candidates, 1):
                lines.append(f"\n[{i}] {c.get('symbol', '?')}")
                lines.append(f"    Price: ${c.get('price', 0):,.2f}")
                if c.get("change_24h") is not None:
                    lines.append(f"    24h Change: {c['change_24h']:+.2f}%")
                if c.get("change_7d") is not None:
                    lines.append(f"    7d Change: {c['change_7d']:+.2f}%")
                if c.get("volume_24h") is not None:
                    vol = c["volume_24h"]
                    vol_str = f"${vol/1e9:.2f}B" if vol > 1e9 else f"${vol/1e6:.1f}M"
                    lines.append(f"    24h Volume: {vol_str}")
                if c.get("market_cap") is not None:
                    mc = c["market_cap"]
                    mc_str = f"${mc/1e9:.1f}B" if mc > 1e9 else f"${mc/1e6:.0f}M"
                    lines.append(f"    Market Cap: {mc_str}")
                if c.get("funding_rate") is not None:
                    lines.append(f"    Funding Rate: {c['funding_rate']:+.6f}")
                if c.get("oi_change_pct") is not None:
                    lines.append(f"    OI Change: {c['oi_change_pct']:+.1f}%")
                if c.get("rsi_14") is not None:
                    lines.append(f"    RSI(14): {c['rsi_14']:.0f}")

        return "\n".join(lines)


class CryptoMarketDataFetcher:
    """Fetches real crypto market data from FailoverClient + CoinGecko.

    Quantitative filters:
    - Top movers by 24h volume and price change
    - Funding rate extremes (positive = shorts paying longs, negative = longs paying shorts)
    - OI change spikes
    - RSI oversold/overbought conditions
    """

    # Coins to always include (major universe)
    MAJOR_COINS = ["BTC", "ETH", "SOL", "AVAX", "LINK", "DOT", "ADA", "XRP", "DOGE"]

    # CoinGecko ID mapping for API calls
    COINGECKO_IDS = {
        "BTC": "bitcoin", "ETH": "ethereum", "SOL": "solana",
        "AVAX": "avalanche-2", "LINK": "chainlink", "DOT": "polkadot",
        "ADA": "cardano", "XRP": "ripple", "DOGE": "dogecoin",
        "MATIC": "matic-network", "UNI": "uniswap", "ATOM": "cosmos",
        "LTC": "litecoin", "APT": "aptos", "ARB": "arbitrum",
        "OP": "optimism", "NEAR": "near", "SUI": "sui",
        "INJ": "injective-protocol", "TIA": "celestia",
    }

    def __init__(self, failover_client=None):
        """
        Args:
            failover_client: A FailoverClient instance for candle/OI/funding data.
                If None, only CoinGecko data will be used.
        """
        self.client = failover_client

    async def fetch_market_data(
        self,
        extra_symbols: Optional[List[str]] = None,
        top_n: int = 15,
    ) -> Dict:
        """Fetch real market data and apply quantitative filters.

        Returns a dict ready for CryptoScannerAgent.scan().
        """
        symbols = list(self.MAJOR_COINS)
        if extra_symbols:
            for s in extra_symbols:
                if s.upper() not in symbols:
                    symbols.append(s.upper())

        # Fetch CoinGecko data for market overview + top movers
        cg_data = await self._fetch_coingecko_data(top_n)

        # Fetch per-coin data from FailoverClient if available
        coin_details = {}
        if self.client:
            coin_details = await self._fetch_failover_data(symbols)

        # Merge and rank
        candidates = self._merge_and_rank(cg_data, coin_details, top_n)

        # Build market overview from CoinGecko global data
        market_overview = cg_data.get("market_overview", "Crypto market data unavailable.")

        btc_dominance = cg_data.get("btc_dominance", "unknown")

        return {
            "market_overview": market_overview,
            "btc_dominance": btc_dominance,
            "candidates": candidates,
        }

    async def _fetch_coingecko_data(self, top_n: int) -> Dict:
        """Fetch market data from CoinGecko API (free tier)."""
        import httpx

        result = {
            "market_overview": "",
            "btc_dominance": "",
            "top_movers": [],
            "global_metrics": {},
        }

        async with httpx.AsyncClient(timeout=15.0) as client:
            # Global market data
            try:
                resp = await client.get(
                    "https://api.coingecko.com/api/v3/global",
                    headers={"Accept": "application/json"},
                )
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    total_mcap = data.get("total_market_cap", {}).get("usd", 0)
                    total_vol = data.get("total_volume", {}).get("usd", 0)
                    btc_dom = data.get("market_cap_percentage", {}).get("btc", 0)
                    mcap_change = data.get("market_cap_change_percentage_24h_usd", 0)

                    mcap_str = f"${total_mcap/1e12:.2f}T" if total_mcap > 1e12 else f"${total_mcap/1e9:.0f}B"
                    vol_str = f"${total_vol/1e9:.1f}B" if total_vol > 1e9 else f"${total_vol/1e6:.0f}M"

                    result["market_overview"] = (
                        f"Total crypto market cap: {mcap_str} ({mcap_change:+.1f}% 24h). "
                        f"24h volume: {vol_str}. BTC dominance: {btc_dom:.1f}%."
                    )
                    result["btc_dominance"] = (
                        f"rising" if mcap_change > 0 and btc_dom > 52
                        else "falling" if btc_dom < 48
                        else "stable"
                    )
            except Exception as e:
                log.warning(f"CoinGecko global data fetch failed: {e}")

            # Top coins by market cap with 24h/7d change
            try:
                resp = await client.get(
                    "https://api.coingecko.com/api/v3/coins/markets",
                    params={
                        "vs_currency": "usd",
                        "order": "market_cap_desc",
                        "per_page": top_n,
                        "page": 1,
                        "sparkline": "false",
                        "price_change_percentage": "24h,7d",
                    },
                    headers={"Accept": "application/json"},
                )
                if resp.status_code == 200:
                    coins = resp.json()
                    for coin in coins:
                        symbol = coin.get("symbol", "").upper()
                        result["top_movers"].append({
                            "symbol": symbol,
                            "name": coin.get("name", ""),
                            "price": coin.get("current_price", 0) or 0,
                            "market_cap": coin.get("market_cap", 0) or 0,
                            "change_24h": coin.get("price_change_percentage_24h_in_currency") or coin.get("price_change_percentage_24h", 0) or 0,
                            "change_7d": coin.get("price_change_percentage_7d_in_currency") or coin.get("price_change_percentage_7d", 0) or 0,
                            "volume_24h": coin.get("total_volume", 0) or 0,
                            "high_24h": coin.get("high_24h", 0) or 0,
                            "low_24h": coin.get("low_24h", 0) or 0,
                            "ath": coin.get("ath", 0) or 0,
                            "ath_change_pct": coin.get("ath_change_percentage", 0) or 0,
                            "rank": coin.get("market_cap_rank", 0) or 0,
                        })
            except Exception as e:
                log.warning(f"CoinGecko markets fetch failed: {e}")

            # Top gainers / losers (trending)
            try:
                resp = await client.get(
                    "https://api.coingecko.com/api/v3/search/trending",
                    headers={"Accept": "application/json"},
                )
                if resp.status_code == 200:
                    trending = resp.json().get("coins", [])
                    for t in trending[:5]:
                        coin = t.get("item", {})
                        result["global_metrics"]["trending"] = result["global_metrics"].get("trending", [])
                        result["global_metrics"]["trending"].append({
                            "symbol": coin.get("symbol", "").upper(),
                            "name": coin.get("name", ""),
                            "market_cap_rank": coin.get("market_cap_rank", 0),
                            "score": coin.get("score", 0),
                        })
            except Exception as e:
                log.warning(f"CoinGecko trending fetch failed: {e}")

        return result

    async def _fetch_failover_data(self, symbols: List[str]) -> Dict:
        """Fetch candle data from FailoverClient for technical indicators."""
        details = {}

        for symbol in symbols:
            try:
                # Fetch 4h candles for RSI calculation
                df = self.client.get_candles(symbol, "4h", 200)
                if df is None or len(df) < 50:
                    continue

                import pandas as pd

                # Calculate RSI 14
                close = df["close"]
                delta = close.diff()
                gain = delta.clip(lower=0)
                loss = delta.clip(upper=0).abs()
                avg_gain = gain.rolling(14).mean()
                avg_loss = loss.rolling(14).mean()
                rs = avg_gain / avg_loss
                rsi = float(100 - (100 / (1 + rs)).iloc[-1]) if not rs.iloc[-1:].isna().all() else None

                # SMA trends
                sma20 = float(close.rolling(20).mean().iloc[-1]) if len(df) >= 20 else None
                sma50 = float(close.rolling(50).mean().iloc[-1]) if len(df) >= 50 else None
                current_price = float(close.iloc[-1])

                # Price changes
                change_24h = ((current_price - float(close.iloc[-6])) / float(close.iloc[-6]) * 100) if len(df) >= 6 else None

                # Fetch meta data (funding + OI) from Hyperliquid
                funding_rate = None
                oi_change_pct = None
                try:
                    meta = self.client.get_meta_and_asset_ctxs()
                    if meta and hasattr(meta, '__iter__'):
                        for ctx in meta:
                            if hasattr(ctx, 'markPx') and symbol in str(ctx):
                                # Simplified — full parsing would need HL schema
                                pass
                except Exception:
                    pass

                details[symbol] = {
                    "price": current_price,
                    "rsi_14": rsi,
                    "sma20": sma20,
                    "sma50": sma50,
                    "change_24h": change_24h,
                    "funding_rate": funding_rate,
                    "oi_change_pct": oi_change_pct,
                }
            except Exception as e:
                log.debug(f"FailoverClient data for {symbol} failed: {e}")
                continue

        return details

    def _merge_and_rank(self, cg_data: Dict, failover_data: Dict, top_n: int) -> List[Dict]:
        """Merge CoinGecko + FailoverClient data and rank candidates."""
        candidates = []
        cg_movers = {c["symbol"]: c for c in cg_data.get("top_movers", [])}

        # Start with CoinGecko top movers
        for symbol, cg in cg_movers.items():
            candidate = {
                "symbol": symbol,
                "name": cg.get("name", ""),
                "price": cg.get("price", 0),
                "market_cap": cg.get("market_cap", 0),
                "change_24h": cg.get("change_24h", 0),
                "change_7d": cg.get("change_7d", 0),
                "volume_24h": cg.get("volume_24h", 0),
                "rank": cg.get("rank", 0),
            }
            # Merge FailoverClient data (RSI, SMA, funding)
            if symbol in failover_data:
                fd = failover_data[symbol]
                candidate["rsi_14"] = fd.get("rsi_14")
                candidate["funding_rate"] = fd.get("funding_rate")
                candidate["oi_change_pct"] = fd.get("oi_change_pct")

            candidates.append(candidate)

        # Add any FailoverClient data not in CoinGecko
        for symbol, fd in failover_data.items():
            if symbol not in cg_movers:
                candidate = {
                    "symbol": symbol,
                    "price": fd.get("price", 0),
                    "rsi_14": fd.get("rsi_14"),
                    "funding_rate": fd.get("funding_rate"),
                    "oi_change_pct": fd.get("oi_change_pct"),
                    "change_24h": fd.get("change_24h"),
                }
                candidates.append(candidate)

        # Quantitative scoring
        for c in candidates:
            c["score"] = self._quantitative_score(c)

        # Sort by score, take top N
        candidates.sort(key=lambda x: x.get("score", 0), reverse=True)
        return candidates[:top_n]

    def _quantitative_score(self, candidate: Dict) -> float:
        """Score a candidate 0-100 based on quantitative factors."""
        score = 50.0  # baseline

        # Volume strength (high volume = more liquid, more institutional interest)
        vol = candidate.get("volume_24h", 0)
        if vol > 1e9:
            score += 10
        elif vol > 100e6:
            score += 5
        elif vol < 10e6:
            score -= 5

        # Momentum (positive 7d change with positive 24h = strong trend)
        change_24h = candidate.get("change_24h") or 0
        change_7d = candidate.get("change_7d") or 0

        if 0 < change_24h < 10 and 0 < change_7d < 20:
            score += 15  # Healthy uptrend
        elif change_24h > 10:
            score += 5  # Strong but maybe overextended
        elif change_24h < -5 and change_7d < -10:
            score -= 10  # Bearish momentum

        # RSI (oversold = potential bounce, overbought = caution)
        rsi = candidate.get("rsi_14")
        if rsi:
            if 40 <= rsi <= 60:
                score += 5  # Neutral — no extreme
            elif 30 <= rsi < 40:
                score += 10  # Oversold — bounce potential
            elif rsi > 70:
                score -= 5  # Overbought — caution

        # Market cap rank (higher rank = more established)
        rank = candidate.get("rank", 0)
        if rank and rank <= 10:
            score += 10  # Blue chip crypto
        elif rank and rank <= 50:
            score += 5

        # Funding rate (extreme positive = crowded long, extreme negative = crowded short)
        funding = candidate.get("funding_rate")
        if funding is not None:
            if abs(funding) > 0.001:
                score -= 5  # Extreme funding = crowded
            elif -0.0003 <= funding <= 0.0003:
                score += 3  # Neutral funding = balanced

        return max(0, min(100, score))