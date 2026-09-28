"""Config loader: YAML defaults + .env overrides + validation."""
from __future__ import annotations
import os
import yaml
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


class HyperliquidConfig(BaseModel):
    base_url: str
    account_address: str = ""
    secret_key: str = ""


class UniverseConfig(BaseModel):
    pairs: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])


class EmaCrossConfig(BaseModel):
    enabled: bool = True
    pairs: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    timeframe: str = "15m"
    fast_ema: int = 9
    slow_ema: int = 21
    atr_period: int = 14
    atr_stop_mult: float = 2.0
    risk_per_trade_pct: float = 1.0


class MeanReversionConfig(BaseModel):
    enabled: bool = False
    pairs: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    timeframe: str = "15m"
    bb_period: int = 20
    bb_std: float = 2.0
    rsi_period: int = 14
    atr_period: int = 14
    atr_stop_mult: float = 1.5
    rsi_entry: float = 30.0
    rsi_exit: float = 50.0
    adx_max: float = 25.0
    cooldown_bars: int = 6
    risk_per_trade_pct: float = 1.0


class DonchianBreakoutConfig(BaseModel):
    enabled: bool = False
    pairs: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    timeframe: str = "4h"
    channel_period: int = 20
    ema_fast: int = 50
    ema_slow: int = 200
    atr_period: int = 14
    atr_stop_mult: float = 1.5
    risk_per_trade_pct: float = 1.0


class FundingArbConfig(BaseModel):
    enabled: bool = False


class StrategiesConfig(BaseModel):
    ema_cross: EmaCrossConfig = EmaCrossConfig()
    mean_reversion: MeanReversionConfig = MeanReversionConfig()
    donchian_breakout: DonchianBreakoutConfig = DonchianBreakoutConfig()
    funding_arb: FundingArbConfig = FundingArbConfig()


class RiskConfig(BaseModel):
    starting_equity_usd: float = 10.0
    max_open_positions: int = 2
    max_position_size_usd: float = 5.0
    max_leverage: int = 3
    max_daily_loss_pct: float = 5.0
    max_drawdown_pct: float = 15.0
    max_trades_per_day: int = 6


class TelegramConfig(BaseModel):
    enabled: bool = True
    digest_hour: int = 8
    digest_minute: int = 0
    notify_on_trade: bool = True
    notify_on_error: bool = True


class FMPConfig(BaseModel):
    """Financial Modeling Prep — stock OHLCV failover for Yahoo Finance."""
    enabled: bool = True  # auto-disabled if FMP_API_KEY not set
    retries: int = 2
    backoff_factor: float = 1.0
    timeout: float = 15.0


class FearGreedConfig(BaseModel):
    """Fear & Greed Index — market sentiment regime filter."""
    enabled: bool = True
    extreme_fear_threshold: int = 20  # block new entries at or below
    extreme_greed_threshold: int = 80  # optional: could tighten stops above
    cache_ttl: float = 3600  # seconds


class PathsConfig(BaseModel):
    state_db: str = "state.db"
    logs_dir: str = "logs"


class StockReviewConfig(BaseModel):
    enabled: bool = True
    mode: str = "screener"  # "screener" (discover new stocks) or "watchlist" (review existing)
    symbols: list[str] = Field(default_factory=list)
    debate: bool = False
    top_n: int = 8  # number of screener candidates
    telegram: bool = True


class CryptoReviewConfig(BaseModel):
    enabled: bool = True
    top_n: int = 10  # number of crypto scanner candidates
    telegram: bool = True


class AppConfig(BaseModel):
    mode: str = "paper"
    hyperliquid: HyperliquidConfig
    universe: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    strategies: StrategiesConfig = StrategiesConfig()
    risk: RiskConfig = RiskConfig()
    telegram: TelegramConfig = TelegramConfig()
    stock_review: StockReviewConfig = StockReviewConfig()
    crypto_review: CryptoReviewConfig = CryptoReviewConfig()
    fmp: FMPConfig = FMPConfig()
    fear_greed: FearGreedConfig = FearGreedConfig()
    paths: PathsConfig = PathsConfig()

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: str) -> str:
        if v not in ("paper", "live"):
            raise ValueError(f"mode must be paper|live, got {v!r}")
        return v


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load config.yaml + .env overrides."""
    load_dotenv()  # .env is optional

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config not found: {p.resolve()}")
    raw = yaml.safe_load(p.read_text())

    # env overrides
    if env_mode := os.getenv("CRYPTOCRAT_MODE"):
        raw["mode"] = env_mode
    if env_url := os.getenv("HYPERLIQUID_BASE_URL"):
        raw.setdefault("hyperliquid", {})["base_url"] = env_url
    if env_addr := os.getenv("HYPERLIQUID_ACCOUNT_ADDRESS"):
        raw.setdefault("hyperliquid", {})["account_address"] = env_addr
    if env_key := os.getenv("HYPERLIQUID_SECRET_KEY"):
        raw.setdefault("hyperliquid", {})["secret_key"] = env_key

    return AppConfig(**raw)
