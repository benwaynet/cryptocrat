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


class FundingArbConfig(BaseModel):
    enabled: bool = False


class StrategiesConfig(BaseModel):
    ema_cross: EmaCrossConfig = EmaCrossConfig()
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


class PathsConfig(BaseModel):
    state_db: str = "state.db"
    logs_dir: str = "logs"


class AppConfig(BaseModel):
    mode: str = "paper"
    hyperliquid: HyperliquidConfig
    universe: list[str] = Field(default_factory=lambda: ["BTC", "ETH"])
    strategies: StrategiesConfig = StrategiesConfig()
    risk: RiskConfig = RiskConfig()
    telegram: TelegramConfig = TelegramConfig()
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
