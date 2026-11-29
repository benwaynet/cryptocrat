"""Tests for the risk manager."""
import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from cryptocrat.risk.manager import RiskManager, RiskVerdict
from cryptocrat.utils.config import RiskConfig
from cryptocrat.data.state import StateDB


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    db = StateDB(path)
    yield db
    os.unlink(path)
    if os.path.exists(path + "-wal"):
        os.unlink(path + "-wal")
    if os.path.exists(path + "-shm"):
        os.unlink(path + "-shm")


@pytest.fixture
def risk_config():
    return RiskConfig(
        starting_equity_usd=10.0,
        max_open_positions=2,
        max_position_size_usd=5.0,
        max_leverage=3,
        max_daily_loss_pct=5.0,
        max_drawdown_pct=15.0,
        max_trades_per_day=6,
    )


class TestCanOpenNew:
    def test_allows_when_within_limits(self, temp_db, risk_config):
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(2.0)
        assert verdict.allowed is True
        assert verdict.capped_size_usd == 2.0

    def test_blocks_when_kill_switch_active(self, temp_db, risk_config):
        temp_db.set_kill_switch(True, "test")
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(2.0)
        assert verdict.allowed is False
        assert "kill_switch" in verdict.reason

    def test_blocks_when_max_open_positions_reached(self, temp_db, risk_config):
        # Open two positions
        temp_db.open_position("ema_cross", "BTC", "long", 64000.0, 2.0, 63000.0)
        temp_db.open_position("ema_cross", "ETH", "long", 3400.0, 2.0, 3300.0)
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(2.0)
        assert verdict.allowed is False
        assert "max_open_positions" in verdict.reason

    def test_caps_size_to_max_position_size(self, temp_db, risk_config):
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(10.0)
        assert verdict.allowed is True
        assert verdict.capped_size_usd == 5.0
        assert "size_capped" in verdict.reason

    def test_blocks_when_daily_loss_limit_hit(self, temp_db, risk_config):
        # Loss of 6% of starting equity: past the 5% daily limit but below the
        # 15% drawdown rail (which is checked first), so this isolates the daily-loss rule.
        pid = temp_db.open_position("ema_cross", "BTC", "long", 64000.0, 5.0, 63000.0)
        temp_db.close_position(pid, 60000.0, -0.6, "stop_hit")
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(1.0)
        assert verdict.allowed is False
        assert "daily_loss_limit" in verdict.reason

    def test_blocks_when_max_trades_today_reached(self, temp_db, risk_config):
        # Open and close 6 trades
        for i in range(6):
            pid = temp_db.open_position("ema_cross", "BTC", "long", 64000.0, 1.0, 63000.0)
            temp_db.close_position(pid, 64500.0, 0.0078, "cross_exit")
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(1.0)
        assert verdict.allowed is False
        assert "max_trades_today" in verdict.reason

    def test_trips_kill_switch_on_max_drawdown(self, temp_db, risk_config):
        # Create a massive loss to exceed 15% drawdown
        pid = temp_db.open_position("ema_cross", "BTC", "long", 64000.0, 10.0, 63000.0)
        temp_db.close_position(pid, 50000.0, -2.1875, "stop_hit")
        rm = RiskManager(risk_config, temp_db)
        verdict = rm.can_open_new(1.0)
        assert verdict.allowed is False
        assert verdict.tripped_kill_switch is True
        assert temp_db.is_kill_switched()

    def test_blocks_insufficient_equity(self, temp_db, risk_config):
        # Wipe out nearly all equity. Drawdown is checked first, so relax that rail;
        # the loss is booked *yesterday* so the daily-loss rail doesn't pre-empt the check
        # we're actually testing here (nothing left to trade with).
        cfg = RiskConfig(**{**risk_config.model_dump(), "max_drawdown_pct": 100.0})
        pid = temp_db.open_position("ema_cross", "BTC", "long", 64000.0, 10.0, 63000.0)
        yesterday = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        with temp_db._conn() as c:
            c.execute(
                "UPDATE positions SET status='closed', exit_price=?, exit_at=?, pnl_usd=? WHERE id=?",
                (50000.0, yesterday, -9.95, pid),
            )
        rm = RiskManager(cfg, temp_db)
        verdict = rm.can_open_new(0.05)
        assert verdict.allowed is False
        assert "insufficient_equity" in verdict.reason

    def test_manual_resume_clears_kill_switch(self, temp_db, risk_config):
        temp_db.set_kill_switch(True, "test")
        rm = RiskManager(risk_config, temp_db)
        rm.manual_resume()
        assert not temp_db.is_kill_switched()
