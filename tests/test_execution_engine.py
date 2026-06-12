"""Tests for the execution engine."""
import os
import tempfile

import pytest

from cryptocrat.execution.engine import PaperExecution, LiveExecution
from cryptocrat.data.state import StateDB
from cryptocrat.agents.schemas import Signal, TraderAction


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


class FakeNotifier:
    """Stub notifier that records messages instead of sending them."""
    def __init__(self):
        self.messages = []

    def send(self, text: str) -> None:
        self.messages.append(("send", text))

    def send_sync(self, text: str) -> None:
        self.messages.append(("send_sync", text))


class FakeConfig:
    class Risk:
        starting_equity_usd = 10.0
    risk = Risk()


class TestPaperExecution:
    def test_fill_price_long(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        assert engine.fill_price(100.0, "long") == 100.0 * (1 + 2.0 / 10_000)

    def test_fill_price_short(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        assert engine.fill_price(100.0, "short") == 100.0 * (1 - 2.0 / 10_000)

    def test_unrealized_pnl_long(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos = {"side": "long", "entry_price": 100.0, "size_usd": 10.0}
        assert engine.unrealized_pnl(pos, 110.0) == pytest.approx(1.0)
        assert engine.unrealized_pnl(pos, 90.0) == pytest.approx(-1.0)

    def test_unrealized_pnl_short(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos = {"side": "short", "entry_price": 100.0, "size_usd": 10.0}
        assert engine.unrealized_pnl(pos, 90.0) == pytest.approx(1.0)
        assert engine.unrealized_pnl(pos, 110.0) == pytest.approx(-1.0)

    def test_check_stop_hit_long(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos = {"side": "long", "stop_loss": 95.0}
        assert engine.check_stop_hit(pos, 94.0) is True
        assert engine.check_stop_hit(pos, 95.0) is True
        assert engine.check_stop_hit(pos, 96.0) is False

    def test_check_stop_hit_short(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos = {"side": "short", "stop_loss": 105.0}
        assert engine.check_stop_hit(pos, 106.0) is True
        assert engine.check_stop_hit(pos, 105.0) is True
        assert engine.check_stop_hit(pos, 104.0) is False

    def test_check_stop_hit_no_stop(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos = {"side": "long", "stop_loss": None}
        assert engine.check_stop_hit(pos, 1.0) is False

    def test_execute_entry(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        sig = Signal(
            action=TraderAction.OPEN_LONG,
            side="long",
            entry_price=100.0,
            stop_loss=95.0,
            size_usd=5.0,
            reason="ema_cross_up",
        )
        pos_id = engine.execute_entry("ema_cross", "BTC", sig, 5.0, 100.0)
        assert pos_id is not None
        open_pos = temp_db.get_open_position("ema_cross", "BTC")
        assert open_pos is not None
        assert open_pos["side"] == "long"
        assert len(notifier.messages) == 1

    def test_execute_exit(self, temp_db):
        notifier = FakeNotifier()
        engine = PaperExecution(temp_db, notifier, FakeConfig())
        pos_id = temp_db.open_position("ema_cross", "BTC", "long", 100.0, 10.0, 95.0)
        pos = temp_db.get_open_position("ema_cross", "BTC")
        fill = engine.execute_exit("ema_cross", "BTC", pos, 110.0, "cross_exit")
        assert fill.pnl_usd > 0
        assert temp_db.get_open_position("ema_cross", "BTC") is None
        assert len(notifier.messages) == 1


class TestLiveExecution:
    def test_fill_price_stub(self, temp_db):
        notifier = FakeNotifier()
        engine = LiveExecution(temp_db, notifier, FakeConfig())
        assert engine.fill_price(100.0, "long") == 100.0

    def test_fee_bps(self, temp_db):
        notifier = FakeNotifier()
        engine = LiveExecution(temp_db, notifier, FakeConfig())
        assert engine.fee_bps == 3.5
