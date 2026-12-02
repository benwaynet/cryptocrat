"""Rails, journal and digest behaviour for the Robinhood agentic track."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from robinhood_agent.digest import render_preflight
from robinhood_agent.journal import Journal
from robinhood_agent.rails import (
    CashInvariantError,
    Decision,
    Rails,
    assert_cash_only,
    check_entry,
    day_trade_count,
)

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


def portfolio(cash="50.00", buying_power="50.0000"):
    return {
        "data": {
            "cash": cash,
            "buying_power": {"buying_power": buying_power, "display_currency": "USD"},
        }
    }


# --------------------------- cash-only invariant ---------------------------

def test_cash_invariant_passes_when_buying_power_equals_cash():
    assert_cash_only(portfolio())


def test_cash_invariant_blocks_buying_power_above_cash():
    with pytest.raises(CashInvariantError):
        assert_cash_only(portfolio(cash="25.00", buying_power="50.0000"))


def test_cash_invariant_fails_closed_on_missing_fields():
    with pytest.raises(CashInvariantError):
        assert_cash_only({"data": {}})
    with pytest.raises(CashInvariantError):
        assert_cash_only({"data": {"cash": "50.00"}})


def test_cash_invariant_accepts_flat_buying_power_shape():
    assert_cash_only({"data": {"cash": "50.00", "buying_power": "50.00"}})


# ------------------------------- entry rails -------------------------------

def entry(**overrides):
    kwargs = dict(
        equities=["F"],
        rails=Rails(),
        open_positions=0,
        deployable_cash=25.0,
        price=12.32,
        day_trades_5bd=0,
        daily_pnl_pct=0.0,
        drawdown_pct=0.0,
        consecutive_losses=0,
        halted=False,
    )
    kwargs.update(overrides)
    return check_entry(**kwargs)


def test_entry_allowed_and_reports_whole_share_count():
    d = entry()
    assert d.allowed and d.detail["whole_shares"] == 2


def test_entry_blocked_when_one_share_does_not_fit():
    d = entry(price=739.13)  # SPY - the original blocker
    assert not d.allowed and "whole-share" in d.reason


def test_entry_blocked_at_max_open_positions():
    d = entry(open_positions=2)
    assert not d.allowed and "max open positions" in d.reason


def test_entry_blocked_by_daily_loss_halt():
    d = entry(daily_pnl_pct=-5.0)
    assert not d.allowed and "daily loss halt" in d.reason


def test_entry_blocked_by_drawdown_halt():
    d = entry(drawdown_pct=-15.0)
    assert not d.allowed and "drawdown halt" in d.reason


def test_entry_blocked_by_pdt_soft_cap_before_regulatory_limit():
    d = entry(day_trades_5bd=3)
    assert not d.allowed and "PDT guard" in d.reason


def test_entry_blocked_during_loss_cooldown():
    d = entry(consecutive_losses=3)
    assert not d.allowed and "cooldown" in d.reason


def test_entry_blocked_when_halted():
    assert not entry(halted=True).allowed


def test_decision_is_truthy_only_when_allowed():
    assert bool(Decision(True, "ok")) is True
    assert bool(Decision(False, "no")) is False


def test_rails_refuse_a_reserve_below_half():
    with pytest.raises(ValueError):
        Rails(cash_reserve_pct=25.0)


# ------------------------------ day-trade count ----------------------------

def test_day_trade_count_counts_same_day_round_trip():
    orders = [
        {"symbol": "F", "side": "buy", "executed_at": "2026-12-01T14:00:00Z"},
        {"symbol": "F", "side": "sell", "executed_at": "2026-12-01T18:00:00Z"},
    ]
    assert day_trade_count(orders, now=NOW, rails=Rails()) == 1


def test_day_trade_count_ignores_separate_days():
    orders = [
        {"symbol": "F", "side": "buy", "executed_at": "2026-11-28T14:00:00Z"},
        {"symbol": "F", "side": "sell", "executed_at": "2026-12-01T18:00:00Z"},
    ]
    assert day_trade_count(orders, now=NOW, rails=Rails()) == 0


def test_day_trade_count_fails_closed_on_unparseable_rows():
    assert day_trade_count([{"symbol": "F", "side": "buy"}], now=NOW, rails=Rails()) == 1


# --------------------------------- journal ---------------------------------

@pytest.fixture()
def journal(tmp_path):
    j = Journal(tmp_path / "journal.db")
    yield j
    j.close()


def test_journal_records_and_reads_events(journal):
    journal.record_proposal("F", "buy", qty=1, price=12.32)
    journal.record_fill("F", "buy", qty=1, price=12.30, notional=12.30, ts=NOW)
    events = journal.events()
    assert len(events) == 2
    assert events[0].kind == "fill"


def test_journal_open_positions_tracks_buys_and_sells(journal):
    journal.record_fill("F", "buy", qty=1, price=12.30, ts=NOW)
    journal.record_fill("T", "buy", qty=1, price=22.80, ts=NOW)
    assert set(journal.open_positions()) == {"F", "T"}
    journal.record_fill("F", "sell", qty=1, price=12.70, pnl_usd=0.40, ts=NOW)
    assert set(journal.open_positions()) == {"T"}


def test_journal_realized_pnl_sums_fills(journal):
    journal.record_fill("F", "sell", qty=1, price=12.70, pnl_usd=0.40, ts=NOW)
    journal.record_fill("T", "sell", qty=1, price=22.10, pnl_usd=-0.70, ts=NOW)
    assert journal.realized_pnl() == pytest.approx(-0.30)


def test_journal_consecutive_losses_stops_at_first_win(journal):
    journal.record_fill("F", "sell", qty=1, pnl_usd=-0.10, ts=NOW)
    journal.record_fill("F", "sell", qty=1, pnl_usd=-0.20, ts=NOW)
    journal.record_fill("T", "sell", qty=1, pnl_usd=0.90, ts=NOW)
    assert journal.consecutive_losses() == 0


def test_journal_day_trade_orders_passes_through_for_pdt_counting(journal):
    journal.record_fill("F", "buy", qty=1, ts=NOW)
    journal.record_fill("F", "sell", qty=1, ts=NOW + timedelta(hours=2))
    orders = journal.day_trade_orders(since=NOW - timedelta(days=1))
    assert day_trade_count(orders, now=NOW, rails=Rails()) == 1


def test_journal_records_halts(journal):
    journal.record_halt("drawdown halt: -15.0%")
    assert journal.last_halt().status.startswith("drawdown halt")


def test_weekly_digest_renders_without_fills(journal):
    text = journal.weekly_digest(now=NOW)
    assert "weekly digest" in text and "No fills this week." in text


def test_weekly_digest_lists_fills_and_pnl(journal):
    journal.record_fill("F", "sell", qty=1, price=12.70, pnl_usd=0.40, ts=NOW)
    text = journal.weekly_digest(now=NOW)
    assert "F" in text and "+0.40" in text


def test_preflight_reports_invariant_and_decision(journal):
    text = render_preflight(
        journal, portfolio=portfolio(), rails=Rails(), day_trades_5bd=0,
        symbol="F", price=12.32, now=NOW,
    )
    assert "Cash-only invariant: PASS" in text
    assert "ALLOW" in text


def test_preflight_surfaces_invariant_failure(journal):
    text = render_preflight(
        journal,
        portfolio=portfolio(cash="25.00", buying_power="50.0000"),
        rails=Rails(),
        day_trades_5bd=0,
        now=NOW,
    )
    assert "Cash-only invariant: FAIL" in text
