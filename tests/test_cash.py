"""cash_gold_reserve ledger (ТЗ §5 target_allocations) — real balance, not a
permanently 'missing' sector."""
import pytest

from services import db, portfolio


def test_cash_balance_starts_at_zero():
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert db.cash_balance(conn) == 0.0
    conn.close()


def test_deposit_and_withdraw_net_correctly():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_cash(conn, "deposit", 500.0, note="paycheck")
    db.record_cash(conn, "deposit", 100.0)
    db.record_cash(conn, "withdraw", 150.0, note="moved to broker")
    assert db.cash_balance(conn) == 450.0
    conn.close()


def test_record_cash_rejects_bad_action():
    conn = db.connect(":memory:")
    db.init_db(conn)
    try:
        db.record_cash(conn, "yolo", 100.0)
        assert False, "should have raised"
    except ValueError:
        pass
    conn.close()


@pytest.mark.parametrize("amount", [0.0, -1.0, -500.0])
def test_record_cash_rejects_zero_and_negative_amount(amount):
    conn = db.connect(":memory:")
    db.init_db(conn)
    with pytest.raises(ValueError):
        db.record_cash(conn, "deposit", amount)
    with pytest.raises(ValueError):
        db.record_cash(conn, "withdraw", amount)
    assert db.cash_balance(conn) == 0.0     # rejected calls must not touch the ledger
    conn.close()


def test_cash_ledger_recent_orders_newest_first():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_cash(conn, "deposit", 100.0, executed_at="2026-06-01T00:00:00")
    db.record_cash(conn, "deposit", 200.0, executed_at="2026-06-15T00:00:00")
    rows = db.cash_ledger_recent(conn, limit=5)
    assert rows[0]["amount"] == 200.0 and rows[1]["amount"] == 100.0
    conn.close()


def test_cash_net_since_only_counts_window():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_cash(conn, "deposit", 1000.0, executed_at="2026-05-01T00:00:00")  # before window
    db.record_cash(conn, "deposit", 200.0, executed_at="2026-06-20T00:00:00")   # in window
    db.record_cash(conn, "withdraw", 50.0, executed_at="2026-06-25T00:00:00")   # in window
    assert db.cash_net_since(conn, "2026-06-01T00:00:00") == 150.0
    assert db.cash_balance(conn) == 1150.0    # total balance unaffected by the window
    conn.close()


# --- record_buy: positive-number validation ---------------------------------
def test_record_buy_rejects_nonpositive_price_or_quantity():
    conn = db.connect(":memory:")
    db.init_db(conn)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", 0.0, 5.0)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", -10.0, 5.0)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", 100.0, 0.0)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", 100.0, -5.0)
    assert db.get_holding(conn, "XLV") is None      # nothing recorded
    conn.close()


def test_record_buy_rejects_bad_source():
    conn = db.connect(":memory:")
    db.init_db(conn)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", 100.0, 5.0, source="piggy_bank")
    assert db.get_holding(conn, "XLV") is None
    conn.close()


def test_record_buy_rejects_bad_mode():
    conn = db.connect(":memory:")
    db.init_db(conn)
    with pytest.raises(ValueError):
        db.record_buy(conn, "XLV", 100.0, 5.0, mode="bogus")
    assert db.get_holding(conn, "XLV") is None
    conn.close()


# --- record_buy: mixed-mode holding guard ------------------------------------
# holdings.ticker is UNIQUE (one row per ticker, not per (ticker, mode)) — see
# the "Mixed-mode holdings" note in db.record_buy's docstring / README for the
# alternatives considered and why "reject with a clear error" was judged safest.
def test_record_buy_rejects_mixed_mode_on_open_position():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "NVDA", 100.0, 0.2, sector="ai_semiconductors", mode="opportunity")
    with pytest.raises(ValueError, match="already has an open opportunity position"):
        db.record_buy(conn, "NVDA", 100.0, 0.1, sector="ai_semiconductors", mode="core")
    # rejected attempt must not have touched anything — no dangling transaction, no merge
    row = db.get_holding(conn, "NVDA")
    assert row["mode"] == "opportunity" and row["quantity"] == pytest.approx(0.2)
    tx = conn.execute("SELECT COUNT(*) c FROM transactions WHERE ticker='NVDA'").fetchone()
    assert tx["c"] == 1
    conn.close()


def test_record_buy_same_mode_still_merges_quantity():
    """Regression: adding to an EXISTING position in the SAME mode must keep
    working exactly as before (weighted-average cost, quantity summed)."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "NVDA", 100.0, 1.0, sector="ai_semiconductors", mode="opportunity")
    db.record_buy(conn, "NVDA", 200.0, 1.0, sector="ai_semiconductors", mode="opportunity")
    row = db.get_holding(conn, "NVDA")
    assert row["quantity"] == pytest.approx(2.0)
    assert row["avg_price"] == pytest.approx(150.0)
    conn.close()


def test_record_buy_allows_mode_change_when_prior_position_is_closed():
    """A fully-sold (quantity=0) or `planned` (never bought) holding has
    nothing to conflict with — a fresh mode is free to differ."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.add_planned(conn, "FCX", "critical_minerals_copper_uranium", "watching")  # mode='core', qty=0
    db.record_buy(conn, "FCX", 40.0, 1.0, sector="critical_minerals_copper_uranium",
                  mode="speculative")   # should NOT raise — prior position was qty=0
    row = db.get_holding(conn, "FCX")
    assert row["mode"] == "speculative" and row["quantity"] == pytest.approx(1.0)
    conn.close()


def test_record_buy_allows_mode_change_after_full_sell():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_buy(conn, "NVDA", 100.0, 1.0, sector="ai_semiconductors", mode="core")
    db.record_sell(conn, "NVDA", 110.0, 1.0)   # closes the position (qty -> 0)
    db.record_buy(conn, "NVDA", 100.0, 1.0, sector="ai_semiconductors", mode="opportunity")
    row = db.get_holding(conn, "NVDA")
    assert row["mode"] == "opportunity" and row["quantity"] == pytest.approx(1.0)
    conn.close()


# --- cash accounting model: source=cash vs source=broker (no double-count) --
def test_bought_source_cash_withdraws_and_avoids_book_value_double_count():
    """The concrete scenario the fix targets: deposit $1000, spend $500 of it
    on stock. Total money in the system is still $1000 — book value must NOT
    show $1500 (that would be double-counting the $500 as both "cash on
    hand" AND "stock bought")."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_cash(conn, "deposit", 1000.0)
    db.record_buy(conn, "XLV", 100.0, 5.0, sector="healthcare_medtech_pharma",
                  mode="core", source="cash")
    assert db.cash_balance(conn) == 500.0        # 1000 - 500

    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    quotes = {"XLV": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, {"healthcare_medtech_pharma": 20},
                                  cash_balance=db.cash_balance(conn))
    assert state.long_term_book_value == 1000.0   # NOT 1500 — 500 stock + 500 cash
    conn.close()


def test_bought_source_broker_leaves_cash_reserve_untouched():
    """Default (source="broker"): the $500 is assumed to come from OUTSIDE
    the tracked cash reserve (e.g. straight from a paycheck) — the $1000
    deposit and the $500 stock purchase are genuinely separate money, so book
    value of $1500 here is correct, not a bug."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.record_cash(conn, "deposit", 1000.0)
    db.record_buy(conn, "XLV", 100.0, 5.0, sector="healthcare_medtech_pharma", mode="core")
    assert db.cash_balance(conn) == 1000.0       # untouched

    holdings = db.rows_to_dicts(db.get_holdings(conn, include_zero=False))
    quotes = {"XLV": {"price": 100.0}}
    state = portfolio.build_state(holdings, quotes, {"healthcare_medtech_pharma": 20},
                                  cash_balance=db.cash_balance(conn))
    assert state.long_term_book_value == 1500.0   # genuinely separate money
    conn.close()
