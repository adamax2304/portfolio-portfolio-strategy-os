"""Weekly / monthly aggregation (ТЗ §20). In-memory DB, deterministic dates."""
import json

from services import db, reports


class _Cfg:
    reports_cfg = {"benchmark": ["VOO"], "monthly_window_days": 30,
                   "weekly_window_days": 7}


# --- pure helpers -----------------------------------------------------------
def test_win_rate():
    wr = reports.win_rate(["result_win", "result_win", "result_loss", "pending"])
    assert wr["wins"] == 2 and wr["losses"] == 1 and wr["win_rate_pct"] == 66.7
    assert wr["pending"] == 1
    assert reports.win_rate([])["win_rate_pct"] is None


def test_best_worst():
    pos = [{"ticker": "XLV", "unrealized_pnl_pct": 20.0},
           {"ticker": "URA", "unrealized_pnl_pct": -10.0},
           {"ticker": "NVDA", "unrealized_pnl_pct": 5.0},
           {"ticker": "PLAN", "unrealized_pnl_pct": None}]
    best, worst = reports.best_worst(pos)
    assert best[0]["ticker"] == "XLV" and worst[0]["ticker"] == "URA"


def test_return_pct():
    assert reports.return_pct(9000, 10000) == 11.11
    assert reports.return_pct(0, 10) is None
    assert reports.return_pct(100, None) is None


def test_contribution_adjusted_return_pct():
    # 9000 -> 10000 raw delta 11.11%, but $500 of that was a new contribution
    # -> only $500 of the $1000 gain is market-driven -> 500/9000 = 5.56%
    assert reports.contribution_adjusted_return_pct(9000, 10000, 500) == 5.56
    assert reports.contribution_adjusted_return_pct(9000, 10000, 0) == 11.11
    assert reports.contribution_adjusted_return_pct(0, 10000, 0) is None
    assert reports.contribution_adjusted_return_pct(None, 10000, 0) is None


# --- DB-backed reports ------------------------------------------------------
def _seed(conn):
    old = {"portfolio": {"long_term_book_value": 9000, "total_pnl_core": 0,
                         "total_pnl_pct_core": 0, "positions": []}}
    new = {
        "portfolio": {
            "long_term_book_value": 10000, "total_pnl_core": 800, "total_pnl_pct_core": 8.0,
            "positions": [
                {"ticker": "XLV", "unrealized_pnl_pct": 20.0},
                {"ticker": "URA", "unrealized_pnl_pct": -10.0},
                {"ticker": "NVDA", "unrealized_pnl_pct": 5.0},
            ],
        },
        "buy_candidates": [{"ticker": "SMH", "sector": "ai_semiconductors", "score": 9},
                           {"ticker": "ITA", "sector": "defense_aerospace", "score": 7}],
        "sector_weights": [
            {"sector": "ai_semiconductors", "target_pct": 7.5, "actual_pct": 12.0,
             "delta": 4.5, "status": "overweight"},
            {"sector": "healthcare_medtech_pharma", "target_pct": 20, "actual_pct": 15.0,
             "delta": -5.0, "status": "underweight"},
        ],
        "correlation_guardrail": {"combined_weight": 40.0, "max_combined": 58, "exceeded": False},
        "speculative": {"sleeve": {"value": 800, "weight_pct_of_book": 8.0,
                                   "open_trades": 1, "max_open_spec_trades": 5, "exceeded": False}},
        "do_not_buy": [{"ticker": "NVDA", "reason": "valuation extended"}],
        "overheated": [{"ticker": "XLV"}],
    }
    db.save_daily_report(conn, "2026-06-10", json.dumps(old))
    db.save_daily_report(conn, "2026-07-08", json.dumps(new))
    # benchmark VOO 100 -> 110 within window
    for price, when in ((100.0, "2026-06-15T16:00:00"), (110.0, "2026-07-08T16:00:00")):
        conn.execute("INSERT INTO price_snapshots (ticker, price, snapshot_at) VALUES (?,?,?)",
                     ("VOO", price, when))
    # alerts within window: 3 CORE (W,W,L), 1 OPPORTUNITY (W)
    for mode, outcome in (("CORE", "result_win"), ("CORE", "result_win"),
                          ("CORE", "result_loss"), ("OPPORTUNITY", "result_win")):
        conn.execute(
            "INSERT INTO alerts (mode, alert_type, message, outcome, created_at) "
            "VALUES (?,?,?,?,?)", (mode, "x", "x", outcome, "2026-07-01T12:00:00"))
    # Legacy alerts above intentionally remain in the fixture: reports must
    # ignore them for trade performance and use delivered trade signals only.
    for index, (mode, outcome) in enumerate((
        ("core", "result_win"), ("core", "result_win"),
        ("core", "result_loss"), ("opportunity", "result_win"),
    )):
        signal_id = db.save_trade_signal(conn, {
            "ticker": f"T{index}", "mode": mode, "action": "buy", "amount_usd": 10,
            "score": 70, "confidence": 70, "horizon": "test", "thesis": "x",
            "risks": "y", "tradingview_url": "https://example.test",
            "sent_to_telegram": 1, "fingerprint": f"report-{index}",
        })
        conn.execute("UPDATE trade_signals SET created_at=? WHERE id=?",
                     ("2026-07-01T12:00:00", signal_id))
        db.set_trade_signal_outcome(conn, signal_id, outcome)
    # a $500 DCA buy + a $200 cash deposit within the window — these must be
    # backed out of "market performance" (§20 contribution-adjusted return)
    db.record_buy(conn, "XLV", 100.0, 5.0, sector="healthcare_medtech_pharma",
                  mode="core", executed_at="2026-06-20T10:00:00")
    db.record_cash(conn, "deposit", 200.0, executed_at="2026-06-25T10:00:00")
    conn.commit()


def test_weekly_report():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed(conn)
    r = reports.weekly_report(conn, _Cfg())
    assert not r["empty"] and r["date"] == "2026-07-08"
    assert r["book_value"] == 10000
    assert r["best"][0]["ticker"] == "XLV" and r["worst"][0]["ticker"] == "URA"
    assert len(r["next_buys"]) == 2
    assert reports.render_weekly(r).startswith("📅 Weekly")
    conn.close()


def test_monthly_report():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed(conn)
    r = reports.monthly_report(conn, _Cfg())
    assert not r["empty"]
    # raw book delta still 11.11% (9000 -> 10000) — kept, but honestly labeled
    assert r["book_delta_pct"] == 11.11
    # $500 core buy + $200 cash deposit = $700 backed out -> real gain is $300
    # on a $9000 base = 3.33%, NOT the 11.11% raw delta (§20 fix)
    assert r["net_contributions"] == 700.0
    assert r["contribution_adjusted_return_pct"] == 3.33
    assert r["contribution_adjusted_return_pct"] != r["book_delta_pct"]
    assert r["benchmarks"]["VOO"] == 10.0               # 100 -> 110
    assert r["vs_benchmark"]["VOO"] == -6.67             # 3.33 - 10.0
    assert r["win_rate_overall"]["win_rate_pct"] == 75.0   # 3W / 1L
    assert r["win_rate_by_mode"]["CORE"]["win_rate_pct"] == 66.7
    assert r["delivered_signal_count"] == 4
    text = reports.render_monthly(r)
    assert text.startswith("🗓️ Monthly")
    assert "Delivered-signal win-rate" in text
    assert "contributions backed out" in text
    assert "NOT time-weighted/Modified Dietz" in text     # honesty about the method (fix 6)
    conn.close()


def test_monthly_report_contribution_adjustment_after_cash_model_fix():
    """Re-verifies §20 contribution-adjustment against the cash model fix: a
    stock buy funded FROM the tracked cash reserve (source="cash") must NOT
    be double-counted as new money — core_buy_total_since (+$500) and the
    matching cash withdrawal in cash_net_since (-$500) cancel out, so
    net_contributions correctly reflects only the original $1000 deposit,
    not $1500."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    # book starts at 1000 (pre-existing), then: +$1000 cash deposit, -$500 of
    # it spent on stock (source="cash"), +$100 real market gain on that stock
    # -> book ends at 1000 + 1000 + 100 = 2100
    old = {"portfolio": {"long_term_book_value": 1000, "total_pnl_core": 0,
                         "total_pnl_pct_core": 0, "positions": []}}
    new = {"portfolio": {"long_term_book_value": 2100, "total_pnl_core": 100,
                         "total_pnl_pct_core": 20.0, "positions": []},
           "buy_candidates": [], "sector_weights": [],
           "correlation_guardrail": {}, "speculative": {"sleeve": {}},
           "do_not_buy": [], "overheated": []}
    db.save_daily_report(conn, "2026-06-10", json.dumps(old))
    db.save_daily_report(conn, "2026-07-08", json.dumps(new))
    db.record_cash(conn, "deposit", 1000.0, executed_at="2026-06-15T00:00:00")
    db.record_buy(conn, "XLV", 100.0, 5.0, sector="healthcare_medtech_pharma",
                  mode="core", source="cash", executed_at="2026-06-20T00:00:00")
    r = reports.monthly_report(conn, _Cfg())
    # net_contributions = core_buy(+500) - core_sell(0) + cash_net(1000 deposit - 500 withdraw = +500) = 1000
    # NOT 1500 — the source="cash" withdrawal prevents double-counting the $500
    # that moved from the cash pool into the stock pool.
    assert r["net_contributions"] == 1000.0
    # book delta was 1100 (1000 -> 2100); backing out the real $1000 of new
    # money leaves exactly the $100 real gain -> 100/1000 = 10%
    assert r["contribution_adjusted_return_pct"] == 10.0
    conn.close()


def test_monthly_report_counts_opportunity_flows_after_the_first_snapshot():
    conn = db.connect(":memory:")
    db.init_db(conn)
    old = {"portfolio": {"long_term_book_value": 100.0, "positions": []}}
    new = {"portfolio": {"long_term_book_value": 160.0, "positions": []},
           "buy_candidates": [], "sector_weights": [], "correlation_guardrail": {},
           "speculative": {"sleeve": {}}, "do_not_buy": [], "overheated": []}
    db.save_daily_report(conn, "2026-06-10", json.dumps(old))
    db.save_daily_report(conn, "2026-07-08", json.dumps(new))
    db.record_buy(conn, "XLV", 20.0, 1.0, sector="healthcare_medtech_pharma",
                  mode="core", executed_at="2026-06-20T10:00:00")
    db.record_buy(conn, "RKLB", 30.0, 1.0, sector="space_opportunity",
                  mode="opportunity", executed_at="2026-06-21T10:00:00")

    report = reports.monthly_report(conn, _Cfg())
    assert report["contribution_since"] == "2026-06-11"
    assert report["net_contributions"] == 50.0
    assert report["contribution_adjusted_return_pct"] == 10.0
    conn.close()


def test_weekly_report_surfaces_pending_delivered_trade_signal_count():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed(conn)
    r = reports.weekly_report(conn, _Cfg())
    assert r["pending_trade_signals"] == 0
    assert "awaiting a decision" not in reports.render_weekly(r)

    signal_id = db.save_trade_signal(conn, {
        "ticker": "PENDING", "mode": "core", "action": "buy", "amount_usd": 10,
        "score": 70, "confidence": 70, "horizon": "test", "thesis": "x",
        "risks": "y", "tradingview_url": "https://example.test",
        "sent_to_telegram": 1, "fingerprint": "pending-report",
    })
    conn.execute("UPDATE trade_signals SET created_at=? WHERE id=?",
                 ("2026-07-02T09:00:00", signal_id))
    conn.commit()
    r2 = reports.weekly_report(conn, _Cfg())
    assert r2["pending_trade_signals"] == 1
    assert "1 active delivered signal" in reports.render_weekly(r2)
    conn.close()


def test_reports_exclude_legacy_alerts_from_trade_performance():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed(conn)
    # A legacy alert result must not change the actual signal win rate.
    conn.execute(
        "INSERT INTO alerts (mode, alert_type, message, outcome, created_at) "
        "VALUES ('SPECULATIVE','legacy','x','result_loss','2026-07-02T09:00:00')"
    )
    conn.commit()
    report = reports.monthly_report(conn, _Cfg())
    assert report["win_rate_overall"]["win_rate_pct"] == 75.0
    conn.close()


def test_reports_keep_last_priced_portfolio_when_latest_refresh_is_zero():
    conn = db.connect(":memory:")
    db.init_db(conn)
    _seed(conn)
    # A weekend/provider-outage report can contain valid news/candidate output
    # while every current quote is unavailable. It must not erase the portfolio.
    unavailable_prices = {
        "portfolio": {"long_term_book_value": 0.0, "total_pnl_core": 0.0,
                      "total_pnl_pct_core": 0.0,
                      "positions": [{"ticker": "XLV", "priced": False}]},
        "buy_candidates": [], "sector_weights": [], "correlation_guardrail": {},
        "speculative": {"sleeve": {}}, "do_not_buy": [], "overheated": [],
    }
    db.save_daily_report(conn, "2026-07-09", json.dumps(unavailable_prices))

    weekly = reports.weekly_report(conn, _Cfg())
    monthly = reports.monthly_report(conn, _Cfg())

    assert weekly["date"] == "2026-07-09"
    assert weekly["portfolio_as_of"] == "2026-07-08"
    assert weekly["book_value"] == 10000
    assert "Pricing as of 2026-07-08" in reports.render_weekly(weekly)
    assert monthly["portfolio_as_of"] == "2026-07-08"
    assert monthly["book_delta_pct"] == 11.11
    assert monthly["sector_weights"]
    assert "Pricing as of 2026-07-08" in reports.render_monthly(monthly)
    conn.close()


def test_reports_empty_when_no_data():
    conn = db.connect(":memory:")
    db.init_db(conn)
    assert reports.weekly_report(conn, _Cfg())["empty"] is True
    assert reports.monthly_report(conn, _Cfg())["empty"] is True
    conn.close()
