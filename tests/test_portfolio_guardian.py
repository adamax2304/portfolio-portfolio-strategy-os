from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.config import Config
from services import core_ig_qs, db, digest, portfolio_guardian
from services.prices import Quote


NY = ZoneInfo("America/New_York")


class _Cfg:
    target_allocations = {
        "defense_aerospace": 12.5,
        "ai_semiconductors": 25.0,
        "healthcare": 10.0,
    }
    strategy = {
        "portfolio_guardian": {
            "enabled": True,
            "position_drawdown_alert_pct": 15,
            "portfolio_drawdown_alert_pct": 10,
            "buy_the_dip_drawdown_pct": 15,
            "allocation_drift_alert_pct": 5,
            "negative_news_min_relevance": 2.0,
        },
        "thresholds": {"sector_weight_band_pct": 1.0},
        "correlation_guardrail": {
            "ai_capex_cluster": ["ai_semiconductors"],
            "max_combined_weight": 58,
            "action_if_exceeded": "slow future cluster DCA",
        },
    }
    telegram_token = "token"
    allowed_chat_id = 123

    @property
    def portfolio_guardian_cfg(self):
        return self.strategy["portfolio_guardian"]

    def is_telegram_ready(self):
        return True


class _Provider:
    def __init__(self, quotes):
        self.quotes = quotes
        self.requested_tickers = []

    def get_quotes(self, tickers, use_cache=True):
        self.requested_tickers = list(tickers)
        return {ticker: self.quotes[ticker] for ticker in tickers if ticker in self.quotes}


class _BrokenProvider:
    def get_quotes(self, tickers, use_cache=True):
        raise RuntimeError("market data unavailable")


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _insert_facts(conn, ticker="LMT"):
    rows = [
        ("2026-04-20T12:00:00", ticker, "1", "2026-04-20", "2026-03-31",
         "quarter", 110.0, 12.0, 9.0, "new"),
        ("2026-01-20T12:00:00", ticker, "1", "2026-01-20", "2025-12-31",
         "quarter", 100.0, 10.0, 8.0, "old"),
    ]
    conn.executemany(
        """INSERT INTO company_facts_snapshots
           (created_at, ticker, cik, filed_at, period_end, period_kind,
            revenue, net_income, free_cash_flow, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        rows,
    )
    conn.commit()


def test_guardian_does_not_offer_full_china_satellite_as_next_em_add():
    cfg = Config(load_env=False)
    positions = [
        SimpleNamespace(ticker="FXI", sector="emerging_markets", mode="core",
                        market_value=24.31),
        SimpleNamespace(ticker="EWZ", sector="emerging_markets", mode="core",
                        market_value=21.27),
    ]
    state = SimpleNamespace(positions=positions)

    assert not portfolio_guardian._suballocation_allows_add(cfg, state, positions[0])


def test_guardian_saves_snapshot_drawdown_and_allocation_alerts(monkeypatch):
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    sent = []
    monkeypatch.setattr(
        digest, "send_to_telegram",
        lambda token, chat_id, text: sent.append(text) or True,
    )
    provider = _Provider({
        "LMT": Quote(
            ticker="LMT", ok=True, price=80.0, drawdown_pct=-20.0,
            rsi=40, ma20=85, ma50=90, ma200=95,
        )
    })
    before = conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"]
    result = portfolio_guardian.run_daily(
        _Cfg(), conn, provider, send=True,
        now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )

    assert result["status"] == "ok"
    assert result["snapshot"]["portfolio_value"] == 80.0
    categories = {item["category"] for item in result["alerts"]}
    assert "PORTFOLIO_ALERT" in categories
    assert "REBALANCE_REVIEW" in categories
    assert result["llm_api_calls"] == 0
    assert result["automatic_trades"] == 0
    assert sent
    after = conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"]
    assert after == before


def test_guardian_retries_same_day_unsent_alert(monkeypatch):
    conn = _conn()
    db.record_buy(conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core")
    provider = _Provider({
        "LMT": Quote(ticker="LMT", ok=True, price=80.0, drawdown_pct=-20.0,
                     rsi=40, ma20=85, ma50=90, ma200=95),
    })
    now = datetime(2026, 7, 27, 16, 20, tzinfo=NY)
    first = portfolio_guardian.run_daily(_Cfg(), conn, provider, send=False, now=now)
    assert first["sent"] == 0
    sent = []
    monkeypatch.setattr(
        digest, "send_to_telegram",
        lambda token, chat_id, message: sent.append(message) or True,
    )

    second = portfolio_guardian.run_daily(_Cfg(), conn, provider, send=True, now=now)

    assert second["sent"] > 0
    assert sent
    assert conn.execute(
        "SELECT COUNT(*) FROM portfolio_alerts WHERE sent_to_telegram=0"
    ).fetchone()[0] == 0


def test_guardian_daily_return_backs_out_manual_buy_after_previous_snapshot():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core",
        executed_at="2026-07-27T10:00:00",
    )
    db.save_portfolio_snapshot(conn, {
        "created_at": "2026-07-27T16:00:00", "date": "2026-07-27",
        "portfolio_value": 100.0, "cash": 0.0, "positions": [],
        "sector_weights": [], "daily_change": 0.0, "monthly_change": 0.0,
        "drawdown": 0.0,
    })
    db.record_buy(
        conn, "CIBR", 10.0, 1.0, sector="ai_semiconductors", mode="core",
        executed_at="2026-07-28T10:00:00",
    )
    result = portfolio_guardian.run_daily(
        _Cfg(), conn,
        _Provider({
            "LMT": Quote(ticker="LMT", ok=True, price=100.0),
            "CIBR": Quote(ticker="CIBR", ok=True, price=10.0),
        }),
        send=False, now=datetime(2026, 7, 28, 16, 20, tzinfo=NY),
    )

    assert result["snapshot"]["portfolio_value"] == 110.0
    assert result["snapshot"]["daily_change"] == 0.0


def test_guardian_daily_return_backs_out_offset_cash_deposit_after_snapshot():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core",
        executed_at="2026-07-27T10:00:00",
    )
    db.save_portfolio_snapshot(conn, {
        "created_at": "2026-07-27T16:00:00", "date": "2026-07-27",
        "portfolio_value": 100.0, "cash": 0.0, "positions": [],
        "sector_weights": [], "daily_change": 0.0, "monthly_change": 0.0,
        "drawdown": 0.0,
    })
    # A broker screenshot can provide an offset timestamp while guardian
    # snapshots are stored in New York local time.
    db.record_cash(
        conn, "deposit", 200.0,
        executed_at="2026-07-28T18:00:00+03:00",
    )
    result = portfolio_guardian.run_daily(
        _Cfg(), conn,
        _Provider({"LMT": Quote(ticker="LMT", ok=True, price=100.0)}),
        send=False, now=datetime(2026, 7, 28, 16, 20, tzinfo=NY),
    )

    assert result["snapshot"]["portfolio_value"] == 300.0
    assert result["snapshot"]["daily_change"] == 0.0


def test_guardian_fetches_active_queue_ticker_without_holding():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    db.upsert_core_accumulation_queue(conn, {
        "sector": "ai_semiconductors",
        "ticker": "SOXQ",
        "asset_role": "core_default",
        "planned_tranche_usd": 25.0,
        "queued_tranche_usd": 25.0,
        "queued_amount_usd": 25.0,
        "status": "WAITING",
    })
    provider = _Provider({
        "LMT": Quote(ticker="LMT", ok=True, price=100.0),
        "SOXQ": Quote(ticker="SOXQ", ok=True, price=90.0),
    })

    _snapshot, _state, quotes = portfolio_guardian._snapshot(
        _Cfg(), conn, provider, datetime(2026, 7, 28, 16, 20, tzinfo=NY)
    )

    assert set(provider.requested_tickers) == {"LMT", "SOXQ"}
    assert set(quotes) == {"LMT", "SOXQ"}


def test_manual_review_weekly_return_backs_out_manual_buy():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core",
        executed_at="2026-07-21T10:00:00",
    )
    db.save_portfolio_snapshot(conn, {
        "created_at": "2026-07-21T16:00:00", "date": "2026-07-21",
        "portfolio_value": 100.0, "cash": 0.0, "positions": [],
        "sector_weights": [], "daily_change": 0.0, "monthly_change": 0.0,
        "drawdown": 0.0,
    })
    db.record_buy(
        conn, "CIBR", 10.0, 1.0, sector="ai_semiconductors", mode="core",
        executed_at="2026-07-28T10:00:00",
    )
    result = portfolio_guardian.build_manual_review_bundle(
        _Cfg(), conn,
        _Provider({
            "LMT": Quote(ticker="LMT", ok=True, price=100.0),
            "CIBR": Quote(ticker="CIBR", ok=True, price=10.0),
        }),
        now=datetime(2026, 7, 28, 16, 20, tzinfo=NY),
    )

    assert result["bundle"]["weekly_change"] == 0.0


def test_buy_the_dip_requires_stable_fundamentals_and_alive_thesis():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    _insert_facts(conn)
    db.set_investment_thesis(
        conn, "LMT", "Defense spending growth", sector="defense_aerospace",
        bull_case=["backlog growth"],
        invalidation_conditions=["budget cuts"],
        monitoring_keywords=["contract loss"],
    )
    provider = _Provider({
        "LMT": Quote(ticker="LMT", ok=True, price=100.0, drawdown_pct=-20.0)
    })
    result = portfolio_guardian.run_daily(
        _Cfg(), conn, provider, send=False,
        now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )
    # A quality drawdown is not enough: this one-position test portfolio makes
    # defense overweight, so Lite must not recommend averaging down.
    dips = [item for item in result["alerts"] if item["category"] == "ADD_REVIEW"]
    assert dips == []
    assert any(item["category"] == "REBALANCE_REVIEW" for item in result["alerts"])


def test_thesis_invalidation_keyword_creates_review_alert():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    db.set_investment_thesis(
        conn, "LMT", "Defense spending growth", sector="defense_aerospace",
        invalidation_conditions=["budget cuts"],
        monitoring_keywords=["contract loss"],
    )
    db.save_news_item(conn, {
        "ticker": "LMT", "sector": "defense_aerospace",
        "headline": "Budget cuts put major defense programs under review",
        "url": "https://example.test/lmt", "source": "test",
        "relevance": 4.0, "sentiment": "negative",
        "published_at": "2026-07-27T12:00:00",
    })
    provider = _Provider({
        "LMT": Quote(ticker="LMT", ok=True, price=100.0, drawdown_pct=-5.0)
    })
    result = portfolio_guardian.run_daily(
        _Cfg(), conn, provider, send=False,
        now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )
    risks = [item for item in result["alerts"] if item["category"] == "THESIS_RISK"]
    assert len(risks) == 1
    assert "budget cuts" in risks[0]["message"].lower()
    assert "no automatic sell" in risks[0]["message"].lower()


def test_correlation_warning_uses_existing_guardrail():
    conn = _conn()
    db.record_buy(
        conn, "NVDA", 100.0, 1.0, sector="ai_semiconductors", mode="core"
    )
    result = portfolio_guardian.run_daily(
        _Cfg(), conn,
        _Provider({"NVDA": Quote(ticker="NVDA", ok=True, price=100.0)}),
        send=False, now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )
    correlation = [
        item for item in result["alerts"] if item["category"] == "CORRELATION_RISK"
    ]
    assert len(correlation) == 1
    assert "Automatic rebalance: NO" in correlation[0]["message"]


def test_data_unavailable_is_fail_open_and_weekly_bundle_is_manual_only():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    failed = portfolio_guardian.run_daily(
        _Cfg(), conn, _BrokenProvider(), send=False,
        now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )
    assert failed["status"] == "data_unavailable"
    assert failed["automatic_trades"] == 0

    ok = portfolio_guardian.run_daily(
        _Cfg(), conn,
        _Provider({"LMT": Quote(ticker="LMT", ok=True, price=95.0)}),
        send=False, now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )
    weekly = portfolio_guardian.run_weekly_review(
        _Cfg(), conn, now=datetime(2026, 7, 27, 17, 0, tzinfo=NY)
    )
    assert ok["status"] == "ok"
    assert weekly["bundle"]["manual_claude_review_required"] is True
    assert weekly["bundle"]["llm_api_calls"] == 0
    assert db.latest_portfolio_review_bundle(conn) is not None


def test_manual_review_is_fresh_complete_and_read_only():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    db.set_investment_thesis(
        conn, "LMT", "Defense spending growth", sector="defense_aerospace",
        invalidation_conditions=["budget cuts"],
        monitoring_keywords=["contract loss"],
    )
    db.upsert_armed_watch(conn, {
        "ticker": "LMT", "mode": "core", "setup_type": "pullback",
        "expires_at": "2026-08-10T16:00:00", "conditions": {"kind": "pullback"},
        "preferred_entry": 95.0, "confirmation_entry": 105.0,
        "stop_level": 90.0, "targets": [110.0],
    })
    db.save_trade_signal(conn, {
        "ticker": "LMT", "mode": "core", "sector": "defense_aerospace",
        "action": "buy", "amount_usd": 20.0, "score": 80.0,
        "confidence": 75.0, "horizon": "long term", "thesis": "DCA",
        "risks": "valuation", "entry_price": 100.0, "stop_price": None,
        "target_prices": [], "setup_type": "dca",
    })
    before_transactions = conn.execute(
        "SELECT COUNT(*) AS n FROM transactions"
    ).fetchone()["n"]
    before_snapshots = conn.execute(
        "SELECT COUNT(*) AS n FROM portfolio_snapshots"
    ).fetchone()["n"]

    result = portfolio_guardian.build_manual_review_bundle(
        _Cfg(), conn,
        _Provider({"LMT": Quote(ticker="LMT", ok=True, price=105.0)}),
        now=datetime(2026, 7, 27, 16, 30, tzinfo=NY),
    )

    assert result["status"] == "ok"
    assert result["llm_api_calls"] == 0
    assert result["automatic_trades"] == 0
    bundle = result["bundle"]
    assert bundle["data_status"] == "live"
    assert bundle["positions"][0]["ticker"] == "LMT"
    assert bundle["thesis_reviews"][0]["status"] == "ALIVE"
    assert bundle["active_armed_watches"][0]["ticker"] == "LMT"
    assert bundle["pending_signals"][0]["ticker"] == "LMT"
    assert bundle["data_coverage"]["quoted_tickers"] == ["LMT"]
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == before_transactions
    assert conn.execute("SELECT COUNT(*) AS n FROM portfolio_snapshots").fetchone()["n"] == before_snapshots


def test_ig_qs_portfolio_review_excludes_legacy_holdings_cash_and_signals():
    cfg = Config(load_env=False)
    conn = _conn()
    db.record_buy(conn, "AMKR", 50.0, 1.0, sector="ai_semiconductors", mode="core")
    db.record_buy(conn, "LLY", 800.0, 0.1, sector="healthcare_medtech_pharma", mode="core")
    core_ig_qs.reconcile_position(
        cfg, conn, "AVGO", 0.1, 350.0, "current IG-QS screenshot",
    )
    db.save_portfolio_snapshot(conn, {
        "created_at": "2026-10-12T16:00:00", "date": "2026-10-12",
        "portfolio_value": 765.7, "cash": 200.0, "positions": [],
        "sector_weights": [], "daily_change": 0.0, "monthly_change": 0.0,
        "drawdown": 0.0,
    })
    db.save_trade_signal(conn, {
        "ticker": "AMKR", "mode": "core", "sector": "ai_semiconductors",
        "action": "buy", "amount_usd": 25, "score": 90, "confidence": 80,
        "horizon": "long term", "thesis": "legacy suggestion", "risks": "old policy",
        "entry_price": 50, "stop_price": None, "target_prices": [], "setup_type": "dca",
    })
    db.upsert_armed_watch(conn, {
        "ticker": "LLY", "mode": "core", "setup_type": "legacy",
        "expires_at": "2026-10-20T16:00:00", "conditions": {"kind": "legacy"},
        "preferred_entry": 800, "confirmation_entry": 810, "stop_level": 780,
        "targets": [900],
    })
    db.add_portfolio_alert(conn, {
        "created_at": "2026-10-12T16:00:00", "category": "ADD_REVIEW",
        "ticker": "AMKR", "sector": "ai_semiconductors", "severity": "LOW",
        "title": "Old CORE add", "message": "legacy", "action": "add",
        "fingerprint": "legacy-amkr-review",
    })
    before_snapshots = conn.execute("SELECT COUNT(*) FROM portfolio_snapshots").fetchone()[0]
    provider = _Provider({"AVGO": Quote(ticker="AVGO", ok=True, price=360.0)})

    result = portfolio_guardian.build_manual_review_bundle(
        cfg, conn, provider, now=datetime(2026, 10, 13, 16, 30, tzinfo=NY),
    )

    assert result["status"] == "ok"
    bundle = result["bundle"]
    assert bundle["data_status"] == "live_positions_cash_unknown"
    assert [row["ticker"] for row in bundle["positions"]] == ["AVGO"]
    assert bundle["portfolio_value"] is None
    assert bundle["cash"] is None and bundle["cash_balance_known"] is False
    assert bundle["cash_reserve"]["status"] == "UNKNOWN"
    assert bundle["pending_signals"] == []
    assert bundle["active_armed_watches"] == []
    assert bundle["alerts"] == []
    assert bundle["data_coverage"]["excluded_legacy_core_ticker_count"] == 2
    assert "excluded_legacy_core_tickers" not in bundle["data_coverage"]
    assert provider.requested_tickers == ["AVGO"]
    assert conn.execute("SELECT COUNT(*) FROM holdings WHERE ticker='AMKR'").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM portfolio_snapshots").fetchone()[0] == before_snapshots


def test_ig_qs_guardian_does_not_write_partial_book_into_legacy_snapshot_history():
    cfg = Config(load_env=False)
    conn = _conn()
    db.record_buy(conn, "AMKR", 50.0, 1.0, sector="ai_semiconductors", mode="core")
    core_ig_qs.reconcile_position(cfg, conn, "AVGO", 0.1, 350.0, "IG-QS test")
    before = conn.execute("SELECT COUNT(*) FROM portfolio_snapshots").fetchone()[0]

    result = portfolio_guardian.run_daily(
        cfg, conn, _Provider({"AVGO": Quote(ticker="AVGO", ok=True, price=360.0)}),
        send=False, now=datetime(2026, 10, 13, 16, 30, tzinfo=NY),
    )

    assert result["status"] == "ok"
    assert result["snapshot_id"] is None
    assert result["snapshot"]["portfolio_value"] is None
    assert conn.execute("SELECT COUNT(*) FROM portfolio_snapshots").fetchone()[0] == before


def test_manual_review_reports_data_unavailable_without_side_effects():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    before = conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"]

    result = portfolio_guardian.build_manual_review_bundle(
        _Cfg(), conn, _BrokenProvider(),
        now=datetime(2026, 7, 27, 16, 30, tzinfo=NY),
    )

    assert result["status"] == "data_unavailable"
    assert result["automatic_trades"] == 0
    assert result["llm_api_calls"] == 0
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == before


def test_guardian_backfills_only_existing_legacy_holding_thesis():
    conn = _conn()
    db.record_buy(
        conn, "LMT", 100.0, 1.0, sector="defense_aerospace", mode="core"
    )
    conn.execute(
        "UPDATE holdings SET thesis=? WHERE ticker='LMT'",
        ("Defense spending growth",),
    )
    conn.commit()

    portfolio_guardian.run_daily(
        _Cfg(), conn,
        _Provider({"LMT": Quote(ticker="LMT", ok=True, price=100.0)}),
        send=False, now=datetime(2026, 7, 27, 16, 20, tzinfo=NY),
    )

    row = db.get_investment_thesis(conn, "LMT")
    assert row["investment_thesis"] == "Defense spending growth"
    assert row["invalidation_conditions_json"] == "[]"
