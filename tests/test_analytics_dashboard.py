"""Strategy Analytics Dashboard (v3.0) — the final module of the original
15-module audit. Purely a combine-and-render layer over aggregations that
already exist and are independently tested (win_rate_by_setup_type,
win_rate_by_regime, common_skip_reasons); the one genuinely new piece is
db.average_agent_impact() over decision_attribution."""
from services import agent_storage, analytics_dashboard, db
from services.trade_signals import TradeSignal


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


# --- db.average_agent_impact() -----------------------------------------------
def test_average_agent_impact_empty_with_no_data():
    conn = _conn()
    assert db.average_agent_impact(conn) == []
    conn.close()


def test_average_agent_impact_aggregates_by_agent():
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="speculative_catalyst_validator",
        score_before=70.0, score_after=82.0)
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="RGTI", mode="speculative",
        sequence_order=1, agent_name="speculative_catalyst_validator",
        score_before=70.0, score_after=76.0)
    rows = db.average_agent_impact(conn)
    assert len(rows) == 1
    assert rows[0]["agent_name"] == "speculative_catalyst_validator"
    assert rows[0]["count"] == 2
    assert rows[0]["avg_impact"] == 9.0   # (12 + 6) / 2
    conn.close()


def test_average_agent_impact_excludes_removed_candidates():
    """A stage that removed the candidate entirely has score_impact=NULL
    (no 'after' score to diff) — must not corrupt the average with a
    phantom zero or crash the AVG() aggregate."""
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="speculative_catalyst_validator",
        score_before=70.0, score_after=None, decision_effect="removed from shortlist")
    assert db.average_agent_impact(conn) == []
    conn.close()


def test_average_agent_impact_orders_by_absolute_magnitude():
    conn = _conn()
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="A", mode="speculative",
        sequence_order=1, agent_name="small_mover", score_before=70.0, score_after=71.0)
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="B", mode="speculative",
        sequence_order=1, agent_name="big_mover", score_before=70.0, score_after=95.0)
    rows = db.average_agent_impact(conn)
    assert [r["agent_name"] for r in rows] == ["big_mover", "small_mover"]
    conn.close()


# --- build_dashboard / render_dashboard --------------------------------------
def test_build_dashboard_all_sections_empty_on_fresh_db():
    conn = _conn()
    dashboard = analytics_dashboard.build_dashboard(conn)
    assert dashboard == {
        "win_rate_by_setup_type": [], "win_rate_by_regime": [],
        "agent_impact": [], "common_skip_reasons": [],
    }
    conn.close()


def test_build_dashboard_combines_populated_sections():
    conn = _conn()
    sig = TradeSignal(ticker="IONQ", mode="speculative", amount_usd=5.0, score=80.0,
                      confidence=80.0, horizon="1-6mo", thesis=["x"], risks=["y"],
                      setup_type="Momentum Breakout", market_regime="Bull")
    sig_id = db.save_trade_signal(conn, sig.as_dict())
    db.set_trade_signal_outcome(conn, sig_id, "result_win")
    skipped_id = db.save_trade_signal(conn, TradeSignal(
        ticker="RGTI", mode="speculative", amount_usd=5.0, score=80.0, confidence=80.0,
        horizon="1-6mo", thesis=["x"], risks=["y"]).as_dict())
    db.set_trade_signal_outcome(conn, skipped_id, "ignored", None, "too_extended")
    agent_storage.save_decision_attribution(
        conn, run_id=1, job_name="test", ticker="IONQ", mode="speculative",
        sequence_order=1, agent_name="signal_review_agent", score_before=70.0, score_after=80.0)

    dashboard = analytics_dashboard.build_dashboard(conn)
    assert dashboard["win_rate_by_setup_type"][0]["setup_type"] == "Momentum Breakout"
    assert dashboard["win_rate_by_regime"][0]["regime"] == "Bull"
    assert dashboard["agent_impact"][0]["agent_name"] == "signal_review_agent"
    assert dashboard["common_skip_reasons"][0]["reason_code"] == "too_extended"
    conn.close()


def test_render_dashboard_empty_db_has_all_four_sections_no_crash():
    text = analytics_dashboard.render_dashboard({
        "win_rate_by_setup_type": [], "win_rate_by_regime": [],
        "agent_impact": [], "common_skip_reasons": [],
    })
    assert "By setup type:" in text
    assert "By market regime:" in text
    assert "By pipeline stage" in text
    assert "Most common skip reasons:" in text
    assert "no graded signals with a setup_type yet" in text


def test_render_dashboard_shows_populated_data():
    text = analytics_dashboard.render_dashboard({
        "win_rate_by_setup_type": [{"setup_type": "Momentum Breakout", "wins": 2,
                                    "losses": 1, "win_rate_pct": 66.7, "total": 3}],
        "win_rate_by_regime": [{"regime": "Bull", "wins": 1, "losses": 0,
                                "win_rate_pct": 100.0, "total": 1}],
        "agent_impact": [{"agent_name": "signal_review_agent", "count": 5, "avg_impact": 4.2}],
        "common_skip_reasons": [{"reason_code": "too_extended", "count": 3}],
    })
    assert "Momentum Breakout: 2W/1L (67% win rate, n=3)" in text
    assert "Bull: 1W/0L (100% win rate, n=1)" in text
    assert "signal_review_agent: +4.2 (n=5)" in text
    assert "too_extended: 3x" in text
