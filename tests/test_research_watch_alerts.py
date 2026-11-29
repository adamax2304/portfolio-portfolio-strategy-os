from types import SimpleNamespace

from app.config import Config
from services import db, digest, research_watch_alerts


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_retry_queue_deduplicates_recent_unresolved_underlyings():
    conn = _conn()
    for index, (ticker, underlying) in enumerate([
        ("MEXC:MUSTOCK_USDT", "MU"),
        ("MEXC:MUSTOCK_USDT", "MU"),
        ("MEXC:ETNSTOCK_USDT", "ETN"),
        ("MEXC:PANWSTOCK_USDT", "PANW"),
    ]):
        db.save_speculative_shadow_candidate(conn, {
            "job_name": "test", "ticker": ticker, "underlying_ticker": underlying,
            "reason_code": (
                "AGENT_PIPELINE_INCOMPLETE" if underlying == "PANW"
                else "RESEARCH_PENDING"
            ), "reason": "review pending",
            "fingerprint": f"test:{ticker}:{underlying}:{index}",
        })
    assert research_watch_alerts.retry_underlyings(conn) == ["PANW", "ETN", "MU"]
    conn.close()


def test_scan_order_prioritizes_retry_and_rotates_remaining_coverage():
    universe = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    first = research_watch_alerts.prioritized_scan_order(
        universe, ["DDD"], rotation_seed=0
    )
    second = research_watch_alerts.prioritized_scan_order(
        universe, ["DDD"], rotation_seed=2
    )
    assert first[0] == second[0] == "DDD"
    assert first[1:3] != second[1:3]
    assert set(first) == set(second) == set(universe)


def test_digest_is_research_only_bounded_and_sent_once_per_day(monkeypatch):
    conn = _conn()
    cfg = Config(load_env=False)
    cfg.telegram_token = "test-token"
    cfg.allowed_chat_id = 123
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda token, chat, body: sent.append(body) or True)
    candidates = [
        SimpleNamespace(ticker=f"MEXC:{symbol}STOCK_USDT", analysis_ticker=symbol,
                        setup_type="ORB", score=score,
                        ai_review_details={"decision_trace": {
                            "warm_watch_reasons": ["agent review pending"]}})
        for symbol, score in [("MU", 70), ("ETN", 80), ("AMD", 60)]
    ]
    assert research_watch_alerts.send_digest(
        cfg, conn, candidates, lane="MOMENTUM", job_name="test", send=True, limit=2
    ) == 1
    assert research_watch_alerts.send_digest(
        cfg, conn, candidates, lane="MOMENTUM", job_name="test", send=True, limit=2
    ) == 0
    assert len(sent) == 1
    assert "ETN" in sent[0] and "MU" in sent[0] and "AMD" not in sent[0]
    assert "MOMENTUM RESEARCH WATCH" in sent[0]
    assert "Research priority: 80/100" in sent[0]
    assert "not an entry signal" in sent[0]
    assert "Entry:" not in sent[0]
    assert "Reference quote: UNAVAILABLE" in sent[0]
    assert "СВИНГ" not in sent[0]
    assert "Ожидает" not in sent[0]
    conn.close()


def test_swing_digest_formats_each_candidate_and_explains_pending_review():
    candidates = [
        SimpleNamespace(
            ticker=ticker, analysis_ticker=ticker, setup_type=setup, score=score,
            entry_price=123.45,
            ai_review_details={
                "swing_setup_v1": {"direction": direction},
                "quote_reference": ({
                    "price": 50.234, "market_as_of": "2026-10-01",
                    "source": "alpaca_daily", "quote_type": "DAILY_CLOSE",
                } if ticker == "FAST" else {}),
                "decision_trace": {"warm_watch_reasons": [
                    "required agent stages did not complete before the bounded deadline"
                ]},
            },
        )
        for ticker, setup, score, direction in [
            ("FAST", "SWING_TREND_PULLBACK", 81, "long"),
            ("BIIB", "SWING_MULTI_WEEK_BREAKOUT", 80, "long"),
            ("7203.T", "SWING_MULTI_WEEK_BREAKDOWN", 79, "short"),
        ]
    ]

    message = research_watch_alerts.render_digest(candidates, lane="SWING")

    assert "SWING RESEARCH WATCH | 3 preliminary candidates" in message
    assert "1. FAST | LONG" in message
    assert "2. BIIB | LONG" in message
    assert "3. 7203.T | SHORT" in message
    assert "Multi-week breakdown" in message
    assert "Research priority: 81/100" in message
    assert "Required agent review did not finish before the time limit" in message
    assert "not an entry signal" in message
    assert "Reference quote: USD 50.23 | 2026-10-01 | Alpaca, daily close | DAILY REFERENCE" in message
    assert "Reference quote: UNAVAILABLE" in message
    assert "USD 123.45" not in message
    assert "SWING_MULTI_WEEK_BREAKDOWN" not in message


def test_momentum_digest_explains_unconfirmed_news_without_assuming_direction():
    candidate = SimpleNamespace(
        ticker="MEXC:ETNSTOCK_USDT", analysis_ticker="ETN",
        setup_type="ORB", score=77,
        ai_review_details={"decision_trace": {"warm_watch_reasons": [
            "NEWS_RESEARCH_UNRESOLVED: bounded public-web confirmation did not resolve"
        ]}},
    )

    message = research_watch_alerts.render_digest([candidate], lane="MOMENTUM")

    assert "MOMENTUM RESEARCH WATCH" in message
    assert "Opening-range breakout" in message
    assert "News has not yet been confirmed by independent sources" in message
    assert "LONG" not in message and "SHORT" not in message
    assert "No order was placed and no capital was reserved" in message
