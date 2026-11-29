from datetime import datetime
from zoneinfo import ZoneInfo

from services import db, digest, portfolio_guardian, rerating_diagnostics
from services.prices import Quote


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


class _Cfg:
    target_allocations = {"cash_gold_reserve": 100.0}
    strategy = {"portfolio_guardian": {"enabled": True}, "thresholds": {}}
    telegram_token = "test"
    allowed_chat_id = 1

    def is_telegram_ready(self):
        return True


class _Provider:
    def __init__(self, quotes):
        self.quotes = quotes

    def get_quotes(self, tickers, use_cache=True):
        return {ticker: self.quotes[ticker] for ticker in tickers if ticker in self.quotes}


def test_guidance_accepts_multiple_rows_without_fabricating_values():
    result = rerating_diagnostics.why_now({
        "forward_fundamentals": {"fields": {"management_guidance": [
            None, {"metric": "revenue_growth", "period": "FY", "growth_low_pct": "10",
                   "growth_high_pct": "15"},
        ]}},
    })
    assert any("10-15%" in item for item in result["positive"])


def test_drawdown_does_not_attribute_unrelated_headline_and_fund_has_no_earnings(monkeypatch):
    conn = _conn()
    db.record_buy(conn, "GLD", 100, 1, sector="cash_gold_reserve", mode="core")
    conn.execute("""INSERT INTO news_items(ticker, headline, sentiment, relevance, created_at)
                    VALUES ('GLD', 'Unrelated company earnings collapse', 'negative', 9, ?)""",
                 (datetime.now().isoformat(),))
    conn.commit()
    messages = []
    monkeypatch.setattr(digest, "send_to_telegram", lambda *a: messages.append(a[-1]) or True)
    now = datetime.now(ZoneInfo("America/New_York"))
    provider = _Provider({"GLD": Quote(ticker="GLD", ok=True, price=80,
                                      source="test_feed", market_as_of="2026-11-25")})
    first = portfolio_guardian.run_daily(_Cfg(), conn, provider, send=True, now=now)
    alert = next(a for a in first["alerts"] if a["title"] == "Large position drawdown")
    assert "Unrelated company" not in alert["message"]
    assert "Cause: unverified" in alert["message"]
    assert "not applicable to fund" in alert["message"]
    assert "test_feed" in alert["message"] and "2026-11-25" in alert["message"]
    second = portfolio_guardian.run_daily(_Cfg(), conn, provider, send=True, now=now)
    assert next(a for a in second["alerts"] if a["title"] == "Large position drawdown")["suppressed"]


def test_earnings_context_marks_calendar_as_unconfirmed():
    conn = _conn()
    conn.execute("""INSERT INTO corporate_calendar_events
        (created_at, last_seen_at, ticker, event_type, event_date, source, confidence, fingerprint)
        VALUES ('2026-11-25', '2026-11-25', 'ETN', 'earnings', '2027-02-02',
                'yfinance_calendar', 'medium', 'test-earnings')""")
    context = portfolio_guardian._earnings_context(conn, "ETN", datetime(2026, 11, 25).date())
    assert "2027-02-02" in context and "not confirmed" in context
    assert "yfinance_calendar" in context and "2026-11-25" in context
    stale = portfolio_guardian._earnings_context(conn, "ETN", datetime(2026, 12, 10).date())
    assert "stale" in stale and "2027-02-02" not in stale
