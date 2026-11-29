"""Regression coverage for the primary-news and freshness quality layer."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.config import Config
from services import db, event_monitor, macro_watch, news


ET = ZoneInfo("America/New_York")
NOW = datetime(2026, 7, 13, 10, 0, tzinfo=ET)


class _Response:
    def __init__(self, content: str):
        self.content = content.encode("utf-8")

    def raise_for_status(self):
        return None


class _RssSession:
    def get(self, *_args, **_kwargs):
        return _Response("""<?xml version="1.0"?><rss><channel>
          <item>
            <title>Microsoft Corporation (NASDAQ: MSFT) announces a contract</title>
            <link>https://issuer.example/msft</link>
            <pubDate>Mon, 13 Jul 2026 13:30:00 GMT</pubDate>
          </item>
          <item>
            <title>Apple (NASDAQ: AAPL) old release</title>
            <link>https://issuer.example/aapl</link>
            <pubDate>Fri, 10 Jul 2026 13:30:00 GMT</pubDate>
          </item>
          <item>
            <title>Company announces a general update</title>
            <link>https://issuer.example/unmapped</link>
            <pubDate>Mon, 13 Jul 2026 13:30:00 GMT</pubDate>
          </item>
        </channel></rss>""")


class _CategoryRssSession:
    def get(self, *_args, **_kwargs):
        return _Response("""<?xml version="1.0"?><rss><channel>
          <item>
            <title>Company reports record quarterly results</title>
            <category domain="https://example.test/rss/stock">NASDAQ:MSFT</category>
            <link>https://issuer.example/msft-results</link>
            <pubDate>Mon, 13 Jul 2026 13:30:00 GMT</pubDate>
          </item>
        </channel></rss>""")


def _cfg() -> Config:
    return Config(load_env=False)


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def test_primary_rss_requires_fresh_explicit_ticker_mapping():
    settings = {
        "enabled": True,
        "max_age_hours": 24,
        "feeds": [{"source": "Issuer feed", "url": "https://issuer.example/rss"}],
    }
    items, status = news.collect_primary_rss(
        ["MSFT", "AAPL"], settings, session=_RssSession(), now=NOW
    )
    assert [item.ticker for item in items] == ["MSFT"]
    assert items[0].source == "Issuer feed"
    assert items[0].ingest_provider == "primary_rss"
    assert items[0].freshness_status == "fresh"
    assert status["stale_filtered"] == 1
    assert status["unmapped_filtered"] == 1
    assert status["status"] == "ok"
    assert status["feed_statuses"][0]["raw_items"] == 3


def test_healthy_primary_feed_without_universe_match_is_not_an_outage():
    settings = {
        "enabled": True,
        "max_age_hours": 24,
        "feeds": [{"source": "Issuer feed", "url": "https://issuer.example/rss"}],
    }
    items, status = news.collect_primary_rss(
        ["ZZZZ"], settings, session=_RssSession(), now=NOW
    )
    assert items == []
    assert status["status"] == "ok"
    assert status["raw_items"] == 3
    assert status["unmapped_filtered"] == 2


def test_primary_feed_maps_exchange_ticker_from_stock_category():
    settings = {
        "enabled": True,
        "max_age_hours": 24,
        "feeds": [{"source": "Issuer feed", "url": "https://issuer.example/rss"}],
    }
    items, status = news.collect_primary_rss(
        ["MSFT"], settings, session=_CategoryRssSession(), now=NOW
    )
    assert [item.ticker for item in items] == ["MSFT"]
    assert status["status"] == "ok"
    assert status["unmapped_filtered"] == 0


def test_fallback_headline_identity_rejects_unrelated_company_news():
    assert news.headline_matches_ticker(
        "I'm Calling It: Medtronic (MDT) Will Soar", "MDT"
    )
    assert news.headline_matches_ticker("AMD deepens its AI inference bet", "AMD")
    assert not news.headline_matches_ticker(
        "Cresco Labs Inc. (CRLBF) Q2 Earnings Top Estimates", "MDT"
    )
    assert not news.headline_matches_ticker("ON the move in technology", "ON")


def test_unavailable_timestamp_is_not_treated_as_zero_age():
    quality = news.freshness(None, now=NOW, max_age_minutes=60)
    assert quality == {"status": "unavailable", "age_minutes": None, "published_at": None}


def test_recency_weight_handles_mixed_timestamp_timezones():
    published = "2026-07-13T14:00:00Z"  # the same instant as NOW in New York
    assert news.recency_weight(published, 5, NOW) == 1.0
    assert news.recency_weight(published, 5, NOW.replace(tzinfo=None)) == 1.0


def test_stale_company_news_is_historical_context_not_agent_wakeup():
    conn = _conn()
    cfg = _cfg()
    stale_item = {
        "ticker": "IONQ",
        "headline": "IONQ wins major NASA contract",
        "url": "https://example.test/stale-ionq",
        "source": "Reuters",
        "published_at": (NOW - timedelta(hours=4)).isoformat(),
        "relevance": 4.0,
        "sentiment": "positive",
    }
    event = event_monitor._news_event(cfg, conn, stale_item, [stale_item], now=NOW)
    assert event["gate_status"] == "historical_context"
    assert event["payload"]["freshness"]["status"] == "stale"
    assert "historical context only" in event["trigger_reason"]
    conn.close()


def test_after_close_news_remains_eligible_for_next_premarket_review():
    conn = _conn()
    cfg = _cfg()
    premarket = datetime(2026, 7, 14, 8, 30, tzinfo=ET)
    quality = event_monitor._event_freshness(
        cfg, (premarket - timedelta(hours=16)).isoformat(), kind="news", now=premarket
    )
    assert quality["status"] == "fresh"
    conn.close()


def test_hot_universe_uses_only_fresh_explicit_macro_ticker_mentions():
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["hot_news"]["max_tickers"] = 100
    db.save_macro_signal(conn, {
        "channel": "WalterBloomberg", "headline": "Breaking: $ZZTEST raises guidance",
        "url": "https://t.me/WalterBloomberg/10001", "categories": [], "severity": 0,
        "kill_switch_candidate": False, "published_at": NOW.isoformat(),
    })
    db.save_macro_signal(conn, {
        "channel": "WalterBloomberg", "headline": "Old: $OLDTEST event",
        "url": "https://t.me/WalterBloomberg/10002", "categories": [], "severity": 0,
        "kill_switch_candidate": False,
        "published_at": (NOW - timedelta(hours=3)).isoformat(),
    })
    universe = event_monitor.hot_news_universe(cfg, conn, now=NOW)
    assert "ZZTEST" in universe
    assert "OLDTEST" not in universe
    conn.close()


def test_macro_channel_health_marks_unseen_configured_channel_silent():
    conn = _conn()
    cfg = SimpleNamespace(macro_watch_cfg={
        "channels": [{"handle": "WalterBloomberg"}, {"handle": "silent_source"}],
        "channel_silence_minutes": 60,
    })
    db.save_macro_signal(conn, {
        "channel": "WalterBloomberg", "headline": "Fresh macro update",
        "url": "https://t.me/WalterBloomberg/20001", "categories": [], "severity": 0,
        "kill_switch_candidate": False, "published_at": NOW.isoformat(),
    })
    macro_watch.refresh_channel_health(cfg, conn, now=NOW)
    rows = {row["source"]: row for row in db.source_health_rows(conn)}
    assert rows["macro_telegram:WalterBloomberg"]["status"] == "ok"
    assert rows["macro_telegram:silent_source"]["status"] == "silent"
    conn.close()


def test_macro_channel_heartbeat_remains_healthy_when_message_is_not_a_signal():
    conn = _conn()
    cfg = SimpleNamespace(macro_watch_cfg={
        "channels": [{"handle": "quiet_but_connected"}], "channel_silence_minutes": 60,
    })
    db.upsert_source_health(
        conn, source="macro_telegram:quiet_but_connected", status="ok",
        data_as_of=NOW.isoformat(), metadata={"message_observed": True,
                                              "macro_signal_saved": False},
    )
    macro_watch.refresh_channel_health(cfg, conn, now=NOW)
    row = db.source_health_rows(conn)[0]
    assert row["status"] == "ok"
    conn.close()


def test_stale_intraday_data_cannot_be_reported_as_healthy(monkeypatch):
    conn = _conn()
    cfg = _cfg()
    cfg.strategy["event_monitor"]["market"]["options_proxy_enabled"] = False
    stale_as_of = (NOW - timedelta(hours=2)).isoformat()
    monkeypatch.setattr(event_monitor, "market_poll_universe", lambda *_args, **_kwargs: ["IONQ"])
    monkeypatch.setattr("services.mexc_stock_futures.refresh_universe", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "services.mexc_stock_futures.contract_snapshots_from_underlyings",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(
        "services.intraday_data.fetch_snapshots",
        lambda *_args, **_kwargs: {
            "provider": "testfeed", "status": "ok", "error": "upstream refresh failed",
            "snapshots": [{"ticker": "IONQ", "as_of": stale_as_of, "price": 10.0}],
        },
    )
    result = event_monitor.run_market_watch(cfg, conn, now=NOW)
    health = next(row for row in db.source_health_rows(conn)
                  if row["source"] == "intraday_testfeed")
    assert result["events_seen"] == 0
    assert health["status"] == "stale"
    conn.close()


def test_news_quality_metadata_is_persisted():
    conn = _conn()
    db.save_news_item(conn, {
        "ticker": "MSFT", "headline": "Microsoft primary release",
        "url": "https://issuer.example/persist", "source": "Issuer feed",
        "published_at": NOW.astimezone(timezone.utc).isoformat(), "source_tier": "official",
        "ingest_provider": "primary_rss", "freshness_status": "fresh", "age_minutes": 5.0,
    })
    row = db.recent_news(conn, 1)[0]
    assert row["ingest_provider"] == "primary_rss"
    assert row["freshness_status"] == "fresh"
    assert row["age_minutes"] == 5.0
    conn.close()
