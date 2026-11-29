"""News pre-filter (ТЗ §13): dedupe, relevance = impact x thesis x recency, top-N."""
from datetime import datetime

from services import db, news
from services.news import NewsItem

NOW = datetime(2026, 7, 8, 12, 0, 0)
NEWS_CFG = {
    "top_n": 3,
    "max_age_days": 5,
    "title_similarity_threshold": 0.85,
    "impact_keywords": {"high": ["earnings", "downgrade"], "medium": ["analyst"]},
    "positive_words": ["beat", "surge"],
    "negative_words": ["miss", "downgrade"],
}


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FinnhubSession:
    def __init__(self):
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        params = kwargs["params"]
        if url.endswith("company-news") and params["symbol"] == "NVDA":
            return _Response([{
                "datetime": 1783512000, "headline": "Nvidia wins major AI contract",
                "source": "Reuters", "url": "https://example.test/nvda", "related": "NVDA",
            }])
        if url.endswith("/news") and params["category"] == "merger":
            return _Response([{
                "datetime": 1783512060, "headline": "Merger talks involve Nvidia",
                "source": "Bloomberg", "url": "https://example.test/merger",
                "related": "NVDA,OTHER",
            }])
        return _Response([])


def test_dedupe_by_url_and_similar_title():
    items = [
        NewsItem("NVDA", "Nvidia beats earnings", url="http://a"),
        NewsItem("NVDA", "Nvidia beats earnings", url="http://a"),        # same url
        NewsItem("NVDA", "Nvidia beats earnings!!", url="http://b"),      # near-dup title
        NewsItem("NVDA", "Totally different headline", url="http://c"),
    ]
    kept = news.dedupe(items, title_threshold=0.85)
    assert len(kept) == 2


def test_impact_weight_tiers():
    kw = NEWS_CFG["impact_keywords"]
    assert news.impact_weight("Q2 earnings out", kw) == 3.0
    assert news.impact_weight("analyst raises target", kw) == 1.5
    assert news.impact_weight("company opens new office", kw) == 1.0


def test_recency_decays_to_zero_past_window():
    fresh = news.recency_weight("2026-07-08T09:00:00", 5, NOW)
    old = news.recency_weight("2026-07-01T12:00:00", 5, NOW)   # 7 days > 5
    assert fresh > 0.9
    assert old == 0.0


def test_affects_thesis_weight():
    assert news.affects_thesis_weight("XLV", {"XLV"}, set()) == 1.5
    assert news.affects_thesis_weight("NVDA", set(), {"NVDA"}) == 1.2
    assert news.affects_thesis_weight("ZZZZ", set(), set()) == 1.0


def test_sentiment_classification():
    assert news.classify_sentiment("stock beats and surge", ["beat", "surge"], ["miss"]) == "positive"
    assert news.classify_sentiment("earnings miss", ["beat"], ["miss"]) == "negative"
    assert news.classify_sentiment("neutral update", ["beat"], ["miss"]) == "neutral"


# --- impact_score (v2.0 News Impact Scoring) --------------------------------
def test_impact_score_positive_scales_with_strength():
    assert news.impact_score("positive", "high") == 5
    assert news.impact_score("positive", "medium") == 3
    assert news.impact_score("positive", "low") == 1


def test_impact_score_negative_scales_with_strength():
    assert news.impact_score("negative", "high") == -5
    assert news.impact_score("negative", "medium") == -3
    assert news.impact_score("negative", "low") == -1


def test_impact_score_neutral_and_mixed_are_zero_regardless_of_strength():
    assert news.impact_score("neutral", "high") == 0
    assert news.impact_score("mixed", "high") == 0
    assert news.impact_score("mixed", "low") == 0


def test_impact_score_unknown_combo_defaults_to_zero():
    assert news.impact_score(None, None) == 0
    assert news.impact_score("positive", "unknown") == 0


def test_scoring_and_top_n_orders_by_relevance():
    items = [
        NewsItem("XLV", "XLV earnings beat", url="u1", published_at="2026-07-08T09:00:00"),
        NewsItem("ZZZZ", "random note", url="u2", published_at="2026-07-08T09:00:00"),
        NewsItem("NVDA", "NVDA downgrade by analyst", url="u3", published_at="2026-07-08T09:00:00"),
        NewsItem("QQQQ", "stale earnings", url="u4", published_at="2026-06-01T09:00:00"),  # decays to 0
    ]
    for it in items:
        news.score_item(it, {"XLV"}, {"NVDA"}, NEWS_CFG, NOW)
    top = news.filter_top_n(items, NEWS_CFG["top_n"])
    tickers = [i.ticker for i in top]
    assert "QQQQ" not in tickers            # relevance 0 dropped
    assert tickers[0] == "XLV"              # high impact x holding x fresh ranks first
    assert len(top) <= 3


def test_source_quality_downweights_opinion_and_social_publishers():
    cfg = dict(NEWS_CFG)
    cfg["source_quality"] = {
        "trusted": ["Reuters"], "opinion": ["Motley Fool"], "social": ["Stocktwits"],
        "weights": {"trusted": 1.1, "opinion": 0.65, "social": 0.45},
    }
    trusted = NewsItem("NVDA", "NVDA earnings beat", source="Reuters",
                       published_at="2026-07-08T09:00:00")
    opinion = NewsItem("NVDA", "NVDA earnings beat", source="Motley Fool",
                       published_at="2026-07-08T09:00:00")
    social = NewsItem("NVDA", "NVDA earnings beat", source="Stocktwits",
                      published_at="2026-07-08T09:00:00")
    for item in (trusted, opinion, social):
        news.score_item(item, set(), {"NVDA"}, cfg, NOW)
    assert trusted.relevance > opinion.relevance > social.relevance
    assert [trusted.source_tier, opinion.source_tier, social.source_tier] == [
        "trusted", "opinion", "social",
    ]


def test_finnhub_collects_company_and_mapped_market_news_without_key_in_url():
    session = _FinnhubSession()
    items, status = news.collect_finnhub(
        ["NVDA", "RKLB"], "secret-value",
        {"enabled": True, "lookback_days": 2, "limit_per_ticker": 8,
         "market_categories": ["general", "merger"]},
        session=session, now=NOW,
    )
    assert [(item.ticker, item.source) for item in items] == [
        ("NVDA", "Reuters"), ("NVDA", "Bloomberg"),
    ]
    assert status["status"] == "ok"
    assert status["calls"] == 4
    assert status["tickers_with_items"] == ["NVDA"]
    for url, kwargs in session.calls:
        assert "secret-value" not in url
        assert "token" not in kwargs["params"]
        assert kwargs["headers"]["X-Finnhub-Token"] == "secret-value"


def test_alpaca_news_uses_explicit_provider_symbols_without_entity_guessing():
    class Session:
        def __init__(self):
            self.call = None

        def get(self, url, **kwargs):
            self.call = (url, kwargs)
            return _Response({"news": [{
                "headline": "Company reports an important update",
                "source": "Reuters", "url": "https://example.test/story",
                "created_at": "2026-07-08T09:00:00Z", "symbols": ["NVDA", "OTHER"],
            }]})

    cfg = type("Cfg", (), {
        "alpaca_api_key": "public-test-key", "alpaca_api_secret": "private-test-secret",
        "alpaca_feed": "iex", "alpaca_data_base_url": "https://data.alpaca.markets",
    })()
    session = Session()
    items, status = news.collect_alpaca_news(
        ["NVDA", "RKLB"], {"enabled": True, "lookback_hours": 72},
        cfg=cfg, session=session, now=NOW,
    )

    assert [(item.ticker, item.ingest_provider) for item in items] == [("NVDA", "alpaca_news")]
    assert status["status"] == "ok"
    assert session.call[0].endswith("/v1beta1/news")
    assert "private-test-secret" not in session.call[0]


def test_alpaca_news_batches_large_universes_with_a_bounded_request_budget():
    class Session:
        def __init__(self):
            self.calls = []

        def get(self, url, **kwargs):
            self.calls.append((url, kwargs))
            return _Response({"news": []})

    cfg = type("Cfg", (), {
        "alpaca_api_key": "public-test-key", "alpaca_api_secret": "private-test-secret",
        "alpaca_feed": "iex", "alpaca_data_base_url": "https://data.alpaca.markets",
    })()
    session = Session()
    _, status = news.collect_alpaca_news(
        ["AAA", "BBB", "CCC", "DDD", "EEE"],
        {"enabled": True, "max_symbols_per_request": 2, "max_requests_per_run": 2,
         "max_pages": 1},
        cfg=cfg, session=session, now=NOW,
    )

    assert len(session.calls) == 2
    assert session.calls[0][1]["params"]["symbols"] == "AAA,BBB"
    assert session.calls[1][1]["params"]["symbols"] == "CCC,DDD"
    assert status["request_budget_exhausted"] is True
    assert status["status"] == "degraded"


def test_headline_explicit_tickers_requires_an_explicit_symbol():
    assert news.headline_explicit_tickers("Company (NASDAQ: MSFT) buys $ATVI") == ["ATVI", "MSFT"]
    assert news.headline_explicit_tickers("Microsoft buys a startup") == []


def test_finnhub_market_news_does_not_fan_out_ambiguous_related_tickers():
    class Session:
        def get(self, url, **kwargs):
            if url.endswith("/news"):
                return _Response([{
                    "datetime": 1783512060, "headline": "US stocks move after a volatile session",
                    "source": "Reuters", "url": "https://example.test/market",
                    "related": "NVDA,MSFT",
                }])
            return _Response([])

    items, status = news.collect_finnhub(
        ["NVDA", "MSFT"], "secret-value",
        {"enabled": True, "market_categories": ["general"]},
        session=Session(), now=NOW,
    )
    assert items == []
    assert status["market_ambiguous_filtered"] == 1


def test_finnhub_reserves_call_budget_for_market_news_discovery():
    session = _FinnhubSession()
    _, status = news.collect_finnhub(
        ["NVDA", "RKLB", "AMD"], "secret-value",
        {"enabled": True, "max_calls_per_run": 3,
         "market_categories": ["general", "merger"]},
        session=session, now=NOW,
    )
    company_calls = [call for call in session.calls if call[0].endswith("company-news")]
    market_calls = [call for call in session.calls if call[0].endswith("/news")]
    assert len(company_calls) == 1
    assert len(market_calls) == 2
    assert status["calls"] == 3


def test_finnhub_deadline_stops_source_fetch_before_a_call():
    session = _FinnhubSession()
    items, status = news.collect_finnhub(
        ["NVDA", "RKLB"], "secret-value",
        {"enabled": True, "market_categories": ["general"]},
        session=session, now=NOW, deadline_at=0.0,
    )

    assert items == []
    assert status["calls"] == 0
    assert status["deadline_exceeded"] is True
    assert status["status"] == "degraded"
    assert session.calls == []


def test_finnhub_skips_unverified_foreign_aliases_and_prioritizes_supported_symbols(monkeypatch):
    session = _FinnhubSession()
    fallback_tickers = []

    def fallback(tickers, **_kwargs):
        fallback_tickers.extend(tickers)
        return [], {"status": "empty", "calls": len(tickers), "items": 0}

    monkeypatch.setattr(news, "collect_yahoo_news", fallback)
    cfg = dict(NEWS_CFG)
    cfg["providers"] = {
        "finnhub": {"enabled": True, "max_calls_per_run": 3,
                    "market_categories": ["general", "merger"]},
        "yfinance_fallback": True,
        "yfinance_max_fallback_tickers_per_run": 3,
    }
    statuses = {}
    news.run_pipeline(
        cfg, ["005930.KS", "0700.HK", "AAPL"], set(), set(), now=NOW,
        finnhub_api_key="secret-value", session=session, provider_status=statuses,
        securities=[
            {"ticker": "005930.KS", "country": "KR", "exchange": "KOSPI"},
            {"ticker": "0700.HK", "country": "HK", "exchange": "HKEX"},
            {"ticker": "AAPL", "country": "US_LISTED", "exchange": "NASDAQ"},
        ],
    )
    company_calls = [call for call in session.calls if call[0].endswith("company-news")]
    assert [call[1]["params"]["symbol"] for call in company_calls] == ["AAPL"]
    assert statuses["finnhub"]["unsupported_company_tickers"] == ["005930.KS", "0700.HK"]
    assert fallback_tickers[0] == "AAPL"


def test_pipeline_uses_yfinance_only_for_tickers_without_finnhub_items(monkeypatch):
    session = _FinnhubSession()
    fallback_tickers = []

    def fallback(tickers, limit_per_ticker=8, **_kwargs):
        fallback_tickers.extend(tickers)
        return [NewsItem("RKLB", "Rocket Lab contract", source="Yahoo Finance",
                         published_at="2026-07-08T09:00:00")], {
            "status": "ok", "calls": len(tickers), "items": 1,
            "tickers_with_items": ["RKLB"], "latest_at": "2026-07-08T09:00:00",
            "error": None, "backend": "yahoo_search_http",
        }

    monkeypatch.setattr(news, "collect_yahoo_news", fallback)
    cfg = dict(NEWS_CFG)
    cfg["providers"] = {
        "finnhub": {"enabled": True, "market_categories": ["general", "merger"]},
        "yfinance_fallback": True,
    }
    statuses = {}
    items = news.run_pipeline(
        cfg, ["NVDA", "RKLB"], set(), {"NVDA", "RKLB"}, now=NOW,
        finnhub_api_key="secret-value", session=session, provider_status=statuses,
    )
    assert fallback_tickers == ["RKLB"]
    assert {item.ticker for item in items} == {"NVDA", "RKLB"}
    assert statuses["finnhub"]["status"] == "ok"
    assert statuses["yfinance"]["status"] == "ok"


def test_yahoo_fallback_is_bounded_and_reports_its_http_backend():
    class _YahooSession:
        def __init__(self):
            self.kwargs = None

        def get(self, _url, **kwargs):
            self.kwargs = kwargs
            return _Response({"news": [{
                "title": "RKLB wins a new launch contract",
                "link": "https://finance.yahoo.test/rklb",
                "publisher": "Yahoo Finance",
                "providerPublishTime": 1783501200,
            }]})

    session = _YahooSession()
    items, status = news.collect_yahoo_news(
        ["RKLB"], session=session, timeout_seconds=7,
    )
    assert [item.ticker for item in items] == ["RKLB"]
    assert items[0].ingest_provider == "yahoo_finance"
    assert status["status"] == "ok"
    assert status["backend"] == "yahoo_search_http"
    assert session.kwargs["timeout"] == 7


def test_yahoo_deadline_returns_explicit_degraded_status_without_a_call():
    class Session:
        def get(self, *_args, **_kwargs):
            raise AssertionError("deadline must prevent Yahoo network access")

    items, status = news.collect_yahoo_news(
        ["RKLB"], session=Session(), deadline_at=0.0,
    )

    assert items == []
    assert status["calls"] == 0
    assert status["deadline_exceeded"] is True
    assert status["status"] == "degraded"


def test_provider_health_is_persisted_without_credentials():
    conn = db.connect(":memory:")
    db.init_db(conn)
    news.persist_provider_health(conn, {
        "finnhub": {"status": "ok", "calls": 2, "items": 3,
                    "tickers_with_items": ["NVDA"], "latest_at": "2026-07-08T09:00:00",
                    "error": None},
    })
    row = conn.execute("SELECT * FROM source_health WHERE source='news_finnhub'").fetchone()
    assert row["status"] == "ok"
    assert "secret" not in (row["metadata_json"] or "")
    conn.close()


def test_news_db_migration_collapses_and_prevents_duplicate_stories():
    conn = db.connect(":memory:")
    conn.execute("""CREATE TABLE news_items (
        id INTEGER PRIMARY KEY, ticker TEXT, sector TEXT, headline TEXT, url TEXT,
        source TEXT, relevance REAL, sentiment TEXT, published_at TEXT, created_at TEXT
    )""")
    for _ in range(3):
        conn.execute(
            """INSERT INTO news_items
               (ticker, headline, url, source, published_at, created_at)
               VALUES ('RKLB','same','https://example.test/rklb','Reuters','2026-07-08','2026-07-08')"""
        )
    db.init_db(conn)
    assert conn.execute("SELECT COUNT(*) FROM news_items").fetchone()[0] == 1
    db.save_news_item(conn, {
        "ticker": "RKLB", "headline": "same", "url": "https://example.test/rklb",
        "source": "Reuters", "source_tier": "trusted", "published_at": "2026-07-08",
    })
    assert conn.execute("SELECT COUNT(*) FROM news_items").fetchone()[0] == 1
    conn.close()
