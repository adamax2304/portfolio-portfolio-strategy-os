"""Live Quote Cross-Check (Batch 17) — Finnhub /quote vs yfinance price,
freshness classification, market session, DATA CONFLICT detection."""
from datetime import datetime, timezone
from types import SimpleNamespace

from services import live_quote as lq


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _cfg(finnhub_api_key="test-key", **live_quote_overrides):
    strategy = {"live_quote": live_quote_overrides} if live_quote_overrides else {}
    return SimpleNamespace(finnhub_api_key=finnhub_api_key, strategy=strategy)


# --- fetch_finnhub_quote -----------------------------------------------------
def test_fetch_finnhub_quote_unconfigured_without_api_key():
    result = lq.fetch_finnhub_quote(_cfg(finnhub_api_key=""), "AAPL")
    assert result["status"] == "unconfigured"
    assert result["price"] is None


def test_fetch_alpaca_quote_uses_read_only_market_data_snapshot():
    class Session:
        def __init__(self):
            self.call = None

        def get(self, url, **kwargs):
            self.call = (url, kwargs)
            return _Response({
                "latestTrade": {"p": 123.45, "t": "2026-07-22T14:00:00Z"},
                "dailyBar": {"o": 120.0, "h": 124.0, "l": 119.5},
                "prevDailyBar": {"c": 119.0},
            })

    cfg = _cfg()
    cfg.alpaca_api_key = "public-test-key"
    cfg.alpaca_api_secret = "private-test-secret"
    cfg.alpaca_feed = "iex"
    cfg.alpaca_data_base_url = "https://data.alpaca.markets"
    session = Session()

    result = lq.fetch_alpaca_quote(cfg, "AAPL", session=session)

    assert result["status"] == "ok"
    assert result["price"] == 123.45
    assert result["feed"] == "iex"
    assert session.call[0].endswith("/v2/stocks/AAPL/snapshot")
    assert "paper-api" not in session.call[0]
    assert session.call[1]["headers"]["APCA-API-KEY-ID"] == "public-test-key"


def test_fetch_finnhub_quote_ok_parses_real_response_shape():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 234.56, "h": 236.0, "l": 233.0, "o": 235.0,
                              "pc": 233.8, "t": 1784900000})
    result = lq.fetch_finnhub_quote(_cfg(), "AAPL", session=Session())
    assert result == {"status": "ok", "price": 234.56, "timestamp": 1784900000,
                      "high": 236.0, "low": 233.0, "open": 235.0,
                      "prev_close": 233.8, "error": None}


def test_fetch_finnhub_quote_empty_when_price_is_zero():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 0, "t": 1784900000})
    result = lq.fetch_finnhub_quote(_cfg(), "DELISTED", session=Session())
    assert result["status"] == "empty"


def test_fetch_finnhub_quote_fails_open_on_network_error():
    class Session:
        def get(self, *_a, **_kw):
            raise ConnectionError("boom")
    result = lq.fetch_finnhub_quote(_cfg(), "AAPL", session=Session())
    assert result["status"] == "error"
    assert result["price"] is None
    assert "boom" in result["error"]


# --- Batch 18.4: opt-in cache_dir (shared cache + rate limit) ----------------
def test_fetch_finnhub_quote_without_cache_dir_always_refetches(tmp_path):
    """Default (cache_dir=None) behavior is byte-for-byte unchanged from
    before Batch 18.4 -- every existing caller/test relies on this."""
    calls = []
    class Session:
        def get(self, *_a, **_kw):
            calls.append(1)
            return _Response({"c": 100.0 + len(calls), "t": 1784900000})
    cfg = _cfg()
    first = lq.fetch_finnhub_quote(cfg, "AAPL", session=Session())
    second = lq.fetch_finnhub_quote(cfg, "AAPL", session=Session())
    assert len(calls) == 2   # no caching without cache_dir
    assert first["price"] != second["price"]


def test_fetch_finnhub_quote_with_cache_dir_dedupes_within_ttl(tmp_path):
    calls = []
    class Session:
        def get(self, *_a, **_kw):
            calls.append(1)
            return _Response({"c": 100.0 + len(calls), "t": 1784900000})
    cfg = _cfg(cache_ttl_seconds=60)
    first = lq.fetch_finnhub_quote(cfg, "AAPL", session=Session(), cache_dir=tmp_path)
    second = lq.fetch_finnhub_quote(cfg, "AAPL", session=Session(), cache_dir=tmp_path)
    assert len(calls) == 1
    assert first == second


def test_fetch_finnhub_quote_rate_limited_when_cache_dir_given():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 100.0, "t": 1784900000})
    cfg = _cfg(rate_limit={"max_calls": 1, "per_seconds": 60})
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        ok = lq.fetch_finnhub_quote(cfg, "AAPL", session=Session(), cache_dir=d)
        limited = lq.fetch_finnhub_quote(cfg, "MSFT", session=Session(), cache_dir=d)
        assert ok["status"] == "ok"
        assert limited["status"] == "rate_limited"


# --- classify_freshness -------------------------------------------------------
def test_classify_freshness_boundaries():
    cfg = _cfg()
    assert lq.classify_freshness(0, cfg) == "FRESH"
    assert lq.classify_freshness(60, cfg) == "FRESH"
    assert lq.classify_freshness(61, cfg) == "DELAYED"
    assert lq.classify_freshness(900, cfg) == "DELAYED"
    assert lq.classify_freshness(901, cfg) == "STALE"


def test_classify_freshness_none_age_is_stale():
    assert lq.classify_freshness(None, _cfg()) == "STALE"


def test_classify_freshness_respects_config_overrides():
    cfg = _cfg(freshness_seconds={"fresh_max": 5, "delayed_max": 30})
    assert lq.classify_freshness(5, cfg) == "FRESH"
    assert lq.classify_freshness(6, cfg) == "DELAYED"
    assert lq.classify_freshness(31, cfg) == "STALE"


# --- market_session ------------------------------------------------------------
def test_market_session_states():
    from services.data_quality import NY_TZ
    # Wednesday 2026-07-22
    assert lq.market_session(datetime(2026, 7, 22, 5, 0, tzinfo=NY_TZ)) == "PRE_MARKET"
    assert lq.market_session(datetime(2026, 7, 22, 10, 0, tzinfo=NY_TZ)) == "REGULAR"
    assert lq.market_session(datetime(2026, 7, 22, 17, 0, tzinfo=NY_TZ)) == "AFTER_HOURS"
    assert lq.market_session(datetime(2026, 7, 22, 22, 0, tzinfo=NY_TZ)) == "CLOSED"
    assert lq.market_session(datetime(2026, 7, 22, 2, 0, tzinfo=NY_TZ)) == "CLOSED"


def test_market_session_weekend_always_closed():
    from services.data_quality import NY_TZ
    # Saturday 2026-07-25, regular-hours time of day
    assert lq.market_session(datetime(2026, 7, 25, 10, 0, tzinfo=NY_TZ)) == "CLOSED"


# --- detect_conflict -----------------------------------------------------------
def test_detect_conflict_none_within_threshold():
    assert lq.detect_conflict(100.5, 100.0, _cfg()) is None


def test_detect_conflict_flagged_beyond_threshold():
    result = lq.detect_conflict(105.0, 100.0, _cfg())
    assert result == {"finnhub_price": 105.0, "yfinance_price": 100.0,
                      "divergence_pct": 5.0, "threshold_pct": 2.0}


def test_detect_conflict_none_when_either_price_missing():
    assert lq.detect_conflict(None, 100.0, _cfg()) is None
    assert lq.detect_conflict(100.0, None, _cfg()) is None


def test_detect_conflict_respects_config_threshold():
    cfg = _cfg(conflict_threshold_pct=10.0)
    assert lq.detect_conflict(105.0, 100.0, cfg) is None   # 5% < 10% threshold


# --- build_live_quote_context: end-to-end -------------------------------------
def test_build_live_quote_context_fresh_finnhub_quote():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 100.5, "t": 1784900000})
    now = datetime.fromtimestamp(1784900030, tz=timezone.utc)   # 30s after the quote
    ctx = lq.build_live_quote_context(_cfg(), "AAPL", 100.4, session=Session(), now=now)
    assert ctx["source"] == "finnhub"
    assert ctx["live_price"] == 100.5
    assert ctx["data_age_seconds"] == 30.0
    assert ctx["freshness"] == "FRESH"
    assert ctx["conflict"] is None


def test_build_live_quote_context_stale_finnhub_quote_flags_stale():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 100.5, "t": 1784900000})
    now = datetime.fromtimestamp(1784900000 + 3600, tz=timezone.utc)   # 1h later
    ctx = lq.build_live_quote_context(_cfg(), "AAPL", 100.4, session=Session(), now=now)
    assert ctx["freshness"] == "STALE"


def test_build_live_quote_context_falls_back_to_yfinance_when_unconfigured():
    ctx = lq.build_live_quote_context(_cfg(finnhub_api_key=""), "AAPL", 100.4)
    assert ctx["source"] == "yfinance"
    assert ctx["live_price"] == 100.4
    assert ctx["data_age_seconds"] is None
    assert ctx["freshness"] == "STALE"
    assert ctx["conflict"] is None


def test_build_live_quote_context_flags_conflict_when_prices_diverge():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 110.0, "t": 1784900000})
    now = datetime.fromtimestamp(1784900010, tz=timezone.utc)
    ctx = lq.build_live_quote_context(_cfg(), "AAPL", 100.0, session=Session(), now=now)
    assert ctx["conflict"] is not None
    assert ctx["conflict"]["divergence_pct"] == 10.0


def test_build_live_quote_context_uses_fresh_extended_price_when_finnhub_is_stale():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 100.0, "t": 1784900000})

    now = datetime.fromtimestamp(1784903600, tz=timezone.utc)
    ctx = lq.build_live_quote_context(
        _cfg(), "AAPL", 110.0, session=Session(), now=now,
        yfinance_as_of=datetime.fromtimestamp(1784903590, tz=timezone.utc).isoformat(),
        yfinance_source="yfinance_extended_hours",
    )

    assert ctx["source"] == "yfinance_extended_hours"
    assert ctx["live_price"] == 110.0
    assert ctx["freshness"] == "FRESH"
    assert ctx["conflict"] is None


def test_build_live_quote_context_uses_delayed_extended_price_over_stale_finnhub():
    class Session:
        def get(self, *_a, **_kw):
            return _Response({"c": 100.0, "t": 1784900000})

    now = datetime.fromtimestamp(1784903600, tz=timezone.utc)
    ctx = lq.build_live_quote_context(
        _cfg(), "AAPL", 110.0, session=Session(), now=now,
        yfinance_as_of=datetime.fromtimestamp(1784903480, tz=timezone.utc).isoformat(),
        yfinance_source="yfinance_extended_hours",
    )

    assert ctx["source"] == "yfinance_extended_hours"
    assert ctx["freshness"] == "DELAYED"
    assert ctx["conflict"] is None
