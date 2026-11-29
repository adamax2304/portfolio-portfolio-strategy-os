"""Shared request cache + rate limiting for Finnhub/yfinance (Batch 18.4)."""
from services import market_data_cache as mdc


def test_cached_call_reuses_value_within_ttl(tmp_path):
    calls = []

    def fetch():
        calls.append(1)
        return {"price": 100.0}

    first = mdc.cached_call("AAPL", ttl_seconds=60, fetch_fn=fetch, cache_dir=tmp_path)
    second = mdc.cached_call("AAPL", ttl_seconds=60, fetch_fn=fetch, cache_dir=tmp_path)
    assert first == {"price": 100.0}
    assert second == {"price": 100.0}
    assert len(calls) == 1   # second call was a cache hit, fetch_fn not called again


def test_cached_call_refetches_after_ttl_expires(tmp_path, monkeypatch):
    calls = []
    fake_now = [1000.0]
    monkeypatch.setattr(mdc.time, "time", lambda: fake_now[0])

    def fetch():
        calls.append(1)
        return {"price": len(calls)}

    mdc.cached_call("AAPL", ttl_seconds=10, fetch_fn=fetch, cache_dir=tmp_path)
    fake_now[0] += 11   # advance past the TTL
    result = mdc.cached_call("AAPL", ttl_seconds=10, fetch_fn=fetch, cache_dir=tmp_path)
    assert len(calls) == 2
    assert result == {"price": 2}


def test_cached_call_different_keys_do_not_collide(tmp_path):
    aapl = mdc.cached_call("AAPL", 60, lambda: {"price": 1.0}, cache_dir=tmp_path)
    ionq = mdc.cached_call("IONQ", 60, lambda: {"price": 2.0}, cache_dir=tmp_path)
    assert aapl == {"price": 1.0}
    assert ionq == {"price": 2.0}


def test_cached_call_survives_a_corrupt_cache_file(tmp_path):
    path = mdc._cache_path(tmp_path, "AAPL")
    tmp_path.mkdir(parents=True, exist_ok=True)
    path.write_text("not valid json", encoding="utf-8")
    result = mdc.cached_call("AAPL", 60, lambda: {"price": 5.0}, cache_dir=tmp_path)
    assert result == {"price": 5.0}


def test_expired_cache_is_not_reused_after_refresh_failure(tmp_path, monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr(mdc.time, "time", lambda: fake_now[0])
    mdc.cached_call(
        "BAC", ttl_seconds=10, fetch_fn=lambda: {"price": 62.62},
        cache_dir=tmp_path,
    )
    fake_now[0] += 60188

    def unavailable():
        raise ConnectionError("provider refresh failed")

    try:
        mdc.cached_call(
            "BAC", ttl_seconds=10, fetch_fn=unavailable, cache_dir=tmp_path
        )
    except ConnectionError:
        pass
    else:
        raise AssertionError("expired cached quote must not mask a failed refresh")


# --- RateLimiter ---------------------------------------------------------------
def test_rate_limiter_allows_up_to_max_calls(tmp_path):
    limiter = mdc.RateLimiter("test", max_calls=3, per_seconds=60, cache_dir=tmp_path)
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False   # 4th call within the window is denied


def test_rate_limiter_allows_again_after_window_passes(tmp_path, monkeypatch):
    fake_now = [1000.0]
    monkeypatch.setattr(mdc.time, "time", lambda: fake_now[0])
    limiter = mdc.RateLimiter("test", max_calls=1, per_seconds=10, cache_dir=tmp_path)
    assert limiter.allow() is True
    assert limiter.allow() is False
    fake_now[0] += 11
    assert limiter.allow() is True


def test_rate_limiter_buckets_are_independent(tmp_path):
    finnhub = mdc.RateLimiter("finnhub", max_calls=1, per_seconds=60, cache_dir=tmp_path)
    yfinance = mdc.RateLimiter("yfinance", max_calls=1, per_seconds=60, cache_dir=tmp_path)
    assert finnhub.allow() is True
    assert finnhub.allow() is False
    assert yfinance.allow() is True   # unaffected by the finnhub bucket being exhausted
