"""MEXC is execution-universe discovery only, never analytical market data."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from app.config import Config
from services import db, event_calendar, event_monitor, mexc_stock_futures
from services.prices import Quote


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _DetailOnlySession:
    def __init__(self, contracts):
        self.contracts = contracts
        self.urls: list[str] = []

    def get(self, url, timeout=20):
        self.urls.append(url)
        if url.endswith("/detail"):
            return _Response({"success": True, "data": self.contracts})
        raise AssertionError(f"MEXC analytical endpoint must not be called: {url}")


class _FallbackDetailSession(_DetailOnlySession):
    def get(self, url, timeout=20):
        self.urls.append(url)
        if len(self.urls) == 1:
            return _Response({"success": False, "code": 510, "data": None})
        return _Response({"success": True, "code": 0, "data": self.contracts})


class _ExecutionSession:
    def __init__(self, ticker, depth):
        self.ticker = ticker
        self.depth = depth

    def get(self, url, timeout=20):
        if "/ticker?" in url:
            return _Response({"success": True, "code": 0, "data": self.ticker})
        if "/depth/" in url:
            return _Response({"success": True, "code": 0, "data": self.depth})
        raise AssertionError(f"unexpected MEXC endpoint: {url}")


class _OffsessionSession:
    def __init__(self, ticker, bars15, bars1h):
        self.ticker = ticker
        self.bars15 = bars15
        self.bars1h = bars1h
        self.urls: list[str] = []

    def get(self, url, timeout=20):
        self.urls.append(url)
        if "/ticker?" in url:
            return _Response({"success": True, "code": 0, "data": self.ticker})
        if "interval=Min15" in url:
            return _Response({"success": True, "code": 0, "data": self.bars15})
        if "interval=Min60" in url:
            return _Response({"success": True, "code": 0, "data": self.bars1h})
        raise AssertionError(f"unexpected MEXC endpoint: {url}")


def _execution_payload(now):
    timestamp = int(now.timestamp() * 1000)
    return (
        {
            "lastPrice": 62.24,
            "fairPrice": 62.22,
            "indexPrice": 62.21,
            "bid1": 62.17,
            "ask1": 62.30,
            "volume24": 168466,
            "holdVol": 3263090,
            "fundingRate": 0,
            "timestamp": timestamp,
        },
        {
            "bids": [[62.17, 10000, 1]],
            "asks": [[62.30, 10000, 1]],
            "timestamp": timestamp,
        },
    )


def _kline_payload(start, count, minutes, *, breakout=False):
    times = [int((start + timedelta(minutes=minutes * index)).timestamp()) for index in range(count)]
    opens = [99.0] * count
    highs = [100.0] * count
    lows = [98.5] * count
    closes = [99.5] * count
    if breakout:
        # The final two *closed* bars are above the preceding eight-bar high.
        closes[-3:-1] = [101.0, 102.0]
        highs[-3:-1] = [101.4, 102.4]
        lows[-3:-1] = [100.4, 101.2]
    return {
        "time": times, "open": opens, "high": highs, "low": lows,
        "close": closes, "vol": [None] * count, "amount": [None] * count,
    }


def _cfg():
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy["mexc_stock_futures"]["enabled"] = True
    cfg.strategy["mexc_stock_futures"]["external_scan_batch_size"] = 3
    # Legacy execution-quality tests exercise the strict contract-verified
    # policy. Production uses explicit external-underlying activation.
    cfg.strategy["mexc_stock_futures"]["execution_quality"]["activation_price_source"] = "contract_verified"
    return cfg


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    return conn


def _contract(symbol, base, *, quote="USDT", active=True):
    return {
        "symbol": symbol, "baseCoin": base, "baseCoinName": base.removesuffix("STOCK"),
        "quoteCoin": quote, "state": 0 if active else 1, "isHidden": False,
        "contractSize": 0.01, "maxLeverage": 20,
    }


def _row(symbol="APLDSTOCK_USDT", underlying="APLD"):
    return {
        "symbol": symbol, "ticker": f"MEXC:{symbol}", "underlying_ticker": underlying,
        "quote_coin": symbol.rsplit("_", 1)[1], "active": 1,
        "contract_size": 0.01, "max_leverage": 20,
        # These deliberately implausible legacy values prove they cannot leak
        # into price, volume, or technical analysis.
        "last_price": 999.0, "bid_price": 998.0, "ask_price": 1000.0,
        "amount24": 1.0, "volume24": 1.0, "daily_change_pct": 99.0,
        "funding_rate": 0.0, "index_price": 999.0, "fair_price": 999.0,
        "market_timestamp": 1,
    }


def test_retired_mexc_contract_domain_is_normalized_to_current_public_api():
    cfg = _cfg()
    cfg.strategy["mexc_stock_futures"]["base_url"] = mexc_stock_futures.LEGACY_BASE_URL

    assert mexc_stock_futures.DEFAULT_BASE_URL == "https://api.mexc.com/api/v1/contract"
    assert mexc_stock_futures._base_url(cfg) == mexc_stock_futures.DEFAULT_BASE_URL


def test_execution_quality_passes_only_with_fresh_two_sided_market_and_valid_basis():
    cfg = _cfg()
    now = datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc)
    ticker, depth = _execution_payload(now)

    result = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        62.20,
        position_usd=15.0,
        contract_size=0.01,
        session=_ExecutionSession(ticker, depth),
        now=now,
    )

    assert result["status"] == "PASS"
    assert result["activation_allowed"] is True
    assert abs(result["basis_pct"]) < 0.1
    assert result["spread_pct"] < 0.75
    assert result["depth_checked"] is False
    assert result["bid_depth_usd"] is None and result["ask_depth_usd"] is None
    assert any("depth check disabled" in warning for warning in result["warnings"])


def test_execution_quality_blocks_large_basis_and_requires_a_valid_spread_for_activation():
    cfg = _cfg()
    now = datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc)
    ticker, depth = _execution_payload(now)

    large_basis = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        50.0,
        contract_size=0.01,
        session=_ExecutionSession(ticker, depth),
        now=now,
    )
    assert large_basis["status"] == "BLOCKED"
    assert large_basis["activation_allowed"] is False
    assert any("basis" in reason for reason in large_basis["reasons"])

    no_ask = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        62.20,
        contract_size=0.01,
        session=_ExecutionSession({**ticker, "ask1": None}, depth),
        now=now,
    )
    assert no_ask["status"] == "PASS"
    assert no_ask["quote_usable"] is True
    assert no_ask["activation_allowed"] is False
    assert no_ask["delivery_allowed"] is False
    assert "contract spread unavailable" in no_ask["activation_reasons"]

    wide_spread = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        62.20,
        contract_size=0.01,
        session=_ExecutionSession({**ticker, "ask1": 63.30}, depth),
        now=now,
    )
    assert wide_spread["quote_usable"] is True
    assert wide_spread["activation_allowed"] is False
    assert any("spread" in reason for reason in wide_spread["activation_reasons"])


def test_execution_quality_blocks_stale_contract_even_with_fresh_underlying():
    cfg = _cfg()
    now = datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc)
    ticker, depth = _execution_payload(now - timedelta(minutes=10))

    result = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        62.20,
        contract_size=0.01,
        session=_ExecutionSession(ticker, depth),
        now=now,
    )

    assert result["status"] == "BLOCKED"
    assert result["activation_allowed"] is False
    assert any("stale" in reason for reason in result["reasons"])


def test_execution_quality_blocks_when_underlying_is_unavailable():
    cfg = _cfg()
    now = datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc)
    ticker, depth = _execution_payload(now)

    result = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        None,
        contract_size=0.01,
        session=_ExecutionSession(ticker, depth),
        now=now,
    )

    assert result["status"] == "UNAVAILABLE"
    assert result["activation_allowed"] is False
    assert any("underlying" in reason for reason in result["reasons"])


def test_external_underlying_policy_allows_fresh_price_without_mexc_quote():
    cfg = _cfg()
    cfg.strategy["mexc_stock_futures"]["execution_quality"]["activation_price_source"] = "external_underlying"

    result = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        62.20,
        contract_size=0.01,
        session=_ExecutionSession({}, {}),
        now=datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc),
    )

    assert result["status"] == "EXTERNAL_UNDERLYING"
    assert result["activation_allowed"] is True
    assert result["price_source"] == "external_underlying"
    assert result["reference_price"] == 62.20


def test_external_underlying_policy_still_blocks_without_reference_price():
    cfg = _cfg()
    cfg.strategy["mexc_stock_futures"]["execution_quality"]["activation_price_source"] = "external_underlying"

    result = mexc_stock_futures.fetch_execution_quality(
        cfg,
        "MEXC:BACSTOCK_USDT",
        None,
        now=datetime(2026, 7, 29, 14, 0, tzinfo=timezone.utc),
    )

    assert result["status"] == "UNAVAILABLE"
    assert result["activation_allowed"] is False


def test_offsession_breakout_cannot_use_mexc_candles_for_underlying_levels():
    cfg = _cfg()
    now = datetime(2026, 7, 26, 12, 10, tzinfo=timezone.utc)
    ticker, _ = _execution_payload(now)
    ticker.update({"lastPrice": 102.0, "fairPrice": 102.05, "bid1": 101.98, "ask1": 102.02,
                   "amount24": None, "volume24": None})
    bars15 = _kline_payload(
        datetime(2026, 7, 26, 9, 30, tzinfo=timezone.utc), 11, 15, breakout=True
    )
    # Missing turnover/volume fields are not a hidden liquidity rejection.
    bars15.pop("vol")
    bars15.pop("amount")
    session = _OffsessionSession(
        ticker,
        bars15,
        {"time": [int(datetime(2026, 7, 26, hour, 0, tzinfo=timezone.utc).timestamp()) for hour in (9, 10, 11)],
         "open": [98.0, 99.0, 101.0], "high": [99.0, 101.5, 102.5],
         "low": [97.5, 98.5, 99.5], "close": [99.0, 101.0, 100.0],
         "vol": [None, None, None], "amount": [None, None, None]},
    )

    quality = mexc_stock_futures.fetch_offsession_market_quality(
        cfg, "MEXC:BACSTOCK_USDT", now=now, session=session
    )
    setup = mexc_stock_futures.build_offsession_breakout_setup(
        cfg, "MEXC:BACSTOCK_USDT", now=now, session=session
    )

    assert quality["activation_allowed"] is True
    assert quality["volume24"] is None
    assert any("volume24 unavailable" in warning for warning in quality["warnings"])
    assert setup["status"] == "UNAVAILABLE"
    assert setup["ready"] is False
    assert "MEXC contract OHLC" in setup["reasons"][0]


def test_offsession_short_plan_uses_resistance_stop_and_downside_targets():
    cfg = _cfg()
    plan = mexc_stock_futures.build_offsession_trade_plan(cfg, {
        "direction": "short", "price": 100.0, "breakdown_level": 99.0,
        "resistance_level": 101.0, "resistance_1h": 103.0,
    }, entry_price=99.0, direction="short")

    assert plan["valid"] is True
    assert plan["direction"] == "short"
    assert plan["stop"] > plan["entry"]
    assert plan["tp1"] < plan["entry"] < plan["stop"]


def test_offsession_market_quality_blocks_activation_on_wide_spread_or_fair_price_divergence():
    cfg = _cfg()
    now = datetime(2026, 7, 26, 12, 10, tzinfo=timezone.utc)
    ticker, _ = _execution_payload(now)
    session = _OffsessionSession({**ticker, "lastPrice": 100.0, "fairPrice": 103.0,
                                  "bid1": 98.0, "ask1": 102.0}, {}, {})

    result = mexc_stock_futures.fetch_offsession_market_quality(
        cfg, "MEXC:BACSTOCK_USDT", now=now, session=session
    )

    assert result["activation_allowed"] is False
    assert result["status"] == "BLOCKED"
    assert any("fair-price" in reason for reason in result["reasons"])
    assert any("spread" in reason for reason in result["activation_reasons"])
    assert any("fair-price" in reason for reason in result["reasons"])


def test_refresh_uses_only_contract_metadata_and_never_requests_ticker_data():
    cfg, conn = _cfg(), _conn()
    try:
        session = _DetailOnlySession([
            _contract("IONQSTOCK_USDT", "IONQSTOCK"),
            _contract("IONQSTOCK_USDC", "IONQSTOCK", quote="USDC"),
            _contract("OLDSTOCK_USDT", "OLDSTOCK", active=False),
            {**_contract("QQQSTOCK_USDT", "QQQSTOCK"),
             "conceptPlate": ["mc-trade-zone-stockindex"]},
            _contract("BTC_USDT", "BTC"),
        ])

        result = mexc_stock_futures.refresh_universe(cfg, conn, session=session)

        assert result["status"] == "ok"
        assert result["contracts"] == 3
        assert result["active"] == 2
        assert session.urls == [f"{mexc_stock_futures.DEFAULT_BASE_URL}/detail"]
        assert mexc_stock_futures.candidate_symbols(cfg, conn) == ["MEXC:IONQSTOCK_USDT"]
        row = db.active_mexc_stock_futures(conn)[0]
        assert row["amount24"] is None and row["last_price"] is None
    finally:
        conn.close()


def test_refresh_retries_once_on_alternative_public_mexc_host():
    cfg, conn = _cfg(), _conn()
    try:
        session = _FallbackDetailSession([_contract("IONQSTOCK_USDT", "IONQSTOCK")])

        result = mexc_stock_futures.refresh_universe(cfg, conn, session=session)

        assert result["status"] == "ok"
        assert session.urls == [
            f"{mexc_stock_futures.DEFAULT_BASE_URL}/detail",
            f"{mexc_stock_futures.LEGACY_BASE_URL}/detail",
        ]
        assert result["provider_url"] == mexc_stock_futures.LEGACY_BASE_URL
    finally:
        conn.close()


def test_execution_contract_quote_uses_external_underlying_price_volume_and_technicals():
    cfg, conn = _cfg(), _conn()
    try:
        db.upsert_mexc_stock_futures(conn, [_row()])
        underlying = Quote(
            ticker="APLD", ok=True, source="alpaca", as_of="2026-07-28T15:00:00+00:00",
            market_as_of="2026-07-28T15:00:00+00:00", is_realtime=True,
            data_age_minutes=0.1, price=27.75, rsi=62.0, ma20=25.0, ma50=22.0,
            volume=2_000_000, avg_volume_20d=1_000_000, volume_ratio=2.0,
            avg_dollar_volume=27_000_000,
        )

        quote = mexc_stock_futures.execution_quote_for_contract(
            cfg, conn, "MEXC:APLDSTOCK_USDT", underlying
        )

        assert quote.ok is True
        assert quote.ticker == "MEXC:APLDSTOCK_USDT"
        assert quote.price == 27.75
        assert quote.volume == 2_000_000
        assert quote.avg_dollar_volume == 27_000_000
        assert quote.rsi == 62.0 and quote.ma20 == 25.0
        assert quote.source == "alpaca"
        assert quote.execution_venue == "mexc"
        assert quote.analysis_ticker == "APLD"
        assert quote.analysis_data_policy == "external_underlying_only"
        assert not hasattr(quote, "mexc_amount24")
        assert not hasattr(quote, "mexc_spread_bps")
    finally:
        conn.close()


def test_missing_external_underlying_data_fails_closed_even_when_contract_is_active():
    cfg, conn = _cfg(), _conn()
    try:
        db.upsert_mexc_stock_futures(conn, [_row()])
        quote = mexc_stock_futures.execution_quote_for_contract(
            cfg, conn, "MEXC:APLDSTOCK_USDT", Quote(ticker="APLD", ok=False)
        )

        assert quote.ok is False
        assert "external quote unavailable" in quote.quote_unavailable_reason
    finally:
        conn.close()


def test_external_intraday_snapshot_is_mapped_to_active_contract_without_mexc_market_data():
    cfg, conn = _cfg(), _conn()
    try:
        db.upsert_mexc_stock_futures(conn, [_row()])
        snapshots = mexc_stock_futures.contract_snapshots_from_underlyings(cfg, conn, [{
            "ticker": "APLD", "price": 27.75, "change_pct": 3.2,
            "relative_volume": 2.1, "as_of": "2026-07-28T15:00:00+00:00",
            "source": "alpaca_intraday", "feed": "iex", "is_realtime": True,
        }])

        assert snapshots == [{
            "ticker": "MEXC:APLDSTOCK_USDT", "price": 27.75, "change_pct": 3.2,
            "relative_volume": 2.1, "as_of": "2026-07-28T15:00:00+00:00",
            "source": "alpaca_intraday", "feed": "iex", "is_realtime": True,
            "analysis_ticker": "APLD", "execution_venue": "mexc",
            "analysis_data_policy": "external_underlying_only",
        }]
    finally:
        conn.close()


def test_mexc_contract_is_speculative_only_and_non_us_calendar_is_warning_only():
    cfg, conn = _cfg(), _conn()
    try:
        db.upsert_mexc_stock_futures(conn, [_row("IONQSTOCK_USDT", "IONQ")])
        assert event_monitor.modes_for_ticker(cfg, conn, "MEXC:IONQSTOCK_USDT") == ["speculative"]
        assert mexc_stock_futures.calendar_ticker_for_ticker("MEXC:SKHYNIXSTOCK_USDT") is None
        result = event_calendar.apply_risks(
            cfg, conn, {"buy_candidates": []}, [],
            {"MEXC:SKHYNIXSTOCK_USDT": {"calendar_supported": False, "calendar_ticker": None}},
        )
        risk = result["speculative:MEXC:SKHYNIXSTOCK_USDT"]
        assert risk["hard_block"] is False
        assert risk["calendar_status"] == "UNAVAILABLE"
    finally:
        conn.close()


def test_external_symbol_aliases_use_real_provider_symbols_and_skip_delisted_name():
    cfg, conn = _cfg(), _conn()
    try:
        assert mexc_stock_futures._normalize_underlying(
            "ADVANTEST", "ADVANTESTSTOCK_USDT", cfg=cfg
        ) == "6857.T"
        assert mexc_stock_futures.underlying_from_ticker(
            "MEXC:BRKBSTOCK_USDT"
        ) == "BRK-B"
        assert mexc_stock_futures.underlying_from_ticker(
            "MEXC:SAMSUNGSTOCK_USDT"
        ) == "005930.KS"
        assert mexc_stock_futures.underlying_from_ticker(
            "MEXC:TSMCSTOCK_USDT"
        ) == "TSM"
        expected_new_aliases = {
            "AVC": "3017.TW", "ASE": "3711.TW", "TUC": "6274.TWO",
            "YAGEO": "2327.TW", "FANUC": "6954.T", "MELCO": "6503.T",
            "SMIC": "0981.HK", "AKESO": "9926.HK",
        }
        for source, expected in expected_new_aliases.items():
            assert mexc_stock_futures._normalize_underlying(
                source, f"{source}STOCK_USDT", cfg=cfg
            ) == expected
        expected_japanese_aliases = {
            "DISCO": "6146.T",
            "FUJIKURA": "5803.T",
            "FURUKAWA": "5801.T",
            "HITACHI": "6501.T",
            "IBIDEN": "4062.T",
            "KEYENCE": "6861.T",
            "NEC": "6701.T",
            "NINTENDO": "7974.T",
            "PANASONIC": "6752.T",
            "RECRUIT": "6098.T",
            "RENESAS": "6723.T",
            "TOYOTA": "7203.T",
        }
        for source, expected in expected_japanese_aliases.items():
            assert mexc_stock_futures._normalize_underlying(
                source, f"{source}STOCK_USDT", cfg=cfg
            ) == expected
        assert mexc_stock_futures.calendar_ticker_for_ticker(
            "MEXC:ADVANTESTSTOCK_USDT"
        ) is None
        assert "SHEIN" in mexc_stock_futures.DEFAULT_UNSUPPORTED_EXTERNAL_UNDERLYINGS
        assert "OURA" in mexc_stock_futures.DEFAULT_UNSUPPORTED_EXTERNAL_UNDERLYINGS
        assert mexc_stock_futures._is_individual_equity_contract({
            "conceptPlate": ["mc-trade-zone-Stock", "mc-trade-zone-preipo"],
        }) is False

        db.upsert_mexc_stock_futures(conn, [
            _row("CYBRSTOCK_USDT", "CYBR"),
            _row("KOKUSAISTOCK_USDT", "KOKUSAI"),
            _row("AJINOMOTOSTOCK_USDT", "AJINOMOTO"),
            _row("FOURSTOCK_USDT", "4"),
            _row("ADVANTESTSTOCK_USDT", "6857.T"),
        ])
        rows = mexc_stock_futures.candidate_rows(cfg, conn)
        assert [row["underlying_ticker"] for row in rows] == ["6857.T"]
        assert mexc_stock_futures.full_universe_rows(cfg, conn) == rows
    finally:
        conn.close()
