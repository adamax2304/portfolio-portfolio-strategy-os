from datetime import datetime, timezone

from services import armed_watch, crypto_market, db, digest


class _Cfg:
    strategy = {
        "armed_watch": {"enabled": True, "send_telegram": True},
        "crypto_armed_watch": {
            "enabled": True,
            "interval_minutes": 5,
            "max_execution_basis_pct": 0.25,
            "max_execution_spread_pct": 0.15,
            "plans": {
                "BTCUSDT": {
                    "enabled": True,
                    "setup_type": "Crypto BTC pullback reclaim",
                    "expiry_hours": 24,
                    "entry": {
                        "kind": "pullback_reclaim",
                        "zone_low": 100.0,
                        "zone_high": 102.0,
                        "support_level": 99.0,
                        "reclaim_level": 100.5,
                        "min_5m_volume_ratio": 0.8,
                    },
                    "stop_level": 97.0,
                    "targets": [105.0, 110.0],
                },
                "SOLUSDT": {
                    "enabled": True,
                    "setup_type": "Crypto SOL volume breakout",
                    "expiry_hours": 24,
                    "entry": {
                        "kind": "breakout",
                        "confirmation_level": 50.0,
                        "min_15m_volume_ratio": 1.25,
                        "max_extension_pct": 1.0,
                    },
                    "stop_level": 48.0,
                    "targets": [52.0, 54.0],
                },
            },
        },
    }
    telegram_token = "token"
    allowed_chat_id = 123

    @property
    def armed_watch_cfg(self):
        return self.strategy["armed_watch"]

    @property
    def crypto_armed_watch_cfg(self):
        return self.strategy["crypto_armed_watch"]

    def is_telegram_ready(self):
        return True


def _conn():
    conn = db.connect(":memory:")
    db.init_db(conn)
    db.save_global_market_risk_snapshot(conn, {
        "regime": "NORMAL", "global_score": 10,
        "policy": {"speculative_size_multiplier": 1.0,
                   "new_speculative_entries": "ALLOWED",
                   "breakout_entries": "ALLOWED"},
    })
    return conn


def _snapshot(price=101.0, *, rvol_5m=1.1, rvol_15m=1.5):
    candle = {"low": 99.5, "close": 101.0, "volume": 10.0}
    return {
        "ok": True, "fresh": True, "price": price,
        "volume_ratio_5m": rvol_5m, "volume_ratio_15m": rvol_15m,
        "candles_5m": [candle, candle, candle],
        "candles_15m": [candle, candle, candle],
    }


def _execution(*, basis=0.05, spread=0.02):
    return {"ok": True, "basis_pct": basis, "spread_pct": spread,
            "bid": 100.9, "ask": 101.1}


def test_seed_creates_deduplicated_crypto_watches():
    cfg, conn = _Cfg(), _conn()
    first = crypto_market.seed_armed_watches(
        cfg, conn, created_at=datetime(2026, 7, 30, tzinfo=timezone.utc)
    )
    second = crypto_market.seed_armed_watches(
        cfg, conn, created_at=datetime(2026, 7, 30, tzinfo=timezone.utc)
    )
    assert [row["created"] for row in first] == [True, True]
    assert [row["created"] for row in second] == [False, False]
    rows = db.armed_watches(conn, status="WATCHING")
    assert {row["ticker"] for row in rows} == {"CRYPTO:BTCUSDT", "CRYPTO:SOLUSDT"}


def test_crypto_pullback_requires_fresh_volume_structure_and_execution_quality():
    plan = _Cfg().crypto_armed_watch_cfg["plans"]["BTCUSDT"]
    assert crypto_market.evaluate_plan(plan, _snapshot(), _execution())
    assert crypto_market.evaluate_plan(plan, _snapshot(rvol_5m=0.5), _execution()) is None
    assert crypto_market.evaluate_plan(plan, _snapshot(), _execution(basis=0.30)) is None
    assert crypto_market.evaluate_plan(plan, _snapshot(), _execution(spread=0.20)) is None


def test_crypto_monitor_sends_only_after_activation(monkeypatch):
    cfg, conn = _Cfg(), _conn()
    crypto_market.seed_armed_watches(cfg, conn)
    sent = []
    monkeypatch.setattr(
        crypto_market, "check_watch",
        lambda *args, **kwargs: {
            "ok": True, "price": 101.0,
            "reason": "5m pullback held 99 and reclaimed 100.5 with 1.10x volume",
            "execution": _execution(),
        },
    )
    monkeypatch.setattr(
        digest, "send_to_telegram",
        lambda token, chat_id, text: sent.append(text) or True,
    )
    result = armed_watch.run_crypto_monitor(cfg, conn, send=True)
    assert len(result["triggered"]) == 2
    assert result["llm_api_calls"] == 0
    assert result["automatic_trades"] == 0
    assert len(sent) == 2
    assert all("CRYPTO ARMED WATCH ACTIVATED" in message for message in sent)
    assert conn.execute("SELECT COUNT(*) AS n FROM transactions").fetchone()["n"] == 0
