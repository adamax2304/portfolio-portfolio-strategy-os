"""Regression coverage for the manual CLI renderers."""

from __future__ import annotations

from types import SimpleNamespace

from app import main


def test_cmd_spec_check_ignores_intraday_detail_metadata(monkeypatch, capsys):
    """The additive `_detail` payload must not be treated as a trend row."""

    result = {
        "ok": True,
        "ticker": "AVGO",
        "price": 384.0,
        "data_freshness": "FRESH",
        "data_source": "test",
        "data_age_seconds": 1.0,
        "market_session": "REGULAR",
        "data_conflict": None,
        "intraday_timeframes": {
            "1h": {"direction": "up"},
            "4h": {"direction": "down"},
            "15m": {"direction": "up"},
            "5m": {"direction": "up"},
            "_detail": {"1h": {"freshness": "FRESH"}},
        },
        "setup_type": "test",
        "setup_rationale": "test rationale",
        "idea_quality_score": 70.0,
        "idea_quality_caveat": "test",
        "entry_quality_score": 60.0,
        "entry_tiers": {},
        "chase_risk": "low",
        "precision_allowed": True,
        "precision_denied_reason": None,
    }

    monkeypatch.setattr(main.db, "connect", lambda _path: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(main.db, "init_db", lambda _conn: None)
    from services import trade_signals
    monkeypatch.setattr(trade_signals, "spec_check", lambda *_args, **_kwargs: result)

    main.cmd_spec_check(SimpleNamespace(db_path=":memory:"), "AVGO")

    assert "Intraday (1H/4H/15m/5m): 1h up / 4h down / 15m up / 5m up" in capsys.readouterr().out
