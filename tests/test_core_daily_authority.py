"""The retired daily analyst cannot issue IG-QS CORE signals."""
from __future__ import annotations

from app.config import Config
from services import core_ig_qs, daily, digest, llm_analyzer


def _legacy_output():
    return {
        "market_summary": "Market context only.",
        "core_actions": [{"ticker": "FTNT", "action": "buy", "reason": "legacy"}],
        "opportunity_actions": [{"ticker": "RKLB", "action": "watch", "reason": "event"}],
        "speculative_actions": [],
        "do_not_buy": [],
        "sell_or_trim": [{"ticker": "EWZ", "action": "trim", "reason": "legacy"}],
        "watchlist_updates": [],
        "alerts": [
            {"mode": "core", "ticker": "EWZ", "alert_type": "overbought", "message": "legacy"},
            {"mode": "OPPORTUNITY", "ticker": "RKLB", "alert_type": "watch", "message": "event"},
        ],
    }


def test_ig_qs_isolates_old_daily_core_actions_but_keeps_other_modes():
    report = {"active_core_strategy": core_ig_qs.STRATEGY_ID,
              "sell_trim": [{"ticker": "EWZ"}]}
    output = daily._isolate_ig_qs_daily_output(report, _legacy_output())
    assert output["core_actions"] == []
    assert output["sell_or_trim"] == []
    assert [alert["ticker"] for alert in output["alerts"]] == ["RKLB"]
    assert report["sell_trim"] == []
    assert report["legacy_core_suppressed"] == {
        "core_actions": 1, "sell_or_trim": 1, "core_alerts": 1,
    }


def test_legacy_daily_output_is_unchanged_when_ig_qs_is_not_active():
    output = _legacy_output()
    report = {"active_core_strategy": "LEGACY_V3_3", "sell_trim": [{"ticker": "EWZ"}]}
    assert daily._isolate_ig_qs_daily_output(report, output) is output
    assert report["sell_trim"] == [{"ticker": "EWZ"}]


def test_final_persistence_and_render_guard_even_if_raw_llm_output_leaks(
        tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(daily.digest, "persist", lambda conn, report: None)
    monkeypatch.setattr(daily.db, "add_alert", lambda conn, **row: saved.append(row))
    monkeypatch.setattr(daily, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(daily.digest, "render_telegram", lambda report: "digest")
    report = {
        "date": "2026-10-14", "active_core_strategy": core_ig_qs.STRATEGY_ID,
        "opportunities": [], "sell_trim": [{"ticker": "EWZ", "action": "trim", "reason": "old"}],
        "speculative": {"candidates": []}, "llm": _legacy_output(),
    }
    daily._persist_full(None, report)
    assert [row["ticker"] for row in saved] == ["RKLB"]
    rendered = daily.render_full(report)
    assert "CORE FTNT" not in rendered
    assert "SELL/TRIM EWZ" not in rendered
    assert "OPP RKLB" in rendered


def test_daily_prompt_and_context_do_not_route_retired_core_policy():
    cfg = Config(load_env=False)
    prompt = llm_analyzer._system_prompt(cfg)
    assert core_ig_qs.STRATEGY_ID in prompt
    assert '"target_allocations":' not in prompt
    assert '"core_actions"' in prompt
    report = {
        "date": "2026-10-14", "active_core_strategy": core_ig_qs.STRATEGY_ID,
        "portfolio": {"long_term_book_value": 100, "total_pnl_core": 0,
                      "total_pnl_pct_core": 0, "positions": [], "unpriced": []},
        "sector_weights": None, "correlation_guardrail": {},
        "macro_kill_switch_active": False, "speculative_sleeve": {},
        "buy_candidates": [], "overheated": [],
        "limit_violations": [{"ticker": "FTNT", "rule": "old"}],
        "sell_trim": [{"ticker": "EWZ"}], "speculative": {},
    }
    context = llm_analyzer.build_context(cfg, report)
    assert context["limit_violations"] == []
    assert context["sell_trim_signals"] == []


def test_daily_accumulation_status_counts_all_current_targets_and_gap_types():
    result = {
        "decisions": [
            {"ticker": "AVGO", "action": "SMALL ADD", "proposed_tranche_usd": 12,
             "price": 350, "strategic_target_pct": 6, "current_actual_pct": 5,
             "opportunity_score": 90, "why_now": "bounded add"},
            {"ticker": "IVV", "action": "WATCH", "proposed_tranche_usd": 0,
             "strategic_target_pct": 6, "current_actual_pct": 0,
             "valuation_state": "EXPENSIVE",
             "blocking_data_gaps": ["grounded_forward_return"],
             "why_now": "valuation unattractive"},
        ],
    }
    rendered = core_ig_qs.render_daily_accumulation_status(Config(load_env=False), result)
    assert "Reviewed 2 approved targets: 1 qualified for manual add, 1 did not." in rendered
    assert "evidence gaps 1, expensive valuation 1, near 52-week high 0" in rendered


def test_rule_based_digest_cannot_persist_retired_core_risk_alerts(
        tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(digest.db, "save_daily_report", lambda conn, day, payload: None)
    monkeypatch.setattr(digest.db, "add_alert", lambda conn, **row: saved.append(row))
    monkeypatch.setattr(digest, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(digest, "render_telegram", lambda report: "digest")
    report = {
        "date": "2026-10-14", "active_core_strategy": core_ig_qs.STRATEGY_ID,
        "buy_candidates": [{"ticker": "FTNT", "sector": "old", "action": "buy",
                            "reason": "old", "score": 90}],
        "correlation_guardrail": {"exceeded": True, "combined_weight": 30,
                                  "max_combined": 25, "over_by": 5},
        "speculative_sleeve": {"exceeded": False},
        "limit_violations": [{"ticker": "FTNT", "rule": "old", "detail": "old"}],
    }
    digest.persist(None, report)
    assert saved == []

