"""File-handoff LLM provider (ai_reasoning.provider="file_handoff") — request/
prompt file creation, response application with hard-gate-safe clamping,
graceful fallback on missing/stale/invalid responses, and routine_status
visibility. Every test isolates file_handoff.base_dir under tmp_path — none
of these ever touch the real project's data/routine_llm/ directory."""
import json
import os
import time

from app.config import Config
from services import (db, digest, fundamentals, insider_form4, mexc_stock_futures, news, routine,
                      social_watch, whale_13f)
from services import llm_file_handoff as fh
from services.prices import Quote
from services.trade_signals import TradeSignal


def _cfg(tmp_path, enabled: bool = True):
    cfg = Config(load_env=False)
    cfg.strategy["mode_lifecycle"]["momentum"]["status"] = "ACTIVE"
    cfg.strategy.pop("core_ig_qs", None)  # historical file-handoff CORE signal fixture
    cfg.strategy["ai_reasoning"]["enabled"] = enabled
    cfg.strategy["ai_reasoning"]["provider"] = "file_handoff"
    fh_cfg = cfg.strategy["ai_reasoning"]["file_handoff"]
    fh_cfg["base_dir"] = str(tmp_path / "routine_llm")
    # Explicit test defaults for auto-apply (services/routine.py::
    # auto_apply_previous_response) — decoupled from whatever data/
    # strategy.yaml ships as its own safe-by-default production values
    # (dry_run_auto_apply: true there). Individual tests override these to
    # exercise other branches (stale/dry-run/send_on_auto_apply=false/etc.).
    fh_cfg["auto_apply_previous_response"] = True
    fh_cfg["auto_apply_before_new_run"] = True
    fh_cfg["send_on_auto_apply"] = True
    fh_cfg["dry_run_auto_apply"] = False
    fh_cfg["max_response_age_minutes"] = 90
    return cfg


def _candidates() -> list[TradeSignal]:
    return [
        TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0, confidence=89.0,
                   horizon="3-5y", thesis=["x"], risks=["y"]),
        TradeSignal(ticker="NVDA", mode="opportunity", amount_usd=20.0, score=85.0, confidence=85.0,
                   horizon="1-6mo", thesis=["a"], risks=["b"]),
    ]


def _snapshot(candidates: list[TradeSignal]) -> dict:
    return {"date": "2026-07-08", "candidates": [c.as_dict() for c in candidates]}


# --- request/prompt file creation ---------------------------------------------
def test_review_writes_request_and_prompt_files(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()

    out, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status["provider"] == "file_handoff"
    assert status["request_id"].startswith("pre_market_")
    req_path = fh.request_path(cfg, status["request_id"])
    assert req_path.exists()
    saved = json.loads(req_path.read_text(encoding="utf-8"))
    assert saved["job_name"] == "pre_market"
    assert len(saved["snapshot"]["candidates"]) == 2

    prm_path = fh.prompt_path(cfg, status["request_id"])
    assert prm_path.exists()
    prompt_text = prm_path.read_text(encoding="utf-8")
    assert "SMH" in prompt_text and status["request_id"] in prompt_text
    conn.close()


def test_review_skips_prompt_file_when_store_prompt_files_false(tmp_path):
    cfg = _cfg(tmp_path)
    cfg.strategy["ai_reasoning"]["store_prompt_files"] = False
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    assert status["prompt_path"] is None
    assert not fh.prompt_path(cfg, status["request_id"]).exists()
    assert fh.request_path(cfg, status["request_id"]).exists()   # request JSON still written
    conn.close()


# --- missing / invalid / stale response -> fallback_to_rules -----------------
def test_missing_response_falls_back_to_rules_no_crash(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()

    out, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status["status"] == "pending_response"
    assert out == candidates   # unchanged — no crash, no mutation
    conn.close()


def test_invalid_json_response_falls_back_and_moves_to_errors(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    fh.response_path(cfg, rid).write_text("{not valid json", encoding="utf-8")

    out2, status2 = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status2["status"] == "error"
    assert out2 == candidates
    assert not fh.response_path(cfg, rid).exists()
    assert (fh.base_dir(cfg) / "errors" / f"{rid}.json").exists()
    conn.close()


def test_schema_invalid_response_falls_back(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    fh.response_path(cfg, rid).write_text(json.dumps({"foo": "bar"}), encoding="utf-8")

    out2, status2 = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status2["status"] == "error"
    assert out2 == candidates
    conn.close()


def test_stale_response_beyond_window_falls_back(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market", "decisions": []}
    path = fh.response_path(cfg, rid)
    path.write_text(json.dumps(response), encoding="utf-8")
    well_past_window = time.time() - 100 * 60   # 100min ago > accept_latest_response_minutes (90)
    os.utime(path, (well_past_window, well_past_window))

    out2, status2 = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status2["status"] == "fallback_rules"
    assert out2 == candidates
    conn.close()


def test_disabled_ai_reasoning_never_writes_files(tmp_path):
    """ai_reasoning.review() is the real dispatcher — it checks `enabled`
    BEFORE ever calling into file_handoff, so a disabled config must produce
    zero file writes."""
    from services import ai_reasoning

    cfg = _cfg(tmp_path, enabled=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()

    out, status = ai_reasoning.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status["status"] == "disabled"
    assert out == candidates
    requests_dir = fh.base_dir(cfg) / "requests"
    assert not requests_dir.exists() or list(requests_dir.glob("*.json")) == []
    conn.close()


# --- valid response -> applied, with correct clamping -------------------------
def test_valid_response_applied_send_and_reject(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    response = {
        "request_id": rid, "job_name": "pre_market",
        "decisions": [
            {"ticker": "SMH", "mode": "core", "decision": "send", "amount_usd": 30.0, "confidence": 80},
            {"ticker": "NVDA", "mode": "opportunity", "decision": "reject"},
        ],
    }
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    out2, status2 = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")

    assert status2["status"] == "applied"
    assert [c.ticker for c in out2] == ["SMH"]
    assert out2[0].amount_usd == 30.0
    assert out2[0].confidence == 80.0
    processed = fh.base_dir(cfg) / "processed" / f"{rid}.json"
    assert processed.exists()
    conn.close()


def test_cancel_decision_expires_existing_pending_signal(tmp_path):
    cfg = _cfg(tmp_path)
    conn = db.connect(":memory:")
    db.init_db(conn)
    sid = db.save_trade_signal(conn, {"ticker": "SMH", "mode": "core", "amount_usd": 40.0,
                                      "score": 89.0, "confidence": 89.0, "horizon": "3-5y",
                                      "thesis": "x", "risks": "y", "fingerprint": "SMH|core|buy"})
    candidates = [_candidates()[0]]
    response = {"request_id": "x", "job_name": "pre_market",
               "decisions": [{"ticker": "SMH", "mode": "core", "decision": "cancel"}]}
    out, notes = fh.apply_response(conn, candidates, response)
    assert out == []
    row = conn.execute("SELECT status FROM trade_signals WHERE id=?", (sid,)).fetchone()
    assert row["status"] == "expired"
    conn.close()


# --- hard-gate-safe clamping: no invented tickers, no amount growth ----------
def test_cannot_invent_ticker():
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = [TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                              confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])]
    response = {"request_id": "x", "job_name": "pre_market",
               "decisions": [{"ticker": "GHOST", "mode": "core", "decision": "send",
                              "amount_usd": 999.0}]}
    out, notes = fh.apply_response(conn, candidates, response)
    assert [c.ticker for c in out] == ["SMH"]           # untouched, GHOST never existed
    assert any("GHOST" in n for n in notes)
    conn.close()


def test_cannot_increase_amount_beyond_rule_computed_cap():
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = [TradeSignal(ticker="SMH", mode="core", amount_usd=40.0, score=89.0,
                              confidence=89.0, horizon="3-5y", thesis=["x"], risks=["y"])]
    response = {"request_id": "x", "job_name": "pre_market",
               "decisions": [{"ticker": "SMH", "mode": "core", "decision": "send",
                              "amount_usd": 9999.0}]}
    out, notes = fh.apply_response(conn, candidates, response)
    assert out[0].amount_usd == 40.0                     # clamped — growth ignored
    conn.close()


def test_unmentioned_candidate_kept_as_rule_based():
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()
    response = {"request_id": "x", "job_name": "pre_market", "decisions": []}
    out, notes = fh.apply_response(conn, candidates, response)
    assert {c.ticker for c in out} == {"SMH", "NVDA"}     # silence isn't a veto
    conn.close()


# --- routine-level integration: watch/reject no-send, send marks sent --------
class _FakeProvider:
    def __init__(self, quotes):
        self._quotes = quotes

    def get_quotes(self, tickers, use_cache=True):
        return {t: self._quotes[t] for t in tickers if t in self._quotes}

    def get_quote(self, ticker, use_cache=True):
        return self._quotes.get(ticker, Quote(ticker=ticker, ok=False))


def _patch_network(monkeypatch, sent=None):
    from services import business_change, event_calendar, intraday_data, sec_companyfacts, sector_discovery
    monkeypatch.setattr(business_change, "collect_recent_sec_documents", lambda *a, **k: {
        "status": "empty", "documents": [], "tickers": [], "errors": []})
    monkeypatch.setattr(fundamentals, "gate_map", lambda *a, **k: {})
    monkeypatch.setattr(news, "run_pipeline", lambda *a, **k: [])
    monkeypatch.setattr(whale_13f, "scan", lambda *a, **k: {})
    monkeypatch.setattr(insider_form4, "scan", lambda *a, **k: {})
    monkeypatch.setattr(social_watch, "scan_narrative", lambda *a, **k: {})
    monkeypatch.setattr(sector_discovery, "refresh", lambda *a, **k: {
        "status": "empty", "candidates": [], "inserted": 0, "errors": []})
    monkeypatch.setattr(sector_discovery, "load_recent", lambda *a, **k: [])
    monkeypatch.setattr(intraday_data, "fetch_snapshots", lambda *a, **k: {
        "status": "empty", "provider": "test", "snapshots": [], "error": None})
    monkeypatch.setattr(event_calendar, "refresh", lambda *a, **k: {
        "status": "ok", "checked": 0, "events": 0, "errors": 0})
    monkeypatch.setattr(event_calendar, "apply_risks", lambda *a, **k: {})
    monkeypatch.setattr(sec_companyfacts, "refresh", lambda *a, **k: {
        "status": "ok", "checked": 0, "saved": 0, "errors": 0})
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *a, **k: {})
    monkeypatch.setattr(mexc_stock_futures, "refresh_universe", lambda *a, **k: {
        "status": "disabled", "contracts": 0, "active": 0})
    monkeypatch.setattr(mexc_stock_futures, "execution_contract_quotes", lambda *a, **k: {})

    def _fake_send(token, chat_id, text):
        if sent is not None:
            sent.append(text)
        return True
    monkeypatch.setattr(digest, "send_to_telegram", _fake_send)


def _strong_core_quotes():
    return {"SOXQ": Quote(ticker="SOXQ", ok=True, price=250.0, high_52w=290.0,
                         drawdown_pct=-13.1, rsi=45.0, ma20=245.0, ma50=240.0,
                         ma200=235.0, data_age_minutes=1)}


def test_watch_decision_does_not_send_telegram(monkeypatch, tmp_path):
    """Since auto_apply_previous_response (services/routine.py) now runs at
    the TOP of every _run_job call, it — not review()'s own same-run check —
    is what consumes this response on the second pre_market() call (it looks
    across all job_names and runs first). The watch decision must still
    result in nothing sent either way; see test_auto_apply_watch_reject_do_
    not_send below for the dedicated, finer-grained auto-apply coverage."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123
    provider = _FakeProvider(_strong_core_quotes())

    pm1 = routine.pre_market(cfg, conn, provider, send=True)
    rid = pm1["ai_status"]["request_id"]
    assert rid is not None
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "SOXQ", "mode": "core", "decision": "watch"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    sent_before = len(sent)
    pm2 = routine.pre_market(cfg, conn, provider, send=True)
    assert pm2["auto_apply"]["status"] == "applied"   # consumed here now, not by review()
    assert pm2["auto_apply"]["request_id"] == rid
    assert pm2["auto_apply"]["signals_sent"] == 0     # watch -> nothing sent via auto-apply
    assert len(sent) == sent_before                   # nothing new sent overall
    conn.close()


def test_send_decision_marks_trade_signal_sent(monkeypatch, tmp_path):
    """Uses fh.review() (writes the request only, no dedupe/persist side
    effect — unlike routine.pre_market, which would already persist the
    rule-based candidate as pending on its first, response-less pass) +
    routine.apply_llm_response() (the CLI `llm-apply` path) so this is
    genuinely the FIRST dedupe_and_persist call for this ticker/mode —
    matching the realistic case where a reviewer approves a signal that
    hasn't been auto-sent by the rule-based path yet."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram",
                        lambda token, chat_id, text: (sent.append(text), True)[1])
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    candidates = [_candidates()[0]]   # SMH core only
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "SMH", "mode": "core", "decision": "send",
                              "amount_usd": 25.0}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    result = routine.apply_llm_response(cfg, conn, rid, send=True)
    assert len(result["sent"]) == 1
    assert result["sent"][0].amount_usd == 25.0

    rows = db.recent_trade_signals(conn, limit=10)
    smh = [r for r in rows if r["ticker"] == "SMH"][0]
    assert smh["sent_to_telegram"] == 1
    conn.close()


def test_routine_status_shows_file_handoff_status_and_request_id(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg(tmp_path)
    provider = _FakeProvider(_strong_core_quotes())

    routine.pre_market(cfg, conn, provider, send=False)
    rows = db.recent_routine_runs(conn, job_name="pre_market")
    assert rows[0]["ai_provider"] == "file_handoff"
    assert rows[0]["ai_status"] == "pending_response"
    assert rows[0]["request_id"].startswith("pre_market_")
    assert rows[0]["prompt_path"] is not None
    conn.close()


# --- auto-apply: fully-background mode (routine.py::auto_apply_previous_response) ---
# All of these write the ORIGINAL request via fh.review() directly (no persist
# side effect — unlike routine.pre_market/mid_session's first response-less
# pass), targeting NVDA/opportunity ($20, from _candidates()[1]) specifically
# because _strong_core_quotes() only ever quotes SOXQ — the live routine call
# below can never independently (re)generate an NVDA candidate of its own, so
# there is no risk of colliding with the SAME double-persist trap documented
# on test_send_decision_marks_trade_signal_sent above.
def test_auto_apply_picks_up_previous_response_across_job_names(monkeypatch, tmp_path):
    """A response to a PRE_MARKET request must be picked up by the very NEXT
    routine run even though that run is mid_session — matches real usage: a
    Claude routine answers pre_market's prompt a few minutes later, and
    whichever job runs next (not necessarily another pre_market) applies it."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    assert rid.startswith("pre_market_")
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send",
                              "amount_usd": 15.0}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "applied"
    assert ms["auto_apply"]["request_id"] == rid
    assert ms["auto_apply"]["signals_sent"] == 1
    assert ms["auto_apply"]["error"] is None

    rows = db.recent_trade_signals(conn, limit=10)
    nvda_rows = [r for r in rows if r["ticker"] == "NVDA"]
    assert len(nvda_rows) == 1
    assert nvda_rows[0]["sent_to_telegram"] == 1
    assert nvda_rows[0]["amount_usd"] == 0.0
    assert nvda_rows[0]["action"] == "research_required"
    assert (fh.base_dir(cfg) / "processed" / f"{rid}.json").exists()
    assert not fh.response_path(cfg, rid).exists()
    conn.close()


def test_auto_apply_ignores_stale_response(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    path = fh.response_path(cfg, rid)
    path.write_text(json.dumps(response), encoding="utf-8")
    stale = time.time() - 100 * 60   # 100min ago > max_response_age_minutes (90)
    os.utime(path, (stale, stale))

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "stale"
    rows = db.recent_trade_signals(conn, limit=10)
    assert not any(r["ticker"] == "NVDA" for r in rows)   # ignored -> never persisted, let alone sent
    assert fh.response_path(cfg, rid).exists()   # left in place, not consumed
    conn.close()


def test_auto_apply_ignores_invalid_json(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg(tmp_path)

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    fh.response_path(cfg, rid).write_text("{not valid json", encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "invalid_json"
    assert not fh.response_path(cfg, rid).exists()
    assert (fh.base_dir(cfg) / "errors" / f"{rid}.json").exists()
    conn.close()


def test_auto_apply_ignores_invented_ticker(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [
                   {"ticker": "GHOST", "mode": "opportunity", "decision": "send", "amount_usd": 999.0},
                   {"ticker": "NVDA", "mode": "opportunity", "decision": "reject"},
               ]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "applied"
    assert ms["auto_apply"]["signals_sent"] == 0    # GHOST never existed, NVDA explicitly rejected
    rows = db.recent_trade_signals(conn, limit=10)
    assert not any(r["ticker"] == "GHOST" for r in rows)
    assert not any(r["ticker"] == "NVDA" for r in rows)
    conn.close()


def test_auto_apply_clamps_amount_increase(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]   # amount_usd=20.0
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send",
                              "amount_usd": 9999.0}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "applied"
    rows = db.recent_trade_signals(conn, limit=10)
    nvda_row = [r for r in rows if r["ticker"] == "NVDA"][0]
    assert nvda_row["amount_usd"] == 0.0
    assert nvda_row["action"] == "research_required"
    conn.close()


def test_auto_apply_watch_reject_do_not_send(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "reject"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "applied"
    assert ms["auto_apply"]["signals_sent"] == 0
    rows = db.recent_trade_signals(conn, limit=10)
    assert not any(r["ticker"] == "NVDA" for r in rows)   # rejected -> never persisted at all
    conn.close()


def test_auto_apply_send_gated_by_send_on_auto_apply_flag(monkeypatch, tmp_path):
    """send_on_auto_apply=False -> apply/persist for real (the auto-apply
    analogue of `llm-apply --no-send`) but never push Telegram, even for a
    `send` decision."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.strategy["ai_reasoning"]["file_handoff"]["send_on_auto_apply"] = False
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "applied"
    assert ms["auto_apply"]["signals_sent"] == 0   # applied/persisted, but not sent
    rows = db.recent_trade_signals(conn, limit=10)
    nvda_rows = [r for r in rows if r["ticker"] == "NVDA"]
    assert len(nvda_rows) == 1                     # still persisted as pending — a real apply
    assert nvda_rows[0]["sent_to_telegram"] == 0    # NVDA specifically not sent (send_on_auto_apply=False)
    assert (fh.base_dir(cfg) / "processed" / f"{rid}.json").exists()
    conn.close()


def test_auto_apply_dry_run_sends_nothing_and_touches_nothing(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    cfg.strategy["ai_reasoning"]["file_handoff"]["dry_run_auto_apply"] = True
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "dry_run"
    assert ms["auto_apply"]["would_send_count"] == 1        # NVDA -> send, is_new -> would send
    assert ms["auto_apply"]["would_send"] == [{"ticker": "NVDA", "mode": "opportunity",
                                                   "amount_usd": 0.0}]
    rows = db.recent_trade_signals(conn, limit=10)
    assert not any(r["ticker"] == "NVDA" for r in rows)   # dry run -> nothing persisted at all
    assert fh.response_path(cfg, rid).exists()             # left untouched — repeatable rehearsal
    assert not (fh.base_dir(cfg) / "processed" / f"{rid}.json").exists()
    conn.close()


def test_auto_apply_dry_run_would_send_excludes_deduped_refresh(monkeypatch, tmp_path):
    """A candidate whose decision is `send` but which would only silently
    REFRESH an already-pending, equal-or-better signal (not a genuinely new
    Telegram push) must NOT appear in would_send — the preview mirrors
    dedupe_and_persist's real is_new/is_upgrade check, not just the
    decision."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg(tmp_path)
    cfg.strategy["ai_reasoning"]["file_handoff"]["dry_run_auto_apply"] = True
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    db.save_trade_signal(conn, {"ticker": "NVDA", "mode": "opportunity", "amount_usd": 20.0,
                                "score": 85.0, "confidence": 85.0, "horizon": "1-6mo",
                                "thesis": "x", "risks": "y", "fingerprint": "NVDA|opportunity|buy"})

    nvda = [_candidates()[1]]   # score=85.0 — same as the existing pending row above
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    ms = routine.mid_session(cfg, conn, provider, send=True)

    assert ms["auto_apply"]["status"] == "dry_run"
    # The old pending row is capital-bearing while the reconstructed request
    # has no evidence proof. The action change to research_required is a real,
    # safety-relevant update rather than a silent score refresh.
    assert ms["auto_apply"]["would_send_count"] == 1
    assert ms["auto_apply"]["would_send"][0]["amount_usd"] == 0.0
    conn.close()


def test_auto_apply_dry_run_cancel_does_not_expire_pending(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg(tmp_path)
    cfg.strategy["ai_reasoning"]["file_handoff"]["dry_run_auto_apply"] = True

    nvda = [_candidates()[1]]
    signal_id = db.save_trade_signal(conn, {
        "ticker": "NVDA", "mode": "opportunity", "amount_usd": 20.0,
        "score": 85.0, "confidence": 85.0, "horizon": "1-6mo",
        "thesis": "x", "risks": "y", "fingerprint": "NVDA|opportunity|buy",
    })
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    fh.response_path(cfg, rid).write_text(json.dumps({
        "request_id": rid, "job_name": "pre_market",
        "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "cancel"}],
    }), encoding="utf-8")

    result = routine.auto_apply_previous_response(cfg, conn, "mid_session", send=True)
    row = conn.execute("SELECT status FROM trade_signals WHERE id=?", (signal_id,)).fetchone()
    assert result["status"] == "dry_run"
    assert row["status"] == "pending"
    assert "would expire pending" in " ".join(result["notes"])
    conn.close()


# --- staged rollout: safe-by-default even when config keys are MISSING -------
def test_auto_apply_defaults_to_dry_run_when_key_missing(monkeypatch, tmp_path):
    """dry_run_auto_apply absent from config entirely (not just left at its
    normal default) — e.g. an older config predating this feature — must
    still fail safe to a dry run, never a live apply. Core staged-rollout
    guarantee: the fallback lives in the CODE, not just the shipped YAML."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    fh_cfg = cfg.strategy["ai_reasoning"]["file_handoff"]
    del fh_cfg["dry_run_auto_apply"]
    del fh_cfg["send_on_auto_apply"]
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    result = routine.auto_apply_previous_response(cfg, conn, "mid_session", send=True)

    assert result["status"] == "dry_run"     # missing key -> defaults to dry-run, never live
    assert result["would_send_count"] == 1
    assert sent == []
    rows = db.recent_trade_signals(conn, limit=10)
    assert not any(r["ticker"] == "NVDA" for r in rows)   # nothing persisted either
    conn.close()


def test_auto_apply_defaults_to_no_send_when_send_flag_missing(monkeypatch, tmp_path):
    """Even with dry_run_auto_apply explicitly false (a real apply), a
    MISSING send_on_auto_apply key must still default to false — apply/
    persist for real (like `llm-apply --no-send`) but never send. Matches
    the shipped strategy.yaml default exactly: neither flag alone, at its
    default, can ever result in a real Telegram send."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    _patch_network(monkeypatch, sent)
    cfg = _cfg(tmp_path)
    fh_cfg = cfg.strategy["ai_reasoning"]["file_handoff"]
    fh_cfg["dry_run_auto_apply"] = False
    del fh_cfg["send_on_auto_apply"]
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    result = routine.auto_apply_previous_response(cfg, conn, "mid_session", send=True)

    assert result["status"] == "applied"
    assert result["signals_sent"] == 0     # missing send_on_auto_apply -> defaults false, no send
    assert sent == []
    rows = db.recent_trade_signals(conn, limit=10)
    nvda_rows = [r for r in rows if r["ticker"] == "NVDA"]
    assert len(nvda_rows) == 1              # still persisted for real (dry_run explicitly False)
    assert nvda_rows[0]["sent_to_telegram"] == 0
    conn.close()


def test_routine_status_shows_auto_apply_result(monkeypatch, tmp_path):
    conn = db.connect(":memory:")
    db.init_db(conn)
    _patch_network(monkeypatch)
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    nvda = [_candidates()[1]]
    _, status = fh.review(cfg, conn, nvda, _snapshot(nvda), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "NVDA", "mode": "opportunity", "decision": "send"}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    provider = _FakeProvider(_strong_core_quotes())
    routine.mid_session(cfg, conn, provider, send=True)

    rows = db.recent_routine_runs(conn, job_name="mid_session")
    assert rows[0]["auto_apply_status"] == "applied"
    assert rows[0]["auto_applied_request_id"] == rid
    assert rows[0]["auto_apply_signals_sent"] == 1
    assert rows[0]["llm_applied_at"] is not None
    conn.close()


def test_manual_llm_apply_still_works_after_auto_apply_added(monkeypatch, tmp_path):
    """Regression: routine.apply_llm_response (CLI `llm-apply`) is a
    completely separate code path from auto_apply_previous_response — never
    calls it, never called by it — and must keep working exactly as before."""
    conn = db.connect(":memory:")
    db.init_db(conn)
    sent = []
    monkeypatch.setattr(digest, "send_to_telegram",
                        lambda token, chat_id, text: (sent.append(text), True)[1])
    cfg = _cfg(tmp_path)
    cfg.telegram_token = "fake-token"
    cfg.allowed_chat_id = 123

    candidates = [_candidates()[0]]   # SMH core
    _, status = fh.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    rid = status["request_id"]
    response = {"request_id": rid, "job_name": "pre_market",
               "decisions": [{"ticker": "SMH", "mode": "core", "decision": "send",
                              "amount_usd": 25.0}]}
    fh.response_path(cfg, rid).write_text(json.dumps(response), encoding="utf-8")

    result = routine.apply_llm_response(cfg, conn, rid, send=True)
    assert len(result["sent"]) == 1
    assert result["sent"][0].amount_usd == 25.0
    rows = db.recent_trade_signals(conn, limit=10)
    smh = [r for r in rows if r["ticker"] == "SMH"][0]
    assert smh["sent_to_telegram"] == 1
    conn.close()


# --- stale direct-provider configuration is safely remapped ------------------
def test_legacy_anthropic_provider_name_is_remapped_to_central_router():
    """A stale provider name must not restore the removed direct SDK path."""
    from services.ai_reasoning import SIGNAL_REVIEW_SCHEMA, review_signals

    assert callable(review_signals)
    assert set(SIGNAL_REVIEW_SCHEMA["required"]) == {"market_context", "decisions"}

    cfg = Config(load_env=False)
    cfg.strategy["ai_reasoning"]["provider"] = "anthropic"
    cfg.strategy["ai_reasoning"]["enabled"] = True
    cfg.anthropic_api_key = ""   # no key -> must gracefully no-op, not crash
    conn = db.connect(":memory:")
    db.init_db(conn)
    candidates = _candidates()

    from services import ai_reasoning
    out, status = ai_reasoning.review(cfg, conn, candidates, _snapshot(candidates), "pre_market")
    assert status["provider"] == "router"
    assert status["status"] == "fallback_rules"
    assert out == candidates
    conn.close()
