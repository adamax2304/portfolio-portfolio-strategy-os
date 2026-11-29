import json
import sqlite3
from datetime import datetime, timezone
from types import SimpleNamespace

from services import db, emerging_funnel_experiment as experiment
from services import emerging_limit_shadow


AS_OF = "2026-10-09T19:00:00+00:00"
RUN_END = "2026-10-09T19:02:00+00:00"


def _source(ticker, rank, issuer=None):
    return {"ticker": ticker, "priority": 100 - rank,
            "issuer_id": issuer or ticker, "exchange": "NASDAQ",
            "security_type": "equity", "triggers": []}


def _snapshot(sources, processed=(), slots=2):
    return emerging_limit_shadow.snapshot(
        as_of=AS_OF, observed_at="2026-10-09T19:01:00+00:00",
        roster=sources, processed=list(processed),
        control={"source_slots": slots, "research_slots": 2,
                 "semantic_slots": 2, "web_slots": 1},
    )


def _processed(ticker, cap, reason="eligible"):
    return {"ticker": ticker, "decision": "DROP" if reason != "eligible" else "WATCH",
            "reason": reason, "semantic_status": "BUSINESS_CHANGE_UNCONFIRMED",
            "candidate_pack": {"eligibility": {"reason": reason},
                               "quote": {"market_cap": cap,
                                         "metadata_source": "yfinance_quote_summary",
                                         "metadata_as_of": AS_OF}}}


def _cached(cap, at=AS_OF):
    return {"state": "RESOLVED", "market_cap": cap,
            "source": "yfinance_quote_summary", "market_cap_as_of": at,
            "lookup_cost_usd": 0.0}


def test_same_snapshot_dedupes_issuer_and_fills_from_lower_rank(monkeypatch):
    monkeypatch.setitem(emerging_limit_shadow.ELIGIBILITY_FIRST, "eligible_slots", 2)
    sources = [_source("A", 1, "issuer-x"), _source("A.B", 2, "issuer-x"),
               _source("B", 3), _source("C", 4), _source("D", 5)]
    snapshot = _snapshot(sources, [_processed("A", 30_000_000_000,
                                             "market-cap band")], slots=1)
    cached = {"B": _cached(1_000_000_000), "C": _cached(2_000_000_000),
              "D": _cached(3_000_000_000)}
    result = experiment.compare(snapshot, cached=cached,
                                cap_min=150_000_000, cap_max=15_000_000_000)
    assert result == experiment.compare(snapshot, cached=cached,
                                        cap_min=150_000_000, cap_max=15_000_000_000)
    assert result["source_fingerprint"] == snapshot["ranked_source_fingerprint"]
    assert result["eligibility_first_symbols"] == ["B", "C"]
    assert result["duplicate_issuers"][0]["ticker"] == "A.B"
    assert result["market_cap_resolutions"][0]["state"] == "OUTSIDE_MARKET_CAP_BAND"
    assert all(item["research_status"] == "RESEARCH_INCOMPLETE"
               for item in result["incremental_candidates"])
    assert all(item["eit_intake_decision"] is None
               for item in result["incremental_candidates"])


def test_missing_market_cap_is_unresolved_not_quality_rejected():
    snapshot = _snapshot([_source("A", 1), _source("B", 2)], slots=1)
    result = experiment.compare(snapshot, cached={}, cap_min=150_000_000,
                                cap_max=15_000_000_000)
    assert result["eligibility_first_symbols"] == []
    assert {row["state"] for row in result["market_cap_resolutions"]} == {
        "DATA_UNRESOLVED"}
    assert result["variants"]["EXPANDED"]["eligibility_unresolved"] == 2
    assert result["variants"]["EXPANDED"]["validated_watch_incremental"] is None
    assert result["status"] == "ROUTING_ONLY_PARTIAL_COVERAGE"
    assert result["routing_coverage"]["unresolved_needed_for_comparison"] == 2


def test_post_cutoff_production_market_cap_is_not_used_by_shadow():
    snapshot = _snapshot([_source("A", 1)], [
        {**_processed("A", 1_000_000_000),
         "candidate_pack": {"quote": {
             "market_cap": 1_000_000_000,
             "metadata_source": "yfinance_quote_summary",
             "metadata_as_of": "2026-10-09T20:00:00+00:00"}}}], slots=1)
    result = experiment.compare(snapshot, cached={}, cap_min=150_000_000,
                                cap_max=15_000_000_000)
    assert result["market_cap_resolutions"][0]["state"] == "DATA_UNRESOLVED"
    assert result["variants"]["CONTROL"]["eligible_issuers"] == 0


def test_common_run_completion_cutoff_accepts_in_run_metadata_only():
    in_run = _snapshot([_source("A", 1)], [
        {**_processed("A", 1_000_000_000),
         "candidate_pack": {"quote": {
             "market_cap": 1_000_000_000,
             "metadata_source": "yfinance_quote_summary",
             "metadata_as_of": "2026-10-09T19:01:00+00:00"}}}], slots=1)
    after_run = _snapshot([_source("B", 1)], [
        {**_processed("B", 1_000_000_000),
         "candidate_pack": {"quote": {
             "market_cap": 1_000_000_000,
             "metadata_source": "yfinance_quote_summary",
             "metadata_as_of": "2026-10-09T19:03:00+00:00"}}}], slots=1)
    cutoff = datetime.fromisoformat(RUN_END)
    accepted = experiment.compare(in_run, cached={}, cap_min=150_000_000,
        cap_max=15_000_000_000, evidence_cutoff=cutoff)
    rejected = experiment.compare(after_run, cached={}, cap_min=150_000_000,
        cap_max=15_000_000_000, evidence_cutoff=cutoff)
    assert accepted["variants"]["CONTROL"]["eligible_issuers"] == 1
    assert rejected["variants"]["CONTROL"]["eligible_issuers"] == 0


def test_missing_issuer_identity_cannot_fill_eligibility_first():
    source = _source("A", 1)
    source["issuer_id"] = None
    source["canonical_id"] = None
    snapshot = _snapshot([source], slots=1)
    result = experiment.compare(snapshot, cached={"A": _cached(1_000_000_000)},
                                cap_min=150_000_000, cap_max=15_000_000_000)
    assert result["market_cap_resolutions"][0]["state"] == "IDENTITY_UNRESOLVED"
    assert result["eligibility_first_symbols"] == []


class CacheProvider:
    def __init__(self, payload=None, error=None):
        self.payload = payload
        self.error = error
        self.calls = 0

    def _from_cache(self, ticker):
        self.calls += 1
        if self.error:
            raise self.error
        return self.payload


def test_cache_provenance_freshness_and_future_data():
    provider = CacheProvider({"market_cap": 1_000_000_000,
                             "metadata_source": "yfinance_quote_summary",
                             "metadata_as_of": "2026-10-09T18:00:00+00:00",
                             "fetched_at": "2026-10-09T18:00:00+00:00"})
    cutoff = datetime.fromisoformat(AS_OF)
    assert experiment.cached_market_cap(provider, "B", cutoff=cutoff,
                                        max_age_hours=12)["state"] == "RESOLVED"
    provider.payload["metadata_as_of"] = "2026-10-09T20:00:00+00:00"
    assert experiment.cached_market_cap(provider, "B", cutoff=cutoff,
                                        max_age_hours=12)["state"] == "DATA_UNRESOLVED"
    provider.payload["metadata_as_of"] = "2026-10-08T05:00:00+00:00"
    assert experiment.cached_market_cap(provider, "B", cutoff=cutoff,
                                        max_age_hours=12)["state"] == "DATA_UNRESOLVED"
    provider.payload["metadata_as_of"] = "2026-10-09T18:00:00+00:00"
    provider.payload["metadata_source"] = ""
    assert experiment.cached_market_cap(provider, "B", cutoff=cutoff,
                                        max_age_hours=12)["state"] == "DATA_UNRESOLVED"
    assert provider.calls == 4


def test_cache_failure_is_operational_not_market_or_strategy():
    provider = CacheProvider(error=RuntimeError("429 rate limit"))
    result = experiment.cached_market_cap(
        provider, "B", cutoff=datetime.fromisoformat(AS_OF), max_age_hours=12)
    assert result == {"state": "API_FAILURE", "error": "RuntimeError"}


def test_preflight_has_explicit_zero_budget_and_hard_call_limit(monkeypatch):
    cfg = SimpleNamespace(emerging_discovery_cfg={
        "funnel_experiment": {"incremental_market_data_calls": 2,
                              "approved_external_calls": False},
        "full_candidate_limit": 1, "full_source_oversample_factor": 1,
        "semantic_candidate_limit_full": 1, "web_top_n": 1})
    provider = CacheProvider()
    assert experiment.preflight(cfg, None, provider) == {
        "status": "CACHE_ONLY", "market_data_calls": 0}
    assert provider.calls == 0

    cfg.emerging_discovery_cfg["funnel_experiment"]["approved_external_calls"] = True
    sources = [_source("A", 1), _source("B", 2), _source("C", 3), _source("D", 4)]
    monkeypatch.setattr("services.emerging_discovery._candidate_sources",
                        lambda *a, **kw: (sources[:1], {"capacity_roster": sources}))

    class NetworkProvider(CacheProvider):
        def get_quote(self, ticker, **kwargs):
            self.network_calls.append(ticker)
            return SimpleNamespace(market_cap=1_000_000_000,
                                   metadata_source="yfinance_quote_summary",
                                   metadata_as_of=datetime.now(timezone.utc).isoformat(),
                                   market_as_of=AS_OF)

    network = NetworkProvider()
    network.network_calls = []
    receipt = experiment.preflight(cfg, None, network)
    assert receipt["market_data_calls"] == 2
    assert network.network_calls == ["B", "C"]
    assert receipt["status"] == "BUDGET_EXHAUSTED"

    class RateLimited(NetworkProvider):
        def get_quote(self, ticker, **kwargs):
            self.network_calls.append(ticker)
            raise RuntimeError("429 rate limit")

    cfg.emerging_discovery_cfg["funnel_experiment"]["incremental_market_data_calls"] = 4
    limited = RateLimited()
    limited.network_calls = []
    stopped = experiment.preflight(cfg, None, limited)
    assert stopped["status"] == "RATE_LIMITED"
    assert stopped["market_data_calls"] == 1
    assert limited.network_calls == ["B"]


def test_record_is_idempotent_and_does_not_mutate_production_tables():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    run_id = db.save_emerging_discovery_run(conn, {
        "stage": "full", "as_of": AS_OF, "completed_at": RUN_END,
        "status": "ok", "fingerprint": "test-abc",
    })
    snapshot = _snapshot([_source("A", 1), _source("B", 2)], slots=1)
    cfg = SimpleNamespace(emerging_discovery_cfg={"market_cap_min": 150_000_000,
        "market_cap_max": 15_000_000_000, "funnel_experiment": {}},
        emerging_inflection_trading_cfg={"eit_capital_enabled": False})
    result = {"run_id": run_id, "cost_usd": 0.01, "agent_calls": 1,
              "web_calls": 0, "stats": {"limit_shadow": snapshot}}
    tracked = ("emerging_candidates", "eit_candidates", "eit_positions",
               "quality_evaluation_cases", "quality_case_dispositions",
               "core_ig_qs_transactions")
    existing = {table for table, in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    tracked = tuple(t for t in tracked if t in existing)
    before = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tracked}
    def deny_protected_writes(action, table, *args):
        if action in {sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE}:
            if table.startswith(("core_", "eit_", "quality_")) or table in {
                    "emerging_candidates", "holdings", "transactions"}:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    conn.set_authorizer(deny_protected_writes)
    first = experiment.record(cfg, conn, CacheProvider(), result)
    second = experiment.record(cfg, conn, CacheProvider(), result)
    assert first == second
    assert conn.execute("SELECT COUNT(*) FROM ebd_funnel_experiment_runs").fetchone()[0] == 1
    assert before == {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
                      for t in tracked}
    assert first["budgets"]["incremental_spend_usd"] == 0
    assert first["comparison_mode"] == "ROUTING_ONLY_COMPARISON"
    assert first["status"] == "ROUTING_ONLY_PARTIAL_COVERAGE"
    assert first["market_cap_resolutions"][0]["state"] == "CAPACITY_NOT_REACHED"
    assert json.loads(conn.execute(
        "SELECT snapshot_json FROM ebd_funnel_experiment_runs").fetchone()[0]) == snapshot
    conn.close()


def test_direct_receipts_do_not_count_as_natural_nightly_runs():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    cfg = SimpleNamespace(
        emerging_discovery_cfg={"market_cap_min": 150_000_000,
                                "market_cap_max": 15_000_000_000,
                                "funnel_experiment": {},
                                "schedules": {"timezone": "America/New_York",
                                              "nightly_full": {"time": "19:10"}}},
        emerging_inflection_trading_cfg={"eit_capital_enabled": False},
        quality_oversight_cfg={"enabled": True,
                               "modes": {"emerging": {}},
                               "schedules": {"emerging": {"enabled": True}}})
    for source in ("DIRECT", "SCHEDULED"):
        run_id = db.save_emerging_discovery_run(conn, {
            "stage": "full", "as_of": AS_OF, "completed_at": RUN_END,
            "status": "ok",
            "fingerprint": f"test-{source}"})
        receipt = experiment.record(
            cfg, conn, CacheProvider(), {"run_id": run_id,
                "stats": {"limit_shadow": _snapshot([], slots=60)}},
            invocation_source=source)
        assert receipt["status"] == "ROUTING_ONLY_COMPARABLE"
    observed = experiment.status(cfg, conn)
    assert observed["scheduled_receipts"] == 2
    assert observed["completed_comparable_runs"] == 1
    assert observed["completed_natural_routing_observations"] == 1
    assert observed["completed_full_research_runs"] == 0
    assert observed["experiment_mode"] == "ROUTING_ONLY"
    assert observed["quality_auditor"]["raw_unresolved"] == 0
    assert observed["quality_auditor"]["actionable_pending"] == 0
    conn.close()


def test_future_source_snapshot_cannot_be_recorded():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    run_id = db.save_emerging_discovery_run(conn, {
        "stage": "full", "as_of": AS_OF, "status": "ok",
        "fingerprint": "future-source-test"})
    snapshot = _snapshot([], slots=60)
    snapshot["as_of"] = "2099-01-01T00:00:00+00:00"
    cfg = SimpleNamespace(emerging_discovery_cfg={"funnel_experiment": {}})
    result = experiment.record(cfg, conn, CacheProvider(), {
        "run_id": run_id, "stats": {"limit_shadow": snapshot}})
    assert result["status"] == "NOT_PROSPECTIVE"
    assert conn.execute("SELECT COUNT(*) FROM ebd_funnel_experiment_runs").fetchone()[0] == 0
    conn.close()


def test_shadow_failure_receipt_is_separate_from_ebd_run():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    run_id = db.save_emerging_discovery_run(conn, {
        "stage": "full", "as_of": AS_OF, "status": "ok", "fingerprint": "test-abc-error",
    })
    receipt = {"run_id": run_id, "stats": {"limit_shadow": _snapshot(
        [_source("A", 1)], slots=1)}}
    experiment.record_failure(conn, receipt, RuntimeError("cache unavailable"))
    assert conn.execute("SELECT status FROM ebd_funnel_experiment_runs").fetchone()[0] == "ERROR"
    assert conn.execute("SELECT status FROM emerging_discovery_runs WHERE id=?",
                        (run_id,)).fetchone()[0] == "ok"
    conn.close()


def test_zero_candidate_full_run_still_has_experiment_receipt():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    run_id = db.save_emerging_discovery_run(conn, {
        "stage": "full", "as_of": AS_OF, "status": "no_candidates",
        "fingerprint": "test-empty-abc", "completed_at": RUN_END,
    })
    cfg = SimpleNamespace(emerging_discovery_cfg={
        "market_cap_min": 150_000_000, "market_cap_max": 15_000_000_000,
        "funnel_experiment": {}})
    result = experiment.record(cfg, conn, CacheProvider(), {
        "run_id": run_id, "stats": {"limit_shadow": _snapshot([], slots=60)}})
    assert result["variants"]["ELIGIBILITY_FIRST"]["pool_considered"] == 0
    assert conn.execute("SELECT COUNT(*) FROM ebd_funnel_experiment_runs").fetchone()[0] == 1
    conn.close()


def test_record_uses_local_agent_clock_but_utc_web_clock():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    run_id = db.save_emerging_discovery_run(conn, {
        "stage": "full", "as_of": AS_OF, "created_at": AS_OF,
        "completed_at": AS_OF, "status": "ok", "fingerprint": "test-clocks",
    })
    local_at = datetime.fromisoformat(AS_OF).astimezone().replace(
        tzinfo=None).isoformat(timespec="seconds")
    conn.execute("""INSERT INTO llm_usage_logs
                 (created_at,job_name,agent_name,model,status,prompt_tokens,
                  completion_tokens,retry_index) VALUES (?,?,?,?,?,?,?,?)""",
                 (local_at, "emerging_discovery_full", "test", "test", "ok", 123, 45, 1))
    conn.execute("""INSERT INTO web_research_requests
                 (request_id,created_at,requester,mode,ticker,question,reason,
                  priority,as_of,status,search_calls,fetch_calls,fingerprint)
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                 ("web-1", AS_OF, "test", "EMERGING_DISCOVERY", "A", "q", "gap",
                  "NORMAL", AS_OF, "ok", 2, 3, "web-clock"))
    conn.commit()
    cfg = SimpleNamespace(emerging_discovery_cfg={
        "market_cap_min": 150_000_000, "market_cap_max": 15_000_000_000,
        "funnel_experiment": {}})
    result = experiment.record(cfg, conn, CacheProvider(), {
        "run_id": run_id, "stats": {"limit_shadow": _snapshot([], slots=60)}})
    assert result["control_llm_usage"] == {
        "attempts": 1, "input_tokens": 123, "output_tokens": 45,
        "retries": 1, "failed_attempts": 0}
    assert result["control_web_usage"]["requests"] == 1
    assert result["control_web_usage"]["search_calls"] == 2
    assert result["control_web_usage"]["fetch_calls"] == 3
    conn.close()


def test_existing_nightly_scheduler_writes_shadow_receipt_without_paid_calls(
        monkeypatch, tmp_path):
    from services import scheduler, emerging_discovery

    database = tmp_path / "portfolio.db"
    cfg = SimpleNamespace(
        db_path=database, alpha_vantage_key="", cache_ttl_hours=12,
        emerging_discovery_cfg={"market_cap_min": 150_000_000,
                                "market_cap_max": 15_000_000_000,
                                "funnel_experiment": {
                                    "incremental_market_data_calls": 0,
                                    "approved_external_calls": False},
                                "send_telegram": False},
        is_telegram_ready=lambda: False,
    )
    monkeypatch.setattr(scheduler, "PriceProvider", lambda *a, **kw: CacheProvider())
    def fake_run(config, conn, **kwargs):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        run_id = db.save_emerging_discovery_run(conn, {
            "stage": "full", "as_of": now, "created_at": now,
            "completed_at": now, "status": "ok", "fingerprint": "scheduled-test",
        })
        snapshot = emerging_limit_shadow.snapshot(
            as_of=now, observed_at=now, roster=[_source("A", 1)],
            processed=[], control={"source_slots": 1, "research_slots": 1,
                                   "semantic_slots": 1, "web_slots": 1},
        )
        return {"status": "ok", "run_id": run_id, "candidates": [],
                "outbound": [], "agent_calls": 0, "web_calls": 0,
                "telegram_sends": 0, "cost_usd": 0,
                "stats": {"limit_shadow": snapshot,
                          "universe_scan": {"deterministically_screened": 1}}}
    monkeypatch.setattr(emerging_discovery, "run", fake_run)
    scheduler._safe_emerging_discovery_job(cfg, "full")
    conn = sqlite3.connect(database)
    assert conn.execute("SELECT COUNT(*) FROM emerging_discovery_runs").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM ebd_funnel_experiment_runs").fetchone()[0] == 1
    stored = json.loads(conn.execute(
        "SELECT result_json FROM ebd_funnel_experiment_runs").fetchone()[0])
    assert stored["invocation_source"] == "SCHEDULED"
    assert conn.execute("SELECT COUNT(*) FROM quality_evaluation_cases").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0] == 0
    conn.close()
