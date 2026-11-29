import json
import sqlite3
from types import SimpleNamespace

import pytest

from services import eit_agent_benchmark as benchmark


def _cfg(tmp_path):
    path = tmp_path / "portfolio.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE emerging_candidates (
        candidate_id TEXT, ticker TEXT, candidate_pack_json TEXT,
        discovery_review_json TEXT, theme_review_json TEXT)""")
    conn.commit()
    conn.close()
    return SimpleNamespace(
        db_path=str(path),
        emerging_discovery_cfg={"agent_payload_max_chars": 22000,
                                "agent_evidence_limit": 28},
        openrouter_api_key="",
    )


def _insert(cfg, *, source_stamp="2026-10-11T14:00:00+00:00"):
    pack = {
        "as_of": "2026-10-11T15:00:00+00:00", "ticker": "S",
        "evidence_registry": [{
            "evidence_id": "ev_1", "metric": "revenue_growth", "value": 21,
            "field_state": "AVAILABLE", "source_timestamp": source_stamp,
            "period": "2026-Q2", "source_type": "sec_filing",
        }],
    }
    conn = sqlite3.connect(cfg.db_path)
    conn.execute("INSERT INTO emerging_candidates VALUES (?,?,?,?,?)",
                 ("candidate-1", "S", json.dumps(pack), "{}", "{}"))
    conn.commit()
    conn.close()


def test_future_evidence_is_not_frozen(tmp_path):
    cfg = _cfg(tmp_path)
    _insert(cfg, source_stamp="2026-10-11T16:00:00+00:00")
    result = benchmark.freeze(cfg, tickers=("S",))
    assert result["frozen"] == []
    assert result["skipped"]["S"] == "MISSING_CUTOFF_OR_FUTURE_EVIDENCE"


def test_frozen_pair_is_idempotent_and_keeps_source_unchanged(tmp_path):
    cfg = _cfg(tmp_path)
    _insert(cfg)
    before = sqlite3.connect(cfg.db_path).execute(
        "SELECT candidate_pack_json FROM emerging_candidates").fetchone()[0]
    first = benchmark.freeze(cfg, tickers=("S",))
    second = benchmark.freeze(cfg, tickers=("S",))
    assert first["frozen"] == second["frozen"]
    assert benchmark.status(cfg)["frozen_cases"] == 2
    after = sqlite3.connect(cfg.db_path).execute(
        "SELECT candidate_pack_json FROM emerging_candidates").fetchone()[0]
    assert before == after


def test_new_evidence_packet_creates_new_frozen_case_without_rewriting_old(tmp_path):
    cfg = _cfg(tmp_path)
    _insert(cfg)
    old = benchmark.freeze(cfg, tickers=("S",))
    conn = sqlite3.connect(cfg.db_path)
    pack = json.loads(conn.execute(
        "SELECT candidate_pack_json FROM emerging_candidates").fetchone()[0])
    pack["evidence_registry"].append({
        "evidence_id": "convert", "metric": "post_period_capital_event",
        "value": {"event_type": "CONVERTIBLE_NOTES_ISSUED"},
        "field_state": "AVAILABLE", "source_timestamp": "2026-10-11T14:30:00+00:00",
    })
    conn.execute("UPDATE emerging_candidates SET candidate_pack_json=?",
                 (json.dumps(pack),))
    conn.commit()
    conn.close()
    new = benchmark.freeze(cfg, tickers=("S",))
    assert benchmark.status(cfg)["frozen_cases"] == 4
    assert old["frozen"][0]["case_id"] != new["frozen"][0]["case_id"]
    store = benchmark._open_store(benchmark._store_path(cfg))
    latest = store.execute(
        "SELECT case_id FROM frozen_cases WHERE ticker='S' "
        "AND agent_name='emerging_discovery_analyst' "
        "ORDER BY captured_at DESC, rowid DESC LIMIT 1").fetchone()[0]
    assert latest == new["frozen"][0]["case_id"]
    store.close()


def test_live_eval_requires_key_and_local_cap(tmp_path):
    cfg = _cfg(tmp_path)
    assert benchmark.run(cfg, agent_name="emerging_discovery_analyst",
                         tickers=("S",))["status"] == "NO_API_KEY"
    cfg.openrouter_api_key = "test-only"
    with pytest.raises(ValueError, match="local safety ceiling"):
        benchmark.run(cfg, agent_name="emerging_discovery_analyst",
                      tickers=("S",), max_cost_usd=0.26)
