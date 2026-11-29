"""Dated sources reach CORE decisions without turning news into financial facts."""
import copy
import json
from datetime import timedelta
from types import SimpleNamespace

import pytest

from services import core_data_freshness as fresh, core_ig_qs, core_intelligence as ci
from services import core_ig_qs_research as research, db, event_calendar, event_monitor, sec_filings
from test_core_intelligence import NOW, cfg, inputs


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_db(c)
    ci.ensure_schema(c)
    fresh.ensure_schema(c)
    yield c
    c.close()


def save_event(conn, *, ticker="AVGO", headline="Broadcom cuts revenue guidance",
               source_tier="trusted", published=None, created=None, kind="news", event_type="guidance"):
    point = (published or NOW).isoformat()
    event = {"ticker": ticker, "event_kind": kind, "event_type": event_type,
        "severity": "medium", "headline": headline, "url": "https://example.com/" + headline,
        "source": "Reuters", "occurred_at": point, "modes_json": '["core"]',
        "payload_json": json.dumps({"source_tier": source_tier, "relevance": 3,
                                    "sentiment": "negative"}),
        "fingerprint": ci.digest([ticker, headline, point]), "gate_status": "suppressed"}
    ident, _ = db.save_market_event(conn, event)
    conn.execute("UPDATE market_events SET created_at=? WHERE id=?", ((created or NOW).isoformat(), ident))
    conn.commit()
    return ident


def test_authoritative_universe_is_first_even_for_zero_holdings(conn, monkeypatch):
    from services import overnight_events
    policy = cfg()
    policy.strategy["event_monitor"]["priority_universe_limit"] = 120
    monkeypatch.setattr(overnight_events, "opening_priority_tickers", lambda *a: ["OTHER"])
    expected = list(core_ig_qs.validate(policy))
    assert event_monitor.priority_universe(policy, conn)[:22] == expected
    assert {"IVV", "MU", "ANET", "GLDM", "RSST"}.issubset(event_monitor.priority_universe(policy, conn))


def test_negative_event_is_routed_even_when_buy_wakeup_is_suppressed(conn):
    ident = save_event(conn)
    r = ci.attach_material_evidence(conn, "AVGO", {}, now=NOW)
    assert r["material_events"][0]["event_id"] == ident
    assert r["material_events"][0]["evidence_status"] == "REVIEW_HINT_NOT_FINANCIAL_FACT"
    assert "guidance" not in [e["metric"] for e in r["material_evidence"]]
    assert ci.material_fingerprint(r) != ci.material_fingerprint({})


@pytest.mark.parametrize("changes", [
    {"headline": "Penguin Solutions reports strong earnings"},
    {"source_tier": "social"},
    {"published": NOW + timedelta(hours=1)},
    {"created": NOW + timedelta(hours=1)},
    {"kind": "market"},
    {"headline": "Broadcom earnings preview: what to expect"},
    {"event_type": "insider_sell"},
])
def test_ambiguous_future_nonmaterial_and_unverified_events_cannot_change_research(conn, changes):
    save_event(conn, **changes)
    assert not fresh.attach(conn, "AVGO", {}, now=NOW).get("material_events")


def test_clocks_calendar_and_prices_do_not_cause_repeated_model_calls(conn):
    save_event(conn)
    a = ci.attach_material_evidence(conn, "AVGO", {}, now=NOW)
    ci.record_attempt(conn, "AVGO", ci.material_fingerprint(a), {"status": "WATCH"})
    db.set_setting(conn, "calendar_checked:AVGO", NOW.isoformat())
    b = ci.attach_material_evidence(conn, "AVGO", a, now=NOW + timedelta(hours=1))
    assert ci.material_fingerprint(a) == ci.material_fingerprint(b)
    assert not ci.research_due(conn, "AVGO", b, now=NOW + timedelta(hours=1))[0]
    c = fresh.attach(conn, "AVGO", a, now=NOW + timedelta(days=91))
    assert c["material_events"] == a["material_events"]


def test_card_reload_keeps_the_assessed_fingerprint_when_provenance_is_missing(conn, monkeypatch):
    from services import sec_companyfacts
    facts = {"filed_at": "2026-10-01", "period_end": "2026-06-30", "period_kind": "quarter",
             "revenue": 100, "cash": 10, "debt": 5, "capex": None,
             "metric_sources": {"revenue": {"unit": "USD", "end": "2026-06-30"}, "capex": None}}
    collected = copy.deepcopy(facts)
    collected["metric_sources"].pop("capex")
    record = ci.attach_material_evidence(conn, "ETN", {"company_facts": collected}, now=NOW)
    fingerprint = ci.material_fingerprint(record)
    ci.record_attempt(conn, "ETN", fingerprint, {"status": "READY"})
    conn.execute("INSERT INTO core_investment_cards(ticker,created_at,policy_version,material_fingerprint,fingerprint,review_level,card_json) VALUES(?,?,?,?,?,?,?)",
        ("ETN", NOW.isoformat(), ci.POLICY_VERSION, fingerprint, "fixture-card", "VALUATION_UPDATE",
         json.dumps({"research_record": record, "material_fingerprint": fingerprint})))
    conn.commit()
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *a: {"ETN": facts})
    loaded = ci.stored_records(conn, ci.latest_cards(conn, as_of=NOW.isoformat()), now=NOW)["ETN"]
    assert loaded["company_facts"]["capex"] is None
    assert ci.material_fingerprint(loaded) == fingerprint
    assert not ci.research_due(conn, "ETN", loaded, now=NOW)[0]
    facts["metric_sources"]["capex"] = {"unit": "USD", "end": "2026-06-30"}
    changed = ci.stored_records(conn, ci.latest_cards(conn, as_of=NOW.isoformat()), now=NOW)["ETN"]
    assert ci.material_fingerprint(changed) != fingerprint


def publication(conn, *, checked=NOW, status="OK"):
    data = {"filings": [{"form": "10-Q", "filed_at": "2026-10-14", "accession": "new-q",
        "url": "https://www.sec.gov/Archives/edgar/data/1/new/q.htm"}]}
    conn.execute("INSERT OR REPLACE INTO core_publication_checks VALUES(?,?,?,?,?,?)",
                 ("AVGO", checked.isoformat(), checked.isoformat(), status, json.dumps(data), None))
    conn.commit()
    return data


def test_new_primary_publication_blocks_old_assessment_without_another_agent_call(conn):
    publication(conn)
    r = ci.attach_material_evidence(conn, "AVGO", {"company_facts": {"filed_at": "2026-09-10"}}, now=NOW)
    assert r["unreviewed_publications"]
    due, _, reason = ci.research_due(conn, "AVGO", r, now=NOW)
    assert not due and reason == "NEW_PRIMARY_PUBLICATION_REQUIRES_EXTRACTION"
    assessment = {"material_fingerprint": ci.material_fingerprint(r), "assessment_as_of": NOW.isoformat(),
        "financial_status": "VERIFIED", "thesis_status": "THESIS_INTACT"}
    card = ci.build_card(cfg(), "AVGO", r, assessment, now=NOW)
    assert "new_primary_publication_requires_extraction" in card["critical_gaps"]


def test_extracted_document_and_exhibit_share_accession_and_clear_pending(conn):
    data = publication(conn)
    r = {"company_facts": {"filed_at": "2026-09-10"}, "official_filing_seeds": [
        {"url": data["filings"][0]["url"].replace("q.htm", "ex99.htm")} ]}
    assert fresh.attach(conn, "AVGO", r, now=NOW)["unreviewed_publications"]  # URL alone is not extraction.
    r["primary_reconciliation"] = {"url": data["filings"][0]["url"].replace("q.htm", "ex99.htm")}
    assert not fresh.attach(conn, "AVGO", r, now=NOW)["unreviewed_publications"]


def test_stale_primary_cannot_reintroduce_old_period_into_current_facts():
    old = {"period_end": "2026-06-30", "facts": [{"metric": "debt", "value": 2}]}
    r = {"company_facts": {"period_end": "2026-09-30", "debt": 100}, "primary_reconciliation": old}
    original = copy.deepcopy(r)
    updated = ci.apply_primary(r, old)
    assert updated["company_facts"]["debt"] == 100
    assert "primary_reconciliation" not in updated
    assert r == original


def test_source_refresh_retains_material_review_hints_without_rewriting_old_record():
    event = {"type": "filing", "event_key": "filing:new-report", "url": "https://www.sec.gov/new"}
    previous = {"AVGO": {"material_events": [event]}}
    merged = ci.merge_source_refresh(previous, {"records": {"AVGO": {"company_facts": {"debt": 5}}}})
    assert merged["AVGO"]["material_events"] == [event]
    assert previous == {"AVGO": {"material_events": [event]}}


def test_newer_observation_cannot_leak_into_historical_replay(conn):
    publication(conn, checked=NOW + timedelta(hours=1))
    assert "unreviewed_publications" not in fresh.attach(conn, "AVGO", {}, now=NOW)


def test_calendar_reports_staleness_not_no_earnings_and_fund_applicability(conn):
    db.set_setting(conn, "calendar_checked:AVGO", (NOW - timedelta(days=8)).isoformat())
    db.set_setting(conn, "calendar_ok:AVGO", "1")
    assert fresh.attach(conn, "AVGO", {}, now=NOW)["data_freshness"]["calendar"]["status"] == "STALE"
    assert fresh.attach(conn, "WMB", {}, now=NOW)["data_freshness"]["calendar"]["status"] == "UNAVAILABLE"
    assert fresh.attach(conn, "WMB", {}, now=NOW)["data_freshness"]["calendar"]["earnings_date_status"] == "DATE_UNAVAILABLE"
    assert fresh.attach(conn, "IVV", {}, now=NOW)["data_freshness"]["calendar"]["earnings_applicability"] == "NOT_APPLICABLE"


def test_zero_news_receipt_is_not_claimed_as_no_news_and_does_not_invalidate_research(conn):
    original = ci.material_fingerprint({})
    fresh.record_news_check(cfg(), conn, ["IVV", "OTHER"], {"alpaca": {"items": 0}}, now=NOW)
    r = fresh.attach(conn, "IVV", {}, now=NOW)
    assert r["data_freshness"]["news"]["status"] == "LOOKUP_REQUESTED"
    assert "not proof" in r["data_freshness"]["news"]["limitation"]
    assert ci.material_fingerprint(r) == original
    assert not db.get_setting(conn, "core_news_lookup:OTHER")


def test_publication_checks_cover_all_company_issuers_and_cache_without_models(conn, monkeypatch):
    calls = []
    def get(email, ticker, forms, **kw):
        calls.append(ticker)
        return [sec_filings.SecFiling(ticker, "0000000001", ticker, "10-Q", "123", "2026-09-10", "", "q.htm")]
    monkeypatch.setattr(sec_filings, "recent_company_filings", get)
    monkeypatch.setattr(event_calendar, "refresh", lambda *a, **kw: {"status": "cached", "checked": 0})
    r = fresh.refresh(cfg(), conn, now=NOW)
    assert len(calls) == 12 and r["targets"] == 22 and r["llm_calls"] == 0
    assert r["document_downloads"] == 0
    fresh.refresh(cfg(), conn, now=NOW + timedelta(hours=1))
    assert len(calls) == 12
    fresh.refresh(cfg(), conn, now=NOW + timedelta(days=1, minutes=1))
    assert len(calls) == 24


@pytest.mark.parametrize("text,material", [
    ("The board appointed a new director to its compensation committee.", False),
    ("The issuer completed a public offering and convertible notes financing.", True),
])
def test_event_filing_is_triaged_without_models_and_cached_by_accession(conn, monkeypatch, text, material):
    downloads = []
    def get(email, ticker, forms, **kw):
        return [sec_filings.SecFiling(ticker, "0000000001", ticker, "8-K", "new-event", "2026-10-14", "", "event.htm")]
    def excerpt(*a, **kw):
        downloads.append(1)
        return text
    monkeypatch.setattr(sec_filings, "recent_company_filings", get)
    monkeypatch.setattr(sec_filings, "filing_excerpt", excerpt)
    monkeypatch.setattr(event_calendar, "refresh", lambda *a, **kw: {"status": "cached"})
    r = fresh.refresh(cfg(), conn, now=NOW)
    assert r["llm_calls"] == 0 and len(downloads) == 12
    record = fresh.attach(conn, "AVGO", {"company_facts": {"filed_at": "2026-09-10"}}, now=NOW)
    assert bool(record.get("material_events")) is material
    fresh.refresh(cfg(), conn, now=NOW + timedelta(days=1, minutes=1))
    assert len(downloads) == 12  # Metadata rechecked, unchanged document not downloaded again.


def test_failure_retains_original_data_date_and_retries_are_bounded(conn, monkeypatch):
    publication(conn)
    def fail(*a, **kw):
        raise TimeoutError("not logged")
    monkeypatch.setattr(sec_filings, "recent_company_filings", fail)
    monkeypatch.setattr(event_calendar, "refresh", lambda *a, **kw: {"status": "cached"})
    r = fresh.refresh(cfg(), conn, now=NOW + timedelta(days=2))
    row = conn.execute("SELECT * FROM core_publication_checks WHERE ticker='AVGO'").fetchone()
    assert row["last_success_at"] == NOW.isoformat() and row["status"] == "UNAVAILABLE"
    assert json.loads(row["payload_json"])["filings"]
    assert r["status"] == "PARTIAL"


def test_material_events_reach_the_actual_agent_payload_not_just_card(conn):
    captured = []
    class Capture(Exception):
        pass
    class Runner:
        def run(self, **kwargs):
            captured.append(kwargs["payload"])
            raise Capture()
    save_event(conn)
    with pytest.raises(Capture):
        research.assess_for_accumulation(cfg(), conn, "AVGO", {}, {"price": 100}, runner=Runner())
    p = captured[0]
    assert p["source_record"]["material_events"]
    assert "not verified financial facts" in p["event_context_contract"]
    assert p["source_record"]["data_freshness"]["version"] == fresh.VERSION


def test_latest_filing_metadata_does_not_manufacture_a_missing_facts_gap(conn, monkeypatch):
    from services import sec_companyfacts
    facts = {"filed_at": NOW.date().isoformat(), "period_end": "2026-06-30",
             "period_kind": "quarter", "revenue": 1000, "debt": 100, "cash": 200}
    monkeypatch.setattr(sec_companyfacts, "context_for", lambda *a: {"ETN": facts})
    monkeypatch.setattr(sec_filings, "contact_is_configured", lambda *a: True)
    monkeypatch.setattr(research, "_official_filing_seeds", lambda *a, **kw: ([
        {"url": "https://www.sec.gov/Archives/edgar/data/1/latest/q.htm", "filed_at": NOW.date().isoformat()}], None))
    r = research.collect(cfg(), conn, ["ETN"], refresh_sec=False, include_news=False, now=NOW)["records"]["ETN"]
    assert r["company_facts_status"] == "CURRENT"
    assert "latest_filing_requires_metric_extraction" not in r["open_gaps"]
    assert "company_facts_fallback_status" not in r


@pytest.mark.parametrize("year,quarter,expected", [(2026, 3, "2026Q4"), (2026, 4, "2027Q1")])
def test_guidance_period_is_next_quarter_not_reported_quarter(year, quarter, expected):
    page = f'''<html><title>{year} Q{quarter} Quarterly Results</title>
        <a href="/release.pdf">Earnings Release</a><table>
        <tr><td>Net Revenue</td><td>46.72</td><td>44.6-45.8</td><td>52.3-54.3</td></tr>
        <tr><td>Gross Margin</td><td>66.4%</td><td>65-67</td><td>65-67</td></tr>
        <tr><td>Operating Margin</td><td>58.7%</td><td>56-58</td><td>56.5-58.5</td></tr></table></html>'''
    r = research.parse_tsm_quarterly_results(page, year=year, quarter=quarter,
        url=f"https://investor.tsmc.com/english/quarterly-results/{year}/q{quarter}")
    assert r["quarter"] == f"{year}Q{quarter}"
    assert r["guidance_period"] == expected
