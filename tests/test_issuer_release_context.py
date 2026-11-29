from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.config import Config
from services import agent_grounding, agent_storage, db, opportunity_web_research as web
from services import opportunity_research


NOW = datetime(2026, 11, 24, 18, tzinfo=timezone.utc)
RELEASE = {
    "source_tier": "official", "url": "https://example.com/press/q3",
    "published_at": "2026-10-28",
    "text": ("Issuer Reports Third Quarter 2026 Results. "
             "Bookings increased 126% year-over-year with systems up 318%. "
             "Issuer expects fourth quarter 2026 sales to be up 46% year-over-year "
             "and in the range of $178 million +/- $7 million."),
}


def test_orders_and_forward_outlook_are_distinct_dated_issuer_facts():
    orders, outlook = web.issuer_release_context("TEST", RELEASE, now=NOW)
    assert (orders["metric"], orders["period"], orders["value"]) == ("orders_growth", "2026Q3", 126)
    assert outlook["metric"] == "guidance"
    assert outlook["period"] == "2026Q4"
    assert outlook["value"]["low"] == 171_000_000
    assert outlook["value"]["high"] == 185_000_000
    assert "not reported revenue" in outlook["metadata"]["metric_definition"]


def test_unverified_or_future_release_cannot_contribute_evidence():
    assert not web.issuer_release_context("TEST", dict(RELEASE, source_tier="trusted_media"), now=NOW)
    assert not web.issuer_release_context("TEST", dict(RELEASE, published_at="2026-12-01"), now=NOW)


def test_upfront_recognition_keeps_quarter_and_cumulative_amounts_separate():
    row, = web.issuer_release_context("TEST", dict(
        RELEASE, url="https://www.sec.gov/Archives/example",
        text=("In the fiscal quarter and three fiscal quarters ended August 2, 2026, "
              "we included upfront license revenue of $3,465 million and "
              "$7,184 million, respectively, within products revenue.")), now=NOW)
    assert (row["metric"], row["period"], row["value"]) == (
        "upfront_license_revenue", "2026-08-02", 3_465_000_000,
    )
    assert "Not proof" in row["metadata"]["metric_definition"]
    assert row["source_type"] == "sec_filing"


def test_visible_text_reads_sec_inline_html_with_xml_declaration():
    raw = '<?xml version="1.0" encoding="UTF-8"?><html><body>Quarterly results</body></html>'
    assert web._visible(raw) == "Quarterly results"


def test_material_accounting_context_survives_the_opportunity_payload_budget():
    rows = [{"evidence_id": f"other-{i}", "metric": "revenue"} for i in range(20)]
    rows.append({"evidence_id": "license", "metric": "upfront_license_revenue",
                 "source_tier": "TIER_1", "field_state": "AVAILABLE",
                 "provenance_status": "VERIFIED",
                 "metadata": {"metric_definition": "Recognized revenue, not cash"}})
    packed = opportunity_research.compact_bundle({"evidence_registry": rows},
                                                  review=True)["evidence_registry"]
    assert len(packed) == 4
    assert packed[0]["evidence_id"] == "license"
    assert packed[0]["metric_definition"] == "Recognized revenue, not cash"


def test_emerging_agent_reserves_bounded_space_for_visible_same_issuer_context():
    with db.connect(":memory:") as conn:
        db.init_db(conn)
        issued = dict(RELEASE, issuer_id="test-issuer",
                      published_at="2026-10-28T20:00:00+00:00")
        rows = web.issuer_release_context("TEST", issued, now=NOW - timedelta(hours=1))
        for row in rows:
            db.save_opportunity_evidence(conn, dict(row, source_tier="TIER_1",
                                                  provenance_status="VERIFIED"))
        payload = {"candidate_pack": {"ticker": "TEST", "issuer_id": "test-issuer",
                                     "as_of": NOW.isoformat()},
                   "evidence_registry": [{"evidence_id": "other", "metric": "revenue"}]}
        agent = "emerging_discovery_analyst"
        updated = agent_storage.with_verified_release_context(conn, agent, "TEST", payload)
        assert {row["metric"] for row in updated["evidence_registry"]} == {
            "orders_growth", "guidance", "revenue",
        }
        assert agent_storage.with_verified_release_context(conn, agent, "TEST", updated) == updated
        for change in ({"as_of": (NOW - timedelta(hours=2)).isoformat()},
                       {"issuer_id": "wrong-issuer"}):
            candidate = dict(payload, candidate_pack={**payload["candidate_pack"], **change})
            assert agent_storage.with_verified_release_context(conn, agent, "TEST", candidate) == candidate


def test_yoy_deceleration_does_not_erase_a_distinct_operating_change():
    verified_quarter = {"verified": True, "comparison_basis": "YOY", "period_kind": "QUARTER"}
    revenue = {"primary": {**verified_quarter, "growth_pct": 37.0},
               "prior_same_basis": {**verified_quarter, "growth_pct": 38.37}}
    payload = {"candidate_pack": {"deterministic": {"change_detector": {"features": {
        "revenue": revenue,
    }}}}}
    output = {"business_change": "YES", "change_type": "REVENUE_ACCELERATION",
              "reasoning_summary": "Bookings grew."}
    result = agent_grounding.reconcile_revenue_acceleration(output, payload)
    assert result["business_change"] == "YES"
    assert result["change_type"] == "OTHER"
    assert "Bookings grew" in result["reasoning_summary"]
    revenue["primary"]["growth_pct"] = 40.0
    assert agent_grounding.reconcile_revenue_acceleration(output, payload) == output


def test_opportunity_uses_utc_cutoff_for_exchange_local_decision_time():
    cfg = Config(load_env=False)
    point = datetime(2026, 11, 24, 15, 58, tzinfo=ZoneInfo("America/New_York"))
    with db.connect(":memory:") as conn:
        db.init_db(conn)
        for minutes, amount in ((-40, 126), (5, 180)):
            doc = dict(RELEASE, text=RELEASE["text"].replace("126", str(amount)))
            row = web.issuer_release_context(
                "TEST", doc, now=point.astimezone(timezone.utc) + timedelta(minutes=minutes),
            )[0]
            db.save_opportunity_evidence(conn, row)
        bundle = opportunity_research.assemble_bundle(
            cfg, conn, "TEST", quote=SimpleNamespace(ok=False),
            business_state={}, expectation_state={}, valuation={}, state=None,
            as_of=point, identity_resolution={"identity_valid": True},
            classification={"sector": "industrial"}, global_risk_snapshot={"status": "OK"},
        )
        assert [r["value"] for r in bundle["evidence_registry"] if r["metric"] == "orders_growth"] == [126]
