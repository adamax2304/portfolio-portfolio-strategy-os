from services import emerging_limit_shadow


def _row(ticker, priority):
    return {"ticker": ticker, "priority": priority,
            "triggers": [{"type": "NIGHTLY_UNIVERSE_PREFILTER"}]}


def _processed(ticker, *, reason=None, semantic="BUSINESS_CHANGE_UNCONFIRMED"):
    return {"ticker": ticker, "decision": "DROP" if reason else "WATCH",
            "reason": reason, "semantic_status": semantic,
            "candidate_pack": {"eligibility": {"reason": reason or "eligible"},
                               "quote": {"market_cap": None},
                               "research_completeness": {"gap_audit": ["valuation"]}}}


def test_shadow_arms_share_ranked_pool_and_do_not_infer_eligibility():
    roster = [_row("A", 100), _row("B", 90), _row("C", 80), _row("D", 70)]
    control = {"source_slots": 2, "research_slots": 1,
               "semantic_slots": 1, "web_slots": 1}
    result = emerging_limit_shadow.snapshot(
        as_of="2026-10-10T12:00:00+00:00", roster=roster,
        processed=[_processed("A", reason="market-cap unverified")],
        control=control,
    )
    assert result["variants"]["CONTROL"]["source_count"] == 2
    assert result["variants"]["EXPANDED"]["source_count"] == 4
    assert result["variants"]["CONTROL"]["expanded_eligibility_unknown"] == 1
    assert result["ranked_sources"][0]["codes"] == ["DATA_UNAVAILABLE"]
    assert result["ranked_sources"][1]["codes"] == ["CAPACITY_RESEARCH_LIMIT"]
    assert result["ranked_sources"][2]["codes"] == ["CAPACITY_SHORTLIST_LIMIT"]
    assert all(item["decision"] is None for item in result["ranked_sources"][1:])


def test_shadow_snapshot_is_deterministic_and_capacity_is_not_quality():
    roster = [_row("A", 100), _row("B", 90)]
    control = {"source_slots": 1, "research_slots": 1,
               "semantic_slots": 1, "web_slots": 1}
    kwargs = {"as_of": "2026-10-10T12:00:00+00:00", "roster": roster,
              "processed": [_processed("A")], "control": control,
              "web_blocked_tickers": {"A"}}
    first = emerging_limit_shadow.snapshot(**kwargs)
    assert first == emerging_limit_shadow.snapshot(**kwargs)
    assert first["ranked_sources"][0]["codes"] == ["CAPACITY_WEB_LIMIT"]
    assert first["ranked_sources"][1]["codes"] == ["CAPACITY_SHORTLIST_LIMIT"]


def test_prefilter_evidence_signals_are_frozen_without_research_payloads():
    roster = [_row("A", 90)]
    roster[0]["triggers"][0]["metadata"] = {
        "fresh_evidence_count": 3, "fresh_source_count": 2,
        "latest_source": "2026-10-09", "private_blob": "do not persist"}
    result = emerging_limit_shadow.snapshot(
        as_of="2026-10-10T12:00:00+00:00", roster=roster, processed=[],
        control={"source_slots": 1, "research_slots": 1,
                 "semantic_slots": 1, "web_slots": 1})
    item = result["ranked_sources"][0]
    assert item["fresh_evidence_count"] == 3
    assert item["fresh_source_count"] == 2
    assert "private_blob" not in str(result)


def test_historical_as_of_is_not_mislabelled_prospective():
    args = {"as_of": "2026-10-01T12:00:00+00:00", "roster": [_row("A", 90)],
            "processed": [], "control": {"source_slots": 1, "research_slots": 1,
                                             "semantic_slots": 1, "web_slots": 1}}
    live = emerging_limit_shadow.snapshot(
        **args, observed_at="2026-10-01T12:01:00+00:00")
    replay = emerging_limit_shadow.snapshot(
        **args, observed_at="2026-10-10T12:00:00+00:00")
    assert live["prospective_clock_verified"] is True
    assert replay["prospective_clock_verified"] is False


def test_routing_codes_separate_semantic_runtime_and_risk():
    row = _processed("A", semantic="NOT_ESCALATED_BUDGET")
    assert emerging_limit_shadow.routing_codes(row) == ["CAPACITY_SEMANTIC_LIMIT",
                                                   "RESEARCH_INCOMPLETE"]
    row["semantic_status"] = "RUNTIME_BUDGET_EXHAUSTED"
    assert "CAPACITY_RUNTIME_LIMIT" in emerging_limit_shadow.routing_codes(row)
    row["candidate_pack"]["deterministic"] = {
        "hard_blockers": ["ANTI_SHITCO_OR_FINANCING_BLOCK"]}
    assert "HARD_RISK_REJECT" in emerging_limit_shadow.routing_codes(row)
