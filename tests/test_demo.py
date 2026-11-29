from demo.__main__ import run


def test_offline_demo_is_reproducible_and_keeps_real_positions_empty(monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("The offline demo must not contact a provider")

    monkeypatch.setattr("socket.socket.connect", reject_network)
    first = run()
    assert first == run()
    assert first["core"]["assets_evaluated"] == 22
    assert first["core"]["hypothetical_tranche_usd"] > 0
    assert first["ebd"]["growth_pct"] == 30
    assert first["ebd"]["unsupported_claim_verdict"] == "UNCLEAR"
    assert first["ebd"]["handoff_to_eit"]["status"] == "PENDING"
    assert first["opportunity"]["decision"] == "RISK_REVIEW"
    assert first["eit"]["stale_calendar"] == "EVENT_CALENDAR_UNVERIFIED"
    assert first["eit"]["at_trigger"] == "AWAITING_NEXT_OBSERVATION"
    assert first["eit"]["next_observation"] == "SHADOW_FILLED"
    assert first["eit"]["real_positions"] == 0
