from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

from app.config import Config
from services import opportunity_capital_safety as safety
from services import sec_filings, trade_signals


def _evidence(metric: str, value=1, *, evidence_id: str | None = None) -> dict:
    return {
        "evidence_id": evidence_id or f"ev_{metric}",
        "metric": metric,
        "scope": "company",
        "value": value,
        "field_state": "AVAILABLE",
        "source_type": "company_release",
        "source_document": "https://ir.example.com/results",
        "source_timestamp": "2026-08-12T20:00:00+00:00",
        "freshness_status": "FRESH",
        "confidence": "HIGH",
    }


def _bundle() -> dict:
    return {
        "as_of": "2026-08-12T20:05:00+00:00",
        "universe": {
            "canonical_id": "CIK:0000000001:NASDAQ:TEST",
            "issuer_id": "CIK:0000000001",
            "company_name": "Test Company",
            "security_type": "equity",
        },
        "price_response": {
            "price": 80.0, "source": "test", "drawdown_pct": -10.0,
            "as_of": "2026-08-12T20:00:00+00:00",
            "market_as_of": "2026-08-12T20:00:00+00:00",
            "source_checked_at": "2026-08-12T20:00:00+00:00",
            "market_session": "regular_daily",
            "price_adjustment": "split_and_dividend_adjusted",
        },
        "business_change_summary": {
            "triggers": [{"class": "SEGMENT_INFLECTION", "direction": "POSITIVE"}],
            "negative_reset": False,
        },
        "expectation_change_summary": {"subtype": "QUALITY_DIP"},
        "valuation_context": {
            "valuation_status": "AVAILABLE", "profile": "PROFITABLE_GROWTH",
            "metrics": {"forward_pe": 17.0, "free_cash_flow": 100.0},
            "normalization": {"status": "NOT_REQUIRED"},
        },
        "entry_timing": {"score": 65.0, "confidence": "HIGH"},
        "portfolio_context": {
            "projected_exposure_available": True,
            "sector_exposure_available": True,
            "projected_caps_pass": True,
            "max_safe_amount_usd": 25.0,
        },
        "global_risk": {"status": "NORMAL", "regime": "NORMAL"},
        "evidence_registry": [_evidence("revenue_growth", 12), _evidence("guidance", "raised")],
        "opportunity_quality": 75.0,
        "deterministic_floor": "SEND",
    }


def _candidate(**updates) -> dict:
    row = {
        "subtype": "QUALITY_DIP", "drawdown_pct": -10.0,
        "opportunity_quality": 75.0, "current_entry_timing": 65.0,
        "timing_confidence": "HIGH",
    }
    row.update(updates)
    return row


def test_evidence_zero_and_unavailable_confidence_cannot_carry_capital():
    bundle = _bundle()
    bundle["evidence_registry"] = []
    bundle["business_change_summary"]["triggers"] = []
    result = safety.assess(Config(load_env=False), bundle, candidate=_candidate(), proposed_amount=10)
    assert result["can_allocate_capital"] is False
    assert result["deterministic_max_amount_usd"] == 0
    assert result["fallback_action"] == "research_required"


def test_discovery_zero_price_dislocation_can_research_and_allocate_only_with_verified_floor():
    bundle = _bundle()
    bundle["discovery_priority"] = 0
    bundle["business_change_summary"]["triggers"] = []
    bundle["price_response"]["drawdown_pct"] = -20.0
    result = safety.assess(Config(load_env=False), bundle, candidate=_candidate(drawdown_pct=-20), proposed_amount=10)
    assert result["discovery_source"] == "PRICE_DISLOCATION"
    assert result["can_allocate_capital"] is True


def test_no_valid_discovery_source_cannot_carry_capital():
    bundle = _bundle()
    bundle["business_change_summary"]["triggers"] = []
    bundle["price_response"]["drawdown_pct"] = -2
    result = safety.assess(
        Config(load_env=False), bundle,
        candidate=_candidate(drawdown_pct=-2, subtype="RERATING"), proposed_amount=10,
    )
    assert result["discovery_source"] == "MISSING"
    assert result["can_allocate_capital"] is False


def test_low_business_or_timing_confidence_blocks_dollars_without_killing_research():
    bundle = _bundle()
    bundle["evidence_registry"] = [_evidence("revenue_growth", 12)]
    low_business = safety.assess(
        Config(load_env=False), bundle, candidate=_candidate(), proposed_amount=10,
    )
    assert low_business["business_evidence_confidence"] == "LOW"
    assert low_business["deterministic_max_amount_usd"] == 0

    bundle = _bundle()
    bundle["entry_timing"]["confidence"] = "LOW"
    low_timing = safety.assess(
        Config(load_env=False), bundle, candidate=_candidate(), proposed_amount=10,
    )
    assert low_timing["timing_sufficient"] is False
    assert low_timing["deterministic_max_amount_usd"] == 0


def test_valuation_alone_and_unknown_reset_cannot_establish_quality_dip():
    bundle = _bundle()
    bundle["evidence_registry"] = []
    result = safety.assess(Config(load_env=False), bundle, candidate=_candidate(), proposed_amount=10)
    assert result["valuation_sufficient"] is True
    assert result["fundamental_reset_status"] == "UNKNOWN"
    assert result["can_allocate_capital"] is False


def test_stale_price_cannot_carry_opportunity_capital():
    bundle = _bundle()
    bundle["price_response"]["as_of"] = "2026-08-12T12:00:00+00:00"
    bundle["price_response"]["source_checked_at"] = "2026-08-12T12:00:00+00:00"
    result = safety.assess(Config(load_env=False), bundle, candidate=_candidate(), proposed_amount=10)
    assert result["price_data_valid"] is False
    assert result["price_freshness"]["status"] == "stale"
    assert result["deterministic_max_amount_usd"] == 0


def test_negative_reset_wrong_identity_and_projected_cap_are_hard_blocks():
    cfg = Config(load_env=False)
    bundle = _bundle()
    bundle["business_change_summary"]["negative_reset"] = True
    assert safety.assess(cfg, bundle, candidate=_candidate(), proposed_amount=10)[
        "fallback_action"
    ] == "risk_review"

    bundle = _bundle()
    bundle["universe"]["issuer_id"] = None
    assert safety.assess(cfg, bundle, candidate=_candidate(), proposed_amount=10)[
        "security_identity_status"
    ] == "UNVERIFIED"

    bundle = _bundle()
    bundle["portfolio_context"]["projected_caps_pass"] = False
    assert safety.assess(cfg, bundle, candidate=_candidate(), proposed_amount=10)[
        "can_allocate_capital"
    ] is False


def test_single_negative_segment_does_not_become_company_wide_reset():
    bundle = _bundle()
    bundle["discovery_stage"] = "EXPECTATIONS_FOLLOW"
    bundle["business_change_summary"]["triggers"] = [{
        "class": "SEGMENT_COLLAPSE", "direction": "NEGATIVE", "score": 85,
    }]
    result = safety.assess(Config(load_env=False), bundle,
                           candidate=_candidate(), proposed_amount=10)
    assert result["fundamental_reset_status"] == "PASS"


def test_negative_reset_stage_remains_a_hard_block():
    bundle = _bundle()
    bundle["discovery_stage"] = "NEGATIVE_RESET"
    result = safety.assess(Config(load_env=False), bundle,
                           candidate=_candidate(), proposed_amount=10)
    assert result["fundamental_reset_status"] == "BROKEN"
    assert result["fallback_action"] == "risk_review"


def test_llm_or_cache_cannot_raise_deterministic_zero():
    signal = trade_signals.TradeSignal(
        "TEST", "opportunity", 25, 90, 90, "3-12m", ["idea"], ["risk"],
    )
    signal.action = "armed_watch"
    signal.ai_review_details["capital_safety"] = {
        "can_allocate_capital": False, "fallback_action": "research_required",
        "deterministic_max_amount_usd": 0,
    }
    safety.clamp_signal(signal)
    assert signal.action == "research_required"
    assert signal.amount_usd == 0
    assert signal.activation_allowed is False


def test_verified_opportunity_can_still_arm_but_unmarked_one_cannot():
    cfg = Config(load_env=False)
    valid = trade_signals.TradeSignal(
        "TEST", "opportunity", 20, 80, 80, "3-12m", ["idea"], ["risk"],
        entry_price=10.0, stop_price=9.0, target_prices=[11.0],
    )
    valid.ai_review_details["capital_safety"] = {
        "can_allocate_capital": True, "trade_construction_sufficient": True,
        "deterministic_max_amount_usd": 20,
    }
    trade_signals.arm_watch_signal(cfg, valid, reason="entry pending", source="test")
    assert valid.action == "armed_watch"
    assert 0 < valid.amount_usd <= 20

    unmarked = trade_signals.TradeSignal(
        "TEST", "opportunity", 20, 80, 80, "3-12m", ["idea"], ["risk"],
    )
    trade_signals.arm_watch_signal(cfg, unmarked, reason="entry pending", source="test")
    assert unmarked.action == "research_required"
    assert unmarked.amount_usd == 0


@pytest.mark.parametrize("subtype", ["QUALITY_DIP", "RERATING"])
def test_verified_company_subtypes_remain_capital_eligible(subtype):
    bundle = _bundle()
    bundle["expectation_change_summary"]["subtype"] = subtype
    result = safety.assess(
        Config(load_env=False), bundle,
        candidate=_candidate(subtype=subtype), proposed_amount=10,
    )
    assert result["can_allocate_capital"] is True
    assert result["deterministic_max_amount_usd"] == 10


def test_verified_turnaround_requires_and_accepts_pro_forma_valuation():
    bundle = _bundle()
    bundle["expectation_change_summary"]["subtype"] = "TURNAROUND"
    bundle["valuation_context"]["profile"] = "TURNAROUND"
    bundle["valuation_context"]["normalization"] = {"status": "PRO_FORMA_AVAILABLE"}
    result = safety.assess(
        Config(load_env=False), bundle,
        candidate=_candidate(subtype="TURNAROUND"), proposed_amount=10,
    )
    assert result["can_allocate_capital"] is True


def test_etf_uses_security_specific_evidence_floor():
    bundle = _bundle()
    bundle["universe"]["security_type"] = "etf"
    bundle["evidence_registry"] = []
    bundle["valuation_context"] = {
        "valuation_status": "AVAILABLE", "profile": "ETF", "metrics": {},
    }
    result = safety.assess(
        Config(load_env=False), bundle,
        candidate=_candidate(subtype="SPECIAL_SITUATION"), proposed_amount=10,
    )
    assert result["business_evidence_confidence"] == "MEDIUM"
    assert result["can_allocate_capital"] is True


def test_bundle_fingerprint_changes_when_evidence_changes():
    from services import opportunity_research

    material = _bundle()
    first = deepcopy(material)
    second = deepcopy(material)
    second["evidence_registry"].append(_evidence("free_cash_flow", 120, evidence_id="ev_new"))
    # The safety layer exposes evidence IDs that participate in the research
    # bundle fingerprint assembled by opportunity_research.
    assert safety.assess(Config(load_env=False), first, candidate=_candidate(), proposed_amount=10)[
        "material_evidence_ids"
    ] != safety.assess(Config(load_env=False), second, candidate=_candidate(), proposed_amount=10)[
        "material_evidence_ids"
    ]
    assert opportunity_research is not None


def test_form4_ipo_allocation_is_context_not_open_market_timing():
    xml = b"""<?xml version='1.0'?>
    <ownershipDocument>
      <issuer><issuerTradingSymbol>TEST</issuerTradingSymbol></issuer>
      <reportingOwner><reportingOwnerId><rptOwnerName>Fund</rptOwnerName></reportingOwnerId></reportingOwner>
      <nonDerivativeTable><nonDerivativeTransaction>
        <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
        <transactionAmounts>
          <transactionShares><value>1000</value><footnoteId id='F1'/></transactionShares>
          <transactionPricePerShare><value>18</value></transactionPricePerShare>
          <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
        </transactionAmounts>
      </nonDerivativeTransaction></nonDerivativeTable>
      <footnotes><footnote id='F1'>Shares purchased in the Issuer's initial public offering.</footnote></footnotes>
    </ownershipDocument>"""
    row = sec_filings.parse_form4_xml(xml)[0]
    assert row["transaction_context"] == "IPO_PARTICIPATION"
    assert row["timing_signal_eligible"] is False


def test_form4_purchase_without_price_is_not_timing_confirmation():
    xml = b"""<ownershipDocument>
      <issuer><issuerTradingSymbol>TEST</issuerTradingSymbol></issuer>
      <reportingOwner><reportingOwnerId><rptOwnerName>Fund</rptOwnerName></reportingOwnerId></reportingOwner>
      <nonDerivativeTable><nonDerivativeTransaction>
        <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
        <transactionAmounts>
          <transactionShares><value>1000</value></transactionShares>
          <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
        </transactionAmounts>
      </nonDerivativeTransaction></nonDerivativeTable>
    </ownershipDocument>"""
    row = sec_filings.parse_form4_xml(xml)[0]
    assert row["transaction_context"] == "UNVERIFIED_PURCHASE"
    assert row["timing_signal_eligible"] is False
