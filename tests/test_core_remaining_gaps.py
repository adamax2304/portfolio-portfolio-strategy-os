import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config import Config
from services import core_ig_qs as core, core_intelligence as ci, core_strategy_context as context, db
from services import core_financial_reconciliation as fr, core_output_quality
from services import core_ig_qs_research as research

NOW = datetime(2026, 11, 26, tzinfo=timezone.utc)
URL = "https://www.sec.gov/Archives/edgar/data/123/current.htm"


def inline(end="2026-09-30", rows=(), currency="USD", duration=False):
    period = (f"<x:startDate>2026-01-01</x:startDate><x:endDate>{end}</x:endDate>" if duration
              else f"<x:instant>{end}</x:instant>")
    prefix = f'<html><body><x:unit id="usd"><x:measure>iso4217:{currency}</x:measure></x:unit>'
    prefix += f'<x:context id="c"><x:entity><x:identifier>123</x:identifier></x:entity><x:period>{period}</x:period></x:context><table>'
    return prefix + "".join(f'<tr><td>{label}</td><td><ix:nonFraction name="us-gaap:{tag}" contextRef="c" unitRef="usd" scale="6">{value}</ix:nonFraction></td></tr>'
                            for label, tag, value in rows) + "</table></body></html>"


def balance(extra=()):
    return inline(rows=[("Total assets", "Assets", 20), ("Total liabilities and equity", "LiabilitiesAndStockholdersEquity", 20),
        ("Cash and cash equivalents", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", 2),
        ("Current portion of long-term debt", "LongTermDebtAndCapitalLeaseObligationsCurrent", 2),
        ("Long-term debt", "LongTermDebtAndCapitalLeaseObligations", 8),
        ("Short-term debt", "ShortTermBorrowings", 1), ("Short-term investments", "MarketableSecuritiesCurrent", 3),
        ("Total liabilities", "Liabilities", 4), *extra])


def test_reported_debt_aliases_reconcile_without_omitting_short_term():
    p = fr.parse_inline_balance("TEST", balance(), cik=123, url=URL, published_at="2026-10-21", now=NOW)
    assert p["debt_reconciliation"]["total_debt"] == 11e6
    assert p["debt_reconciliation"]["strict_lease_excluded_ev_debt_verified"] is False
    assert p["liquidity_survivability_bounds"]["cash_and_current_securities"] == 5e6
    assert p["liquidity_survivability_bounds"]["liquidity_exceeds_all_reported_liabilities"]
    assert "RESTRICTIONS_NOT" in next(f["definition"] for f in p["facts"] if f["metric"] == "cash")


def test_potentially_overlapping_short_debt_cannot_be_summed():
    p = fr.parse_inline_balance("TEST", balance([("Commercial paper", "CommercialPaper", 1)]),
                               cik=123, url=URL, published_at="2026-10-21", now=NOW)
    assert p["debt_reconciliation"]["status"] == "UNRESOLVED"
    assert not any(f["metric"] in {"debt", "debt_like_obligations"} for f in p["facts"])


def flow(end, ocf, capex, currency="USD", label="Purchase of property, plant, and equipment"):
    return inline(end, [("Net cash provided by operating activities", "NetCashProvidedByUsedInOperatingActivities", ocf),
                        (label, "PaymentsToAcquireProductiveAssets", capex)], currency=currency, duration=True)


@pytest.mark.parametrize("label", ["Purchase of property, plant, and equipment", "Capital expenditures"])
def test_cash_flow_bridge_handles_productive_assets_only_with_verified_capex_label(label):
    primary = {"ticker": "TEST", "period_end": "2026-09-30", "url": URL, "published_at": "2026-10-21", "facts": []}
    p = fr.reconcile_quarter_cash_flow(flow("2026-09-30", 100, 30, label=label), flow("2026-06-30", 60, 15, label=label), primary,
        preceding_source=URL.replace("current", "prior"), preceding_published_at="2026-07-21", now=NOW)
    metrics = {f["metric"]: f for f in p["facts"]}
    assert metrics["quarter_free_cash_flow"]["value"] == 25e6
    assert metrics["quarter_capex"]["value"] == 15e6
    assert metrics["quarter_capex"]["period_start"] == "2026-07-01"
    assert primary["facts"] == []


@pytest.mark.parametrize("currency,label", [("EUR", "Purchase of property, plant, and equipment"),
    ("USD", "Acquisition of businesses")])
def test_cash_flow_bridge_rejects_wrong_currency_or_asset_definition(currency, label):
    primary = {"ticker": "TEST", "period_end": "2026-09-30", "url": URL, "published_at": "2026-10-21", "facts": []}
    with pytest.raises(ValueError):
        fr.reconcile_quarter_cash_flow(flow("2026-09-30", 100, 30, currency, label), flow("2026-06-30", 60, 15), primary,
            preceding_source=URL.replace("current", "prior"), preceding_published_at="2026-07-21", now=NOW)


def test_new_research_scope_does_not_change_the_approved_targets():
    cfg = Config(load_env=False); original = copy.deepcopy(cfg.strategy["core_ig_qs"])
    c = db.connect(":memory:"); db.init_db(c); ci.ensure_schema(c)
    assert len(core.research_tickers(cfg, c)) == 22
    root = Path(__file__).resolve().parents[1]
    current = json.loads((root / "tests/fixtures/strategy_context/core_strategy_context_2026-11-26.json").read_text(encoding="utf-8"))
    context.install(c, current)
    observed = core.research_tickers(cfg, c)
    assert len(observed) == 19 and {"VGIT", "GLD", "HUBB", "KMLM"}.issubset(observed)
    assert "GEV" not in observed and len(core.validate(cfg)) == 22
    assert cfg.strategy["core_ig_qs"] == original
    assert all(core.research_definition(cfg, t)["research_only"] for t in core.RESEARCH_ONLY_EXTENSIONS)
    assert context.blocked(c)
    c.close()


@pytest.mark.parametrize("ticker,method", [("VGIT", "TREASURY_DURATION_AND_YIELD"),
    ("KMLM", "MANAGED_FUTURES_DIVERSIFICATION"), ("GLD", "GOLD_HEDGE_AND_OPPORTUNITY_COST")])
def test_new_fund_card_uses_appropriate_role_not_corporate_eps(ticker, method):
    cfg = Config(load_env=False)
    record = {"fund_official_profile": {"expense_ratio_pct": .1, "strategy_source_span": "Synthetic supported mandate",
              "evidence_ids": ["fund"], "retrieved_at": NOW.isoformat()}}
    if ticker == "GLD":
        record["fund_official_profile"]["nav"] = {"tracking": {
            "status": "RECONCILED_SAME_CLOCK", "as_of": "2026-11-25", "reported_premium_discount_pct": .01,
            "calculated_premium_discount_pct": .01, "basis": "ALIGNED_1615", "source_url": "https://www.spdrgoldshares.com"}}
    assessment = {"material_fingerprint": ci.material_fingerprint(record), "assessment_as_of": NOW.isoformat(),
        "thesis_status": "THESIS_INTACT", "financial_status": "VERIFIED", "validated_evidence_ids": ["fund"],
        "asset_role_assessment": {"method": method, "mandate_intact": True, "valuation_state": "FAIR",
            "as_of": NOW.isoformat(), "evidence_ids": ["fund"], "reasoning": "Sourced portfolio role",
            "counterevidence": "Rate, trend or commodity risk", "reassessment_trigger": "Mandate or fee change"}}
    card = ci.build_card(cfg, ticker, record, assessment, now=NOW)
    assert card["research_only_extension"]
    assert card["valuation"]["method"] == method
    assert card["valuation"]["proxy_valuation_state"] == "FAIR"
    assert card["valuation"]["fair_max"] is None
    assert card["strategic_target_weight"] is None
    assert not card["critical_gaps"]


def test_new_primary_quarter_cannot_inherit_prior_quarter_cash_flow():
    old = {"company_facts": {"period_end": "2026-06-30", "period_start": "2026-04-01", "period_kind": "quarter",
        "revenue": 100, "net_income": 10, "operating_cash_flow": 90, "capex": 5, "free_cash_flow": 85}}
    primary = {"ticker": "TEST", "url": URL, "period_end": "2026-09-30", "published_at": "2026-10-21", "facts": []}
    for metric, value in (("quarter_revenue", 120), ("quarter_net_income", 12)):
        primary["facts"].append({"metric": metric, "value": value, "period_start": "2026-07-01",
            "period_end": "2026-09-30", "status": "VERIFIED", "source": URL, "unit": "USD", "definition": "statement"})
    got = ci.apply_primary(old, primary)
    assert got["company_facts"]["revenue"] == 120
    assert got["company_facts"].get("free_cash_flow") is None
    assert old["company_facts"]["free_cash_flow"] == 85
    bridged = fr.reconcile_quarter_cash_flow(flow("2026-09-30", 100, 30), flow("2026-06-30", 60, 15), primary,
        preceding_source=URL.replace("current", "prior"), preceding_published_at="2026-07-21", now=NOW)
    assert ci.apply_primary(old, bridged)["company_facts"]["free_cash_flow"] == 25e6


def test_hubb_supplement_preserves_organic_and_acquired_growth_and_guidance_basis():
    doc = """<html>HUBBELL third quarter 2026 Q3 net sales +25% (organic +11%; M&amp;A +13%)
    raising adj. diluted EPS to $20.40-$20.60</html>"""
    result = fr.parse_operating_supplement("HUBB", doc, spec=fr.CURRENT_OPERATING_SUPPLEMENTS["HUBB"], now=NOW)
    facts = {f["metric"]: f for f in result["facts"]}
    assert facts["organic_revenue_growth_yoy_pct"]["value"] == 11
    assert facts["acquired_revenue_growth_contribution_pct"]["value"] == 13
    guidance = facts["adjusted_eps_guidance"]
    assert guidance["value"] == 20.5 and guidance["period_kind"] == "GUIDANCE"
    assert "NON_GAAP" in guidance["accounting_basis"] and "NOT_CONSENSUS" in guidance["accounting_basis"]
    with pytest.raises(ValueError):
        fr.parse_operating_supplement("HUBB", doc.replace("organic", "unknown"), spec=fr.CURRENT_OPERATING_SUPPLEMENTS["HUBB"], now=NOW)


@pytest.mark.parametrize("gap,removed", [("Exact debt and lease note reconciliation for strict EV", True),
    ("Debt covenant violation remains unresolved", False), ("Debt refinancing schedule unresolved", False)])
def test_survivability_bound_does_not_erase_real_financing_risk(gap, removed):
    output = {"financial_status": "VERIFIED", "valuation_inputs": {"method": "EPS"}, "critical_evidence_gaps": [gap]}
    record = {"primary_reconciliation": {"liquidity_survivability_bounds": {"liquidity_exceeds_all_reported_liabilities": True}}}
    got = ci.reconcile_assessment_gaps(output, record)
    assert (not got["critical_evidence_gaps"]) is removed
    assert output["critical_evidence_gaps"] == [gap]
    assert ci.reconcile_assessment_gaps(output, {})["critical_evidence_gaps"] == [gap]


def test_private_allocation_dependency_is_not_web_research_or_buy_authority():
    original = {"critical_evidence_gaps": ["Exact approved thematic weight is not confirmed", "Debt conflict"],
                "decision_support": "supports_signal"}
    result = core_output_quality.review(original)
    assert result["critical_evidence_gaps"] == ["Debt conflict"]
    assert result["operational_dependencies"] == [original["critical_evidence_gaps"][0]]
    assert result["decision_support"] == "neutral"
    assert len(original["critical_evidence_gaps"]) == 2


def test_observed_extension_cards_receive_periodic_source_refresh():
    cfg = Config(load_env=False)
    cards = {t: {"financial_status": "VERIFIED", "valuation": {"status": "PROXY_ESTIMATED"}}
             for t in ("GLD", "VGIT", "KMLM", "HUBB")}
    checks = {t: {"checked_at": NOW.isoformat()} for t in core.validate(cfg)}
    queue = ci.source_refresh_queue(cfg, cards, checks, now=NOW, limit=10)
    assert set(cards).issubset(queue)


def test_same_date_gold_nav_without_matching_clocks_cannot_prove_premium_conflict():
    cfg = Config(load_env=False)
    record = {"fund_official_profile": {"expense_ratio_pct": .4, "strategy_source_span": "Gold trust",
        "nav": {"value_usd": 100, "as_of": "2026-11-25", "issuer_reported_premium_discount_pct": 0}}}
    assessment = {"material_fingerprint": ci.material_fingerprint(record), "assessment_as_of": NOW.isoformat(),
        "reference_quote": {"price": 103, "market_as_of": "2026-11-25"}, "financial_status": "VERIFIED"}
    card = ci.build_card(cfg, "GLD", record, assessment, now=NOW)
    assert card["nav_reconciliation"]["status"] == "UNVERIFIED_CLOCKS"
    assert "gold_tracking_clock_reconciliation_required" in card["critical_gaps"]
    assert "issuer_nav_and_reported_premium_inconsistent" not in card["critical_gaps"]
    assessment["reference_quote"]["market_as_of"] = "2026-11-24"
    assert ci.build_card(cfg, "GLD", record, assessment, now=NOW)["nav_reconciliation"]["status"] == "UNVERIFIED_CLOCKS"


def test_issuer_gold_custodians_and_reported_premium_reach_actual_profile_evidence():
    page = b"""<html><body>GLD SPDR Gold Shares fund. Key Features Physical gold trust.
    Expense Ratio: 0.40% NAV NAV The net asset value $100.00 as of Nov 25 2026
    Premium/Discount Premium/Discount Calculated as ((close - NAV) / NAV * 100). 0.00%
    Gold Custodians HSBC Bank plc and JPMorgan Chase Bank, N.A.</body></html>"""
    session = SimpleNamespace(get=lambda *a, **k: SimpleNamespace(content=page, raise_for_status=lambda: None))
    profile = research.fetch_fund_profile("GLD", now=NOW, session=session)
    assert profile["nav"]["issuer_reported_premium_discount_pct"] == 0
    assert len(profile["gold_trust_structure"]["custodians"]) == 2
    c = db.connect(":memory:"); db.init_db(c)
    ids = research._persist_fund_profile_evidence(c, profile, now=NOW)
    rows = db.opportunity_evidence(c, "GLD", limit=100)
    assert ids and any(r["metric"] == "gold_custodian_structure" for r in rows)
    c.close()
