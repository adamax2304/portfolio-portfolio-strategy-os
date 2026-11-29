"""Run isolated scenarios using the same decision and accounting functions."""
from __future__ import annotations

import argparse
import csv
import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from app.config import Config
from services import (
    agent_grounding, core_ig_qs, core_intelligence, db, eit_shadow,
    emerging_inflection_trading as eit, emerging_research_integrity,
    expectation_change, mode_lifecycle, opportunity_evidence, portfolio_guardian,
)
from services.agent_schemas import EmergingDiscoveryAnalystOutput, QualityCaseReview
from services.prices import Quote

AS_OF = datetime(2026, 10, 13, 14, tzinfo=timezone.utc)
FIXTURES = Path(__file__).with_name("fixtures")
SYMBOL = "DEMO"


def core_example(cfg):
    model = {
        "method": "EPS", "metric_per_share": 5, "metric_definition": "Synthetic EPS",
        "metric_period": "TTM", "metric_as_of": "2026-08-01", "currency": "USD",
        "security_basis": "ordinary listed US share",
        "reference_price": 100, "reference_as_of": AS_OF.isoformat(), "horizon_years": 3,
        "growth_bear_pct": 0, "growth_base_pct": 10, "growth_bull_pct": 15,
        "multiple_bear": 10, "multiple_base": 15, "multiple_bull": 20,
        "distribution_per_share_annual": 0, "annual_dilution_pct": 0,
        "hurdle_return_pct": 8, "assumptions": ["Synthetic scenario"],
        "evidence_ids": ["demo-eps"], "input_status": "VERIFIED",
    }
    valuation = core_intelligence.valuation_model(model, evidence_ids=["demo-eps"], now=AS_OF)
    cards, quotes = {}, {}
    for ticker in core_ig_qs.validate(cfg):
        factors = core_ig_qs.FACTOR_EXPOSURES[ticker]
        cards[ticker] = {
            "ticker": ticker, "card_id": "demo-" + ticker, "critical_gaps": [],
            "thesis": {"state": "THESIS_INTACT", "driver": "Synthetic scenario"},
            "financial_status": "VERIFIED", "confidence": 85, "revisions": "STABLE",
            "last_valuation_refresh": "2026-10-01", "primary_reconciliation": {},
            "source_as_of": "2026-08-01", "evidence_ids": ["demo-eps"],
            "valuation": valuation,
            "factor_profile": {"status": "DIRECT_EXPOSURE", "lower": factors, "upper": factors},
        }
        quotes[ticker] = {
            "ticker": ticker, "price": 100, "price_as_of": AS_OF.isoformat(),
            "source": "FROZEN_FIXTURE", "avg_dollar_volume": 100_000_000, "ok": True,
        }
    quotes["ETN"]["price"] = valuation["base_present_value"]
    result = core_intelligence.allocate(
        cfg, cards, quotes, {"SGOV": {"quantity": 10}}, contribution_usd=200,
        now=AS_OF, policy_mode="REGULAR",
    )
    row = next(item for item in result["decisions"] if item["ticker"] == "ETN")
    return {
        "case": "Hypothetical contribution using a synthetic fair-price card",
        "assets_evaluated": len(cards), "evidence_ids": ["demo-eps"], "ticker": row["ticker"],
        "decision": row["action"], "valuation": row["valuation_state"],
        "hypothetical_tranche_usd": row["proposed_tranche_usd"],
        "blockers": row["blocking_data_gaps"], "notification_preview": core_intelligence.render_signal(row),
    }


def discovery_example():
    records = []
    with (FIXTURES / "issuer_quarters.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            start, end = row["period_start"], row["period_end"]
            records.append(opportunity_evidence.make_evidence(
                ticker=SYMBOL, issuer_id="DEMO:ISSUER", metric="revenue", scope="company",
                value=int(row["revenue_usd"]), unit="currency", period=end,
                source_type="sec_filing", source_document="demo/fixtures/issuer_quarters.csv",
                source_span=f"revenue; period {start} to {end}", source_timestamp=row["available_at"],
                confidence="HIGH", extraction_method="synthetic_fixture", now=AS_OF,
                metadata={"period_start": start, "period_end": end, "period_kind": "quarter"},
            ))
    detector = emerging_research_integrity.change_detector(records)
    primary = detector["features"]["revenue"]["primary"]
    ids = detector["evidence_ids"]
    raw = {
        "business_change": "YES", "change_type": "REVENUE_ACCELERATION",
        "materiality": 75, "novelty": 55, "durability": 35, "causal_confidence": 55,
        "expected_impact": "Material year-over-year revenue growth requires a durability check.",
        "horizon": "6-18 months", "reasoning_summary": "Compare matched fiscal quarters.",
        "evidence_ids": ids, "falsification_conditions": ["Growth reverses in the next comparable quarter"],
        "missing_information": ["Organic growth bridge", "Latest expectations"], "deeper_research_required": True,
    }
    validated = EmergingDiscoveryAnalystOutput.model_validate(raw).model_dump()
    payload = {"evidence_registry": records}
    review = agent_grounding.enforce(validated, payload, agent_name="emerging_discovery_analyst")
    unsupported = agent_grounding.enforce({**validated, "evidence_ids": ["unsupported"]},
                                          payload, agent_name="emerging_discovery_analyst")
    pending = eit.validate_inflection({"candidate": {
        "ticker": SYMBOL, "evidence_ids": ids, "discovery_review": review,
        "candidate_pack": {"evidence_registry": records},
    }})
    return {
        "evidence": [{"id": row["evidence_id"], "period": row["period"],
                      "source": row["source_document"]} for row in records],
        "growth_pct": primary["growth_pct"], "comparison": primary["comparison_basis"],
        "detector": detector["status"], "recorded_model_fixture": review,
        "unsupported_claim_verdict": unsupported["business_change"],
        "handoff_to_eit": {"status": pending["status"], "missing": pending["missing"]},
    }


def opportunity_example():
    outcome = expectation_change.evaluate(
        ticker=SYMBOL, quote={"drawdown_pct": -18, "return_20d_pct": -9},
        fundamental_reset=True, data_quality={"estimate_revision_feed": "UNAVAILABLE"},
    )
    return {
        "case": "A price drop coincides with a synthetic fundamental reset",
        "decision": outcome["decision"], "timing": outcome["timing_decision"],
        "expectations_confidence": outcome["expectation_confidence"],
        "model_decision_fingerprint": outcome["fingerprint"],
    }


def eit_example(cfg, conn):
    source = {"candidate": {
        "ticker": SYMBOL, "issuer_id": "DEMO:ISSUER", "candidate_id": "demo-validated",
        "thesis_fingerprint": "demo-thesis", "updated_at": AS_OF.isoformat(),
        "candidate_pack": {"universe": {"security_type": "equity", "exchange": "NYSE"}},
    }}
    quote = Quote(ticker=SYMBOL, ok=True, price=50, market_as_of=AS_OF.isoformat(),
                  source="alpaca_latest_trade", market_session="regular_trade",
                  price_adjustment="current_split_basis", avg_dollar_volume=1_000_000)
    event = {"calendar_fresh": True, "calendar_checked_at": AS_OF.isoformat(),
             "corporate_actions_source_ok": True, "earnings_date_verified": True}
    mapping, readiness = eit.paper_execution_snapshot(cfg, source, quote, event, AS_OF)
    _, blocked = eit.paper_execution_snapshot(
        cfg, source, quote, {**event, "calendar_fresh": False}, AS_OF)
    if readiness != "VERIFIED":
        raise RuntimeError(f"Synthetic execution mapping failed: {readiness}")
    regime = {"state": "RISK_ON", "multiplier": 1, "version": "demo-fixture"}
    risk = eit.risk_plan(cfg, conn, entry=50, stop=45, clusters=["Industrials"], regime=regime)
    # This isolated ledger example starts after a pre-approved synthetic setup.
    # Choosing the setup and triggering it are tested separately.
    candidate_id, _ = eit._save_candidate(
        conn, source, {"status": "VALIDATED", "basis": "SYNTHETIC_FIXTURE"},
        run_id=None, now=AS_OF,
    )
    synthetic_setup = {
        "family": "PULLBACK_IN_UPTREND", "horizon_days": 84,
        "reference_market_as_of": AS_OF.isoformat(), "reference_price": 49,
        "entry_low": 49, "entry_high": 50, "trigger_price": 50, "no_chase_price": 52,
        "invalidation_price": 45, "stop_price": 45, "tp1": 60, "tp2": 80,
        "gross_rr": 6, "net_rr": 6, "expiry_at": (AS_OF + timedelta(days=15)).isoformat(),
        "earnings_date": None,
    }
    setup_id = eit._save_setup(cfg, conn, source, candidate_id, synthetic_setup,
                               event, regime, risk, now=AS_OF)
    setup = conn.execute("SELECT * FROM eit_setups WHERE id=?", (setup_id,)).fetchone()
    eit_shadow.signal_shadow(conn, setup, observed_at=AS_OF, expected_entry=50,
                            slippage_bps=0, fill_rule_version="eit-next-observation-simplified-v1")
    first = eit_shadow.fill_on_next_observation(conn, setup, quote, AS_OF,
                                              capital=10_000, cash_available=10_000)
    next_time = AS_OF + timedelta(minutes=1)
    later = SimpleNamespace(price=50.5)
    filled = eit_shadow.fill_on_next_observation(conn, setup, later, next_time,
                                               capital=10_000, cash_available=10_000)
    duplicate = eit_shadow.fill_on_next_observation(conn, setup, later, next_time,
                                                  capital=10_000, cash_available=10_000)
    position = dict(conn.execute("SELECT status, simulated_fill, quantity, initial_risk_usd "
                                "FROM eit_shadow_positions WHERE setup_id=?", (setup_id,)).fetchone())
    return {
        "case": "Isolated synthetic ledger starts after approval and trigger",
        "execution_mapping": readiness, "stale_calendar": blocked, "broker": mapping["broker_order_permission"],
        "at_trigger": first, "next_observation": filled, "duplicate": duplicate, "position": position,
        "virtual_cash_remaining_usd": round(eit_shadow.available_cash(conn, 10_000), 2),
        "real_positions": conn.execute("SELECT COUNT(*) FROM eit_positions").fetchone()[0],
    }


def run():
    cfg = Config(load_env=False)
    # Only the fixture portfolio is complete and eligible for this scenario.
    cfg.strategy["core_ig_qs"].update(state="ACTIVE_PILOT", position_snapshot_complete=True)
    with closing(db.connect(":memory:")) as conn:
        db.init_db(conn)
        core = core_example(cfg)
        discovery = discovery_example()
        opportunity = opportunity_example()
        paper = eit_example(cfg, conn)
        review = QualityCaseReview.model_validate({
            "case_id": "demo-case", "verdict": "DATA_GAP", "summary": "Evidence pending. " * 20,
        })
        regime = eit.regime_state(conn, cfg, now=AS_OF)
        guardian = portfolio_guardian.thesis_status(conn, SYMBOL, now=AS_OF, cfg=cfg)
        return {
            "dataset": "SYNTHETIC_FIXTURES", "as_of": AS_OF.isoformat(),
            "core": core, "ebd": discovery, "opportunity": opportunity, "eit": paper,
            "market_risk": {"state": regime["state"], "quality": regime["data_quality"]},
            "guardian": {"status": guardian["status"]},
            "quality": {"case_id": review.case_id, "verdict": review.verdict},
            "archived_modes": sorted(mode_lifecycle.archived_modes(cfg)),
        }


def main():
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit the complete decision trace")
    args = parser.parse_args()
    result = run()
    if args.json:
        print(json.dumps(result, sort_keys=True, indent=2))
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print("Portfolio Strategy OS | Offline demonstration")
        for panel in ("core", "ebd", "opportunity", "eit", "market_risk", "guardian", "quality"):
            print(f"\n{panel.upper()}\n{json.dumps(result[panel], indent=2, ensure_ascii=False)}")
        print("\nArchived:", ", ".join(result["archived_modes"]))


if __name__ == "__main__":
    main()

