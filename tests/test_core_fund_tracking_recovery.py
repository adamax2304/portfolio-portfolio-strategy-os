"""Isolated issuer-clock, derivative-notional and recovered-target regression cases."""
import copy
import csv
import json
import zipfile
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from app.config import Config
from services import core_ig_qs as core, core_intelligence as ci, core_strategy_context as ctx, core_budget, db
from services import core_ig_qs_research as research
from services.agents import portfolio_copilot as copilot

NOW = datetime(2026, 11, 26, 21, tzinfo=timezone.utc)
ROOT = Path(__file__).resolve().parents[1]


def contexts():
    return [json.loads((ROOT / "tests" / "fixtures" / "strategy_context" / name).read_text(encoding="utf-8")) for name in (
        "core_strategy_context_2026-11-26.json", "core_strategy_context_recovered_2026-11-26.json")]


def archive(date="25-Nov-2026", premium=.009708737864077666):
    rows = [["Date", "Closing Price", "Ounces of Gold per Share", "NAV/Share at 10:30am NYT",
        "Indicative Price per Share at 4:15pm NYT", "Mid point of bid/ask spread at 4:15pm NYT", "Premium"],
        [date, 103, .09, 100, 103, 103.01, premium]]
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings = []; sheet = ET.Element("{" + ns + "}worksheet"); data = ET.SubElement(sheet, "{" + ns + "}sheetData")
    for n, values in enumerate(rows, 1):
        row = ET.SubElement(data, "{" + ns + "}row")
        for c, value in enumerate(values):
            cell = ET.SubElement(row, "{" + ns + "}c", {"r": chr(65 + c) + str(n)})
            if isinstance(value, str):
                strings.append(value); cell.set("t", "s"); value = len(strings) - 1
            ET.SubElement(cell, "{" + ns + "}v").text = str(value)
    shared = ET.Element("{" + ns + "}sst")
    for text in strings:
        ET.SubElement(ET.SubElement(shared, "{" + ns + "}si"), "{" + ns + "}t").text = text
    output = BytesIO()
    with zipfile.ZipFile(output, "w") as z:
        z.writestr("xl/sharedStrings.xml", ET.tostring(shared))
        z.writestr("xl/worksheets/sheet2.xml", ET.tostring(sheet))
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="US GLD Historical Archive" r:id="r2"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="r2" Target="worksheets/sheet2.xml"/></Relationships>')
    return output.getvalue()


def test_gold_premium_compares_matching_clocks_not_morning_nav():
    result = research.parse_gld_tracking_archive(archive(), now=NOW)
    assert result["nav_morning_usd"] == 100 and result["close_usd"] == 103
    assert abs(result["calculated_premium_discount_pct"] - .0097087) < .000001
    assert result["status"] == "RECONCILED_SAME_CLOCK"
    assert result["ounces_per_share"] == .09


@pytest.mark.parametrize("date,premium", [("25-Nov-2026", 3), ("27-Nov-2026", 0), ("01-Nov-2026", 0)])
def test_gold_archive_rejects_mismatched_premium_future_and_stale(date, premium):
    with pytest.raises(ValueError):
        research.parse_gld_tracking_archive(archive(date, premium), now=NOW)


def inventory(date="2026-11-25"):
    f = StringIO(); writer = csv.writer(f)
    writer.writerow(["KMLM Holdings", "As of " + date, "Holdings Are Subject To Change"])
    writer.writerow(["Rank", "Company Name", "% of Net Assets", "Ticker", "Identifier", "Type", "Shares Held", "Market Value($)", "Notional Value($)"])
    writer.writerow([1, "Cash", 100, "", "", "Cash", 100000000, 100000000, 0])
    for i in range(22):
        writer.writerow([i + 2, "Commodity future " + str(i), 0, "NGH" + str(i), "", "Future", -1, 0, -1000000])
    return f.getvalue()


def test_kmlm_zero_market_value_is_not_zero_notional_or_double_counted_collateral():
    result = research.parse_kmlm_holdings(inventory(), nav=100e6, now=NOW, source_url="https://kraneshares.com/csv/test.csv")
    assert result["gross_futures_notional_pct"] == 22 and result["net_futures_notional_pct"] == -22
    assert result["baskets"]["commodities"]["net_pct_nav"] == -22
    profile = ci.factor_profile("KMLM", {"fund_holdings": result}, now=NOW)
    assert profile["upper"]["managed_futures"] == 1
    assert profile["upper"]["taiwan"] == 0
    assert profile["gross_futures_notional_pct"] == 22


@pytest.mark.parametrize("kind", ["future", "unknown", "direction", "currency", "duplicate"])
def test_kmlm_rejects_invalid_dated_or_signed_inventory(kind):
    text = inventory("2026-11-27" if kind == "future" else "2026-11-25")
    if kind == "unknown": text = text.replace("NGH0", "NQH0")
    if kind == "direction": text = text.replace(",-1,0,-1000000", ",1,0,-1000000", 1)
    if kind == "duplicate": text = text.replace("NGH21", "NGH20")
    nav = 200e6 if kind == "currency" else 100e6
    with pytest.raises(ValueError):
        research.parse_kmlm_holdings(text, nav=nav, now=NOW, source_url="https://kraneshares.com/csv/test.csv")


def test_complete_targets_recovered_without_normalizing_partial_targets_or_mutating_yaml():
    c = db.connect(":memory:"); db.init_db(c)
    partial, complete = contexts(); old_hash = ctx.install(c, partial); ctx.install(c, complete)
    cfg = Config(load_env=False); original = copy.deepcopy(cfg.strategy)
    current = core.current_config(cfg, c); targets = core.validate(current)
    assert len(targets) == 17 and sum(v["target"] for v in targets.values()) == 100
    assert targets["HUBB"]["target"] == 3 and targets["TSM"]["target"] == 1
    assert "GLD" not in targets and "XAR" not in targets and "RSST" not in targets
    assert len(core.research_tickers(current, c)) == 19
    assert cfg.strategy == original and len(core.validate(cfg)) == 22
    assert current.strategy["core_ig_qs"]["factor_caps"] == cfg.strategy["core_ig_qs"]["factor_caps"]
    assert ctx.weights_complete(ctx.current(c)) and ctx.blocked(c)
    assert ctx.block_reason(c) == ctx.ACCOUNT_BLOCK_REASON
    assert json.loads(db.get_setting(c, ctx.KEY + ":" + old_hash)) == partial
    assert "not reconciled" not in ctx.render_notice(complete)
    c.close()


def test_target_only_requalification_preserves_research_date_and_rejects_new_financial_facts():
    c = db.connect(":memory:"); db.init_db(c); ci.ensure_schema(c)
    old, new = contexts(); old_hash = ctx.install(c, old); ctx.install(c, new)
    record = {"company_facts": {"debt": 100}, "core_strategy_context_sha256": ctx.fingerprint(new)}
    prior = {"material_fingerprint": ci.material_fingerprint({**record, "core_strategy_context_sha256": old_hash}),
        "assessment_as_of": "2026-11-25", "financial_status": "VERIFIED", "claims": []}
    baseline = copy.deepcopy(prior)
    result = ci.rebase_context_only_assessment(c, record, prior, new)
    assert result["assessment_as_of"] == "2026-11-25" and result["context_requalification"]["new_model_calls"] == 0
    assert prior == baseline
    assert ci.rebase_context_only_assessment(c, {**record, "company_facts": {"debt": 200}}, prior, new) is None
    c.close()


def test_current_daily_cycle_has_17_targets_and_19_observations_without_old_share_reuse():
    c = db.connect(":memory:"); db.init_db(c); core.ensure_schema(c); ci.ensure_schema(c)
    partial, complete = contexts(); ctx.install(c, partial); ctx.install(c, complete)
    cfg = Config(load_env=False)
    c.execute("INSERT INTO core_ig_qs_ledger VALUES('XAR',10,10,'OLD','2026-10-01')"); c.commit()
    provider = SimpleNamespace(get_quotes=lambda tickers, **kwargs: {t: {"price": 100, "market_as_of": "2026-11-25", "source": "alpaca_iex"} for t in tickers})
    result = ci.daily_cycle(cfg, c, provider, records={}, contribution_usd=20, now=NOW)
    assert len(result["decisions"]) == 17 and len(result["current_research_observations"]) == 19
    assert all(r["proposed_tranche_usd"] == 0 for r in result["decisions"])
    assert result["allocation_status"] == ctx.ACCOUNT_BLOCK_REASON
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='XAR'").fetchone()[0] == 10
    c.close()


def test_historical_fund_statistics_use_issuer_distribution_and_no_future_bars():
    dates = pd.bdate_range("2026-01-01", "2026-11-27", tz="America/New_York")
    x = np.arange(len(dates))
    def frame(offset):
        f = pd.DataFrame({"Close": 100 + .02*x + np.sin(x/5 + offset), "Dividends": 0., "Stock Splits": 0.}, index=dates)
        return f
    fund, bench = frame(0), frame(1)
    fund.iloc[20, fund.columns.get_loc("Dividends")] = .1
    date = fund.index[20].date().isoformat()
    result = research.kmlm_risk_statistics({"distributions": {date: .100457}}, now=NOW, histories={"KMLM": fund, "IVV": bench})
    assert result["as_of"] == "2026-11-25" and result["observation_count"] >= 180
    assert result["distribution_corrections"][0]["issuer"] == .100457
    assert -1 <= result["equity_correlation"] <= 1
    assert result["max_drawdown_pct"] <= 0
    with pytest.raises(ValueError):
        research.kmlm_risk_statistics({"distributions": {}}, now=NOW, histories={"KMLM": fund, "IVV": bench})


def test_explicit_manual_confirmation_uses_recovered_universe_not_old_targets():
    c = db.connect(":memory:"); db.init_db(c); core.ensure_schema(c)
    old, new = contexts(); ctx.install(c, old); ctx.install(c, new)
    core_budget.set_remaining(c, "2026-11", 20, "ISOLATED-TEST", source="Isolated fixture, not a real purchase", now=NOW)
    cfg = Config(load_env=False)
    result = core_budget.confirm_purchase(cfg, c, "HUBB", 10, 100, "2026-11-26", "TEST-HUBB-ONLY", now=NOW)
    assert result["monthly_budget"]["confirmed_remaining_usd"] == 10
    assert c.execute("SELECT quantity FROM core_ig_qs_ledger WHERE ticker='HUBB'").fetchone()[0] == .1
    assert core_budget.confirm_purchase(cfg, c, "HUBB", 10, 100, "2026-11-26", "TEST-HUBB-ONLY", now=NOW)["duplicate"]
    with pytest.raises(ValueError, match="approved CORE universe"):
        core_budget.confirm_purchase(cfg, c, "GEV", 5, 100, "2026-11-26", "TEST-LEGACY", now=NOW)
    assert c.execute("SELECT COUNT(*) FROM transactions").fetchone()[0] == 0
    c.close()


def test_optional_statistics_failure_keeps_separately_verified_primary_profile(monkeypatch):
    c = db.connect(":memory:"); db.init_db(c); ci.ensure_schema(c)
    profile = {"ticker": "KMLM", "source_url": research.FUND_ISSUERS["KMLM"], "expense_ratio_pct": .9,
        "retrieved_at": NOW.isoformat(), "source_as_of": NOW.date().isoformat(), "strategy_source_span": "Non-equity futures mandate",
        "expense_source_span": "Expense Ratio 0.90%"}
    monkeypatch.setattr(research, "fetch_fund_profile", lambda *a, **k: copy.deepcopy(profile))
    monkeypatch.setattr(research, "fetch_fund_liquidity", lambda *a, **k: {"ticker": "KMLM", "avg_dollar_volume": 16e6})
    def unavailable(*a, **k): raise RuntimeError("Synthetic optional provider outage")
    monkeypatch.setattr(research, "kmlm_risk_statistics", unavailable)
    result = research.collect(Config(load_env=False), c, ["KMLM"], now=NOW, include_news=False, include_fund_holdings=False)
    saved = result["records"]["KMLM"]["fund_official_profile"]
    assert saved["expense_ratio_pct"] == .9 and saved["risk_statistics_error"] == "RuntimeError"
    assert "KMLM.issuer_profile" not in result["source_errors"]
    assert result["records"]["KMLM"]["fund_liquidity"]["avg_dollar_volume"] == 16e6
    c.close()


def test_copilot_uses_latest_current_cycle_not_old_compatibility_journal(monkeypatch):
    c = db.connect(":memory:"); db.init_db(c); core.ensure_schema(c); ci.ensure_schema(c)
    old, new = contexts(); ctx.install(c, old); ctx.install(c, new)
    cfg = Config(load_env=False)
    now = datetime.now(timezone.utc).isoformat()
    card = {"ticker": "IVV", "thesis": {"state": "THESIS_INTACT"},
            "financial_status": "VERIFIED", "critical_gaps": [], "valuation": {}}
    monkeypatch.setattr(ci, "latest_cards", lambda *a: {"IVV": card})
    monkeypatch.setattr(ci, "price_zone", lambda *a, **k: ("FAIR", "Isolated verified role fixture"))
    core.journal(c, {"decisions": [{"ticker": "IVV", "decision_at": "2026-10-01",
        "price": 200, "action": "WATCH", "valuation_state": "DATA_INSUFFICIENT"}]})
    current = {"current_research_observations": {"IVV": {
        "price": 300, "price_as_of": now, "quote_source": "alpaca_iex"}}}
    c.execute("INSERT INTO core_intelligence_runs(job_name,started_at,status,policy_version,details_json) VALUES(?,?,?,?,?)",
              ("test", now, "SUCCESS_NO_CHANGE", ci.POLICY_VERSION, json.dumps(current))); c.commit()
    payload = copilot._compact_context(cfg, c, "Compare $20")
    assert payload["latest_core_decisions"][0]["price"] == 300
    assert [r["ticker"] for r in payload["contribution_contract"]["comparison_candidates"]] == ["IVV"]
    assert "exact_thematic_targets" not in payload["contribution_contract"]["unknowns"]
    rendered = copilot._render_plan(payload["contribution_contract"], "IVV")
    assert "Целевые доли восстановлены" in rendered and "Тематические веса," not in rendered
    c.close()


@pytest.mark.parametrize("margin", [None, .31])
def test_collection_retains_nullable_material_margins_without_false_research_change(monkeypatch, margin):
    c = db.connect(":memory:"); db.init_db(c)
    cfg = Config(load_env=False); cfg.sec_contact_email = ""
    facts = {"filed_at": "2026-11-01", "period_start": "2026-07-01", "period_end": "2026-09-30",
             "period_kind": "quarter", "revenue": 1000, "gross_margin": margin, "operating_margin": margin}
    monkeypatch.setattr(research.sec_companyfacts, "context_for", lambda *a, **k: {"AVGO": facts})
    result = research.collect(cfg, c, ["AVGO"], now=NOW, refresh_sec=False, include_news=False, include_fund_holdings=False)
    record = result["records"]["AVGO"]
    assert "gross_margin" in record["company_facts"] and "operating_margin" in record["company_facts"]
    assert record["company_facts"]["gross_margin"] == margin
    canonical = copy.deepcopy(record)
    canonical["company_facts"].update(gross_margin=margin, operating_margin=margin)
    assert ci.material_fingerprint(record) == ci.material_fingerprint(canonical)
    changed = copy.deepcopy(record); changed["company_facts"]["gross_margin"] = .5
    assert ci.material_fingerprint(record) != ci.material_fingerprint(changed)
    c.close()
