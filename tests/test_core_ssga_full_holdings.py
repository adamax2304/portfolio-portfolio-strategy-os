from datetime import datetime, timezone
from io import BytesIO
import zipfile
from types import SimpleNamespace

import pytest
import requests

from app.config import Config
from services import core_ig_qs_research as research
from services import core_intelligence
from services import db


NOW = datetime(2026, 11, 26, tzinfo=timezone.utc)
NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def workbook(*, ticker="XAR", date="24-Nov-2026", weights=None):
    weights = weights if weights is not None else [20, 20, 20, 20, 20]
    strings = ["Ticker Symbol:", ticker, "Holdings:", "As of " + date,
               "Name", "Ticker", "Weight", "Example", "EX"]
    shared = f'<sst xmlns="{NS}">' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>"
    rows = [
        '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>',
        '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2" t="s"><v>3</v></c></row>',
        '<row r="3"><c r="A3" t="s"><v>4</v></c><c r="B3" t="s"><v>5</v></c><c r="C3" t="s"><v>6</v></c></row>',
    ]
    for index, weight in enumerate(weights, 4):
        rows.append(f'<row r="{index}"><c r="A{index}" t="s"><v>7</v></c>'
                    f'<c r="B{index}" t="s"><v>8</v></c><c r="C{index}"><v>{weight}</v></c></row>')
    sheet = f'<worksheet xmlns="{NS}"><sheetData>' + "".join(rows) + "</sheetData></worksheet>"
    out = BytesIO()
    with zipfile.ZipFile(out, "w") as package:
        package.writestr("xl/sharedStrings.xml", shared)
        package.writestr("xl/worksheets/sheet1.xml", sheet)
    return out.getvalue()


def test_full_holdings_identity_date_and_signed_weights():
    result = research.parse_ssga_full_holdings(
        "XAR", workbook(weights=[25, 25, 25, 25.1, -.1]), now=NOW)
    assert result["scope"] == "FULL_HOLDINGS"
    assert result["holding_count"] == 5
    assert result["weight_sum_pct"] == 100
    assert result["holdings"][-1]["weight_pct"] == -.1
    assert len(result["document_sha256"]) == 64


def test_fund_inventory_input_is_complete_or_explicitly_truncated():
    inventory = research.parse_ssga_full_holdings("XAR", workbook(), now=NOW)
    view = research._fund_inventory_agent_view({"fund_holdings": inventory})
    assert view["complete_in_agent_input"] is True
    assert view["holding_count"] == len(view["holdings"]) == 5
    assert view["source_url"] == inventory["source_url"]
    short = research._fund_inventory_agent_view({"fund_holdings": inventory}, limit=2)
    assert short["complete_in_agent_input"] is False
    assert short["holding_count"] == 5 and short["included_count"] == 2
    assert research._fund_inventory_agent_view({"fund_holdings": {"scope": "ISSUER_TOP_HOLDINGS_ONLY"}}) is None


def test_constituent_change_invalidates_research_but_daily_weight_drift_does_not():
    inventory = research.parse_ssga_full_holdings("XAR", workbook(), now=NOW)
    old = {"fund_holdings": inventory}
    changed = {"fund_holdings": {**inventory, "holdings": [
        {**row, "weight_pct": row["weight_pct"] + .001} for row in inventory["holdings"]]}}
    assert core_intelligence.material_fingerprint(old) == core_intelligence.material_fingerprint(changed)
    changed["fund_holdings"]["holdings"][0]["ticker"] = "NEW"
    assert core_intelligence.material_fingerprint(old) != core_intelligence.material_fingerprint(changed)


def test_force_does_not_bypass_an_unreviewed_primary_publication():
    conn = db.connect(":memory:")
    db.init_db(conn)
    due, _, reason = core_intelligence.research_due(
        conn, "MU", {"unreviewed_publications": ["new-filing"]}, force=True)
    assert due is False
    assert reason == "NEW_PRIMARY_PUBLICATION_REQUIRES_EXTRACTION"


def test_source_planner_receives_existing_primary_facts_and_gateway_bundle(monkeypatch):
    cfg = Config(load_env=False)
    conn = db.connect(":memory:")
    db.init_db(conn)
    primary = {"ticker": "MU", "facts": [{"metric": "revenue_guidance", "value": 10,
        "unit": "USD", "period_end": "FY2027Q1", "field_state": "AVAILABLE",
        "source": "https://www.sec.gov/example", "published_at": "2026-10-01"}]}
    monkeypatch.setattr(core_intelligence, "enabled", lambda cfg: True)
    monkeypatch.setattr(core_intelligence, "latest_primary", lambda *args: primary)
    monkeypatch.setattr(core_intelligence, "apply_primary",
                        lambda record, value: {**record, "primary_reconciliation": value})
    monkeypatch.setattr(core_intelligence, "attach_material_evidence",
                        lambda conn, ticker, record: {**record, "material_evidence": []})
    monkeypatch.setattr(core_intelligence, "research_due",
                        lambda conn, ticker, record, force=False: (force, "fp", "test"))
    monkeypatch.setattr(research, "_official_filing_seeds", lambda *args: ([], None))
    observed = {}

    class Runner:
        def run(self, **kwargs):
            observed["payload"] = kwargs["payload"]
            return SimpleNamespace(ok=True, data={"ticker": "MU", "research_requests": [{
                "question": "Find debt", "category": "financials", "missing_fields": ["debt"]}]})

    class Gateway:
        def resolve_agent_requests(self, ticker, bundle, **kwargs):
            observed["bundle"] = bundle
            return {"status": "INSUFFICIENT", "evidence": [], "remaining_gaps": ["debt"]}

    result = research.agent_research(cfg, conn, "MU", {"kind": "EQUITY"},
                                     runner=Runner(), gateway_service=Gateway(), force=True)
    assert observed["payload"]["primary_reconciliation"]["facts"][0]["metric"] == "revenue_guidance"
    assert any(row["metric"] == "revenue_guidance" for row in observed["bundle"]["evidence_registry"])
    assert result["capital_status"] == "WATCH_ONLY"


@pytest.mark.parametrize("content", [
    workbook(ticker="XLV"), workbook(date="01-Oct-2026"),
    workbook(date="27-Nov-2026"), workbook(weights=[10, 10, 10, 10, 10]),
    workbook(weights=[20, 20, 20, 20, "NaN"]), b"not a spreadsheet",
])
def test_bad_inventory_is_rejected(content):
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        research.parse_ssga_full_holdings("XAR", content, now=NOW)


def test_fetch_falls_back_without_claiming_a_full_inventory(monkeypatch):
    class Session:
        def get(self, *args, **kwargs):
            raise requests.Timeout("timeout")

    monkeypatch.setattr(research, "fetch_ssga_top_holdings", lambda *a, **kw: {
        "scope": "ISSUER_TOP_HOLDINGS_ONLY", "top_holdings": [{"name": "test"}]})
    result = research.fetch_ssga_holdings("XAR", now=NOW, session=Session())
    assert result["scope"] == "ISSUER_TOP_HOLDINGS_ONLY"
    assert result["full_inventory_error"] == "Timeout"
