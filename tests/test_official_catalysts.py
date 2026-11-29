from datetime import date
from types import SimpleNamespace

from services import official_catalysts


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def test_federal_award_maps_recipient_and_applies_amount_gate():
    cfg = SimpleNamespace(official_catalysts_cfg={"federal_awards": {
        "enabled": True, "lookback_days": 7, "min_transaction_amount_usd": 500_000,
        "max_results": 10, "recipient_aliases": {"LMT": ["LOCKHEED MARTIN"]},
    }})

    class Session:
        def post(self, *_args, **_kwargs):
            return _Response({"results": [{
                "Award ID": "A1", "Recipient Name": "LOCKHEED MARTIN CORPORATION",
                "Transaction Amount": 2_000_000, "Action Date": "2026-07-13",
                "Awarding Agency": "NASA", "Transaction Description": "SPACE CONTRACT",
                "generated_internal_id": "CONT_A1",
            }]})

    rows = official_catalysts.collect_federal_awards(
        cfg, now=date(2026, 7, 14), session=Session()
    )
    assert rows[0]["ticker"] == "LMT"
    assert rows[0]["eligible"] is True
    assert rows[0]["event_type"] == "federal_contract"


def test_clinical_trial_setback_is_negative():
    cfg = SimpleNamespace(official_catalysts_cfg={"clinical_trials": {
        "enabled": True, "lookback_days": 3, "page_size": 5,
        "sponsors": {"LLY": "Eli Lilly"},
    }})

    class Session:
        def get(self, *_args, **_kwargs):
            return _Response({"studies": [{"hasResults": False, "protocolSection": {
                "identificationModule": {"nctId": "NCT1", "briefTitle": "Trial"},
                "statusModule": {"overallStatus": "TERMINATED",
                                 "lastUpdatePostDateStruct": {"date": "2026-07-13"}},
            }}]})

    rows = official_catalysts.collect_clinical_trials(
        cfg, now=date(2026, 7, 14), session=Session()
    )
    assert rows[0]["event_type"] == "clinical_trial_setback"
    assert rows[0]["sentiment"] == "negative"


def test_sec_dilution_form_is_negative_without_needing_excerpt():
    event_type, eligible, sentiment = official_catalysts._classify_sec_text("424B5", "")
    assert (event_type, eligible, sentiment) == ("dilution", True, "negative")


def test_sec_current_feed_pages_preserve_coverage_and_deduplicate(monkeypatch):
    from services import sec_filings

    cfg = SimpleNamespace(official_catalysts_cfg={"sec": {"feed_count": 205}},
                          sec_contact_email="audit@example.org")
    filings = [sec_filings.SecFiling("AAPL", "1", "Fixture", "8-K", str(i),
                                   "2026-11-23", "https://www.sec.gov/fixture")
               for i in (1, 2)]
    requests = []

    def page(_contact, universe, _forms, *, start, count, session):
        requests.append((start, count, tuple(universe)))
        return {0: filings[:1], 100: filings, 200: []}[start]

    monkeypatch.setattr(sec_filings, "latest_filings", page)
    monkeypatch.setattr(sec_filings, "filing_excerpt", lambda *a, **kw: "")
    result = official_catalysts.collect_sec(cfg, iter(["AAPL"]))
    assert requests == [(0, 100, ("AAPL",)), (100, 100, ("AAPL",)), (200, 5, ("AAPL",))]
    assert [row["accession"] for row in result] == ["1", "2"]
