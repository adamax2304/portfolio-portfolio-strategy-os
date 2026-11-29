from services import db, sec_filings, whale_13f


FORM4_BUY = b"""<?xml version="1.0"?>
<ownershipDocument>
  <issuer><issuerTradingSymbol>IONQ</issuerTradingSymbol></issuer>
  <reportingOwner><reportingOwnerId><rptOwnerName>Jane Director</rptOwnerName></reportingOwnerId></reportingOwner>
  <nonDerivativeTable><nonDerivativeTransaction>
    <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
    <transactionAmounts>
      <transactionShares><value>2500</value></transactionShares>
      <transactionPricePerShare><value>12.50</value></transactionPricePerShare>
      <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
    </transactionAmounts>
  </nonDerivativeTransaction></nonDerivativeTable>
</ownershipDocument>"""


def test_form4_parser_extracts_open_market_purchase():
    filing = sec_filings.SecFiling(
        ticker="IONQ", cik="0000000001", company="IonQ", form="4",
        accession="0001-26-000001", filed_at="2026-07-13", index_url="https://sec.test",
    )
    rows = sec_filings.parse_form4_xml(FORM4_BUY, filing)
    assert len(rows) == 1
    assert rows[0]["direction"] == "buy"
    assert rows[0]["shares"] == 2500
    assert rows[0]["value_usd"] == 31_250


def test_13f_reports_changes_not_static_holdings(monkeypatch):
    monkeypatch.setattr(
        sec_filings, "company_submissions",
        lambda *a, **k: {"filings": {"recent": {
            "form": ["13F-HR", "13F-HR"],
            "accessionNumber": ["new", "old"],
            "primaryDocument": ["new.xml", "old.xml"],
            "filingDate": ["2026-05-15", "2026-02-14"],
        }}},
    )

    def holdings(_cik, accession, *_args):
        if accession == "new":
            return {
                "ALB": {"issuer": "ALBEMARLE", "shares": 200, "value_usd": 1200},
                "IONQ": {"issuer": "IONQ", "shares": 150, "value_usd": 1000},
                "RGTI": {"issuer": "RGTI", "shares": 0, "value_usd": 0},
                "QBTS": {"issuer": "QBTS", "shares": 100, "value_usd": 500},
            }
        return {
            "IONQ": {"issuer": "IONQ", "shares": 100, "value_usd": 700},
            "RGTI": {"issuer": "RGTI", "shares": 100, "value_usd": 400},
            "QBTS": {"issuer": "QBTS", "shares": 100, "value_usd": 500},
        }

    monkeypatch.setattr(whale_13f, "_filing_holdings", holdings)
    rows = whale_13f.fetch_institution_changes(
        "1", "Fund", "test@example.com", ["IONQ", "RGTI", "QBTS"]
    )
    assert {(row.ticker, row.direction) for row in rows} == {
        ("ALB", "new_position"), ("IONQ", "increased"), ("RGTI", "exited")
    }
    assert whale_13f.positive_only({row.ticker: [row] for row in rows}).keys() == {"ALB", "IONQ"}


def test_13f_current_values_are_dollars_and_issuer_match_is_token_safe(monkeypatch):
    xml = b"""<informationTable>
      <infoTable><nameOfIssuer>IONQ INC</nameOfIssuer><value>3966950</value>
        <shrsOrPrnAmt><sshPrnamt>137598</sshPrnamt></shrsOrPrnAmt></infoTable>
      <infoTable><nameOfIssuer>IES HOLDINGS INC</nameOfIssuer><value>29310100</value>
        <shrsOrPrnAmt><sshPrnamt>150347</sshPrnamt></shrsOrPrnAmt></infoTable>
    </informationTable>"""

    class Response:
        def __init__(self, *, content=b"", payload=None):
            self.content = content
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def fake_get(url, **_kwargs):
        if url.endswith("index.json"):
            return Response(payload={"directory": {"item": [{"name": "infotable.xml"}]}})
        return Response(content=xml)

    monkeypatch.setattr(whale_13f.requests, "get", fake_get)
    rows = whale_13f._filing_holdings(
        "1", "a", "primary.xml", "test@example.com", {"IONQ", "PLTR"}
    )
    assert rows == {
        "IONQ": {"issuer": "IONQ INC", "value_usd": 3_966_950, "shares": 137_598}
    }
    assert whale_13f.match_ticker("IES HOLDINGS INC") is None


def test_smart_money_storage_deduplicates_fingerprint():
    conn = db.connect(":memory:")
    db.init_db(conn)
    item = {
        "ticker": "IONQ", "source": "sec_form4", "actor": "Jane",
        "event_type": "form4_transaction", "direction": "buy", "shares": 100,
        "delta_shares": 100, "delta_pct": None, "value_usd": 1000,
        "filed_at": "2026-07-13", "accession": "x", "detail": "buy",
        "fingerprint": "fixed",
    }
    assert db.save_smart_money_event(conn, item)[1] is True
    assert db.save_smart_money_event(conn, item)[1] is False
    assert len(db.recent_smart_money_events(conn)) == 1
    conn.close()


def test_positive_13f_scan_is_reconciled_against_same_filing_history():
    conn = db.connect(":memory:")
    db.init_db(conn)
    event = whale_13f.Holding13F(
        actor="Bridgewater Associates", ticker="RKLB", issuer="ROCKET LAB CORP",
        value_usd=100, shares=10, direction="increased", delta_shares=5,
        delta_pct=100, filed_at="2026-05-15", accession="same-accession",
    )
    db.save_smart_money_event(conn, {
        **event.as_dict(), "direction": "reduced", "delta_shares": -20,
        "delta_pct": -66.7, "fingerprint": "stored-negative",
    })
    assert whale_13f.reconcile_positive_with_history(
        conn, {"RKLB": [event]}
    ) == {}
    conn.close()
