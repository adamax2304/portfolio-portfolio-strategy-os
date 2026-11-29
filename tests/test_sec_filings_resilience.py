from types import SimpleNamespace

import pytest

from services import sec_filings


def test_per_symbol_404_does_not_open_shared_sec_circuit(monkeypatch):
    response = SimpleNamespace(
        status_code=404,
        raise_for_status=lambda: (_ for _ in ()).throw(RuntimeError("404")),
    )
    session = SimpleNamespace(get=lambda *a, **kw: response)
    monkeypatch.setattr(sec_filings, "_consecutive_failures", 4)
    monkeypatch.setattr(sec_filings, "_circuit_open_until", 0.0)

    with pytest.raises(sec_filings.SECResourceUnavailable):
        sec_filings._get(
            session, "https://data.sec.gov/missing", "research@example.org",
            attempts=3,
        )

    assert sec_filings._consecutive_failures == 4
    assert sec_filings._circuit_open_until == 0.0
