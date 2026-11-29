from datetime import datetime, timezone

from services.opportunity_evidence import extract_document_evidence


NOW = datetime(2026, 10, 13, tzinfo=timezone.utc)


def _facts(text):
    return extract_document_evidence("TEST", {
        "source": "SEC", "url": "https://www.sec.gov/example",
        "published_at": "2026-10-11T12:00:00+00:00", "text": text,
    }, now=NOW)["evidence"]


def test_backlog_increased_by_is_delta_not_current_balance():
    facts = _facts("Backlog increased by $1.55 billion after the acquisition.")
    assert not any(row["metric"] == "backlog_current" for row in facts)
    delta = next(row for row in facts if row["metric"] == "backlog_change_amount")
    assert delta["value"] == 1_550_000_000


def test_backlog_stood_at_is_current_balance_not_delta():
    facts = _facts("Total backlog stood at $8.4 billion at quarter end.")
    current = next(row for row in facts if row["metric"] == "backlog_current")
    assert current["value"] == 8_400_000_000
    assert not any(row["metric"] == "backlog_change_amount" for row in facts)


def test_backlog_increased_to_is_current_balance():
    facts = _facts("Backlog increased to $2.7 billion.")
    assert next(row for row in facts if row["metric"] == "backlog_current")["value"] == 2_700_000_000
