"""Read-only audit of starting-cohort marks and a bounded set of official distributions."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from scripts.core_satellite_approved_control import calendar
from scripts.core_satellite_event_fixtures import EVENTS
from scripts.core_satellite_point_in_time import SYMBOLS


CASES = ("ASIX", "GTX", "REZI", "OGN")


def bundle_mark(event, prices, close):
    """Price the entitlement on one observable close; never add it to adjusted returns."""
    marks, cash = event.claim(Fraction(1), date.fromisoformat(close))
    if event.parent_retained:
        marks[event.parent] = marks.get(event.parent, Fraction(0)) + 1
    seen = {ticker: prices.get(ticker, {}).get(close) for ticker in marks}
    if any(v is None or v <= 0 for v in seen.values()):
        raise ValueError(f"missing raw mark for {sorted(k for k, v in seen.items() if not v)} on {close}")
    marked_shares = sum(Fraction(str(seen[ticker])) * qty for ticker, qty in marks.items())
    return marked_shares, cash, seen


def known_case(data, sessions, child):
    e = EVENTS[child]
    close = e.effective.isoformat()
    prev = sessions[sessions.index(close) - 1]
    initial = Fraction(str(data["raw"][e.parent][prev]))
    shares, cash_receivable, cross_marks = bundle_mark(e, data["raw"], close)
    raw_parent = Fraction(str(cross_marks[e.parent]))
    feed = data["all"][e.parent]
    found = Counter()
    for kind, rows in data["events"].items():
        for row in rows:
            if (row.get("ex_date") or row.get("process_date")) == close and e.parent in (
                    row.get("symbol"), row.get("old_symbol"), row.get("source_symbol")):
                found[kind] += 1
    return {"parent": e.parent, "child": child, "previous_session": prev, "regular_close": close,
            "source": e.source, "delivered_per_share": str(dict(e.delivered)[child]),
            "raw_parent_pp": float((raw_parent / initial - 1) * 100),
            "provider_adjusted_pp": (feed[close] / feed[prev] - 1) * 100,
            "raw_parent_plus_child_pp": float(((shares + cash_receivable) / initial - 1) * 100),
            "provider_actions_for_parent": dict(found), "raw_child_close": cross_marks[child],
            "interpretation": "ECONOMIC_ENTITLEMENT_MARK_NOT_REALIZED_CASH_OR_A_B_RETURN"}


def audit(data, asix_price):
    if data["scope"] != "historical" or (data["start"], data["end"]) != ("2016-01-04", "2025-12-31"):
        raise ValueError("wrong starting-basket capture")
    days = calendar(data["start"], data["end"])
    out = {}
    for symbol in (*SYMBOLS, "VT", "BIL"):
        slots = {d: ("FB" if symbol == "META" and d < "2022-06-09" else symbol)
                 for d in days if symbol != "AGN" or d < "2020-05-08"}
        out[symbol] = {"required": len(slots), "missing": [d for d, s in slots.items()
                                                          if d not in data["raw"].get(s, {})]}
    event_data = {**data, "raw": {**data["raw"], "ASIX": {"2016-10-03": asix_price}}}
    return {"scope": "STARTING_BASKET_PRICE_AND_EVENT_DIAGNOSTIC_NOT_A_B",
            "sessions": len(days), "coverage": out,
            "provider_events": {k: len(v) for k, v in data["events"].items()},
            "invalid_marks": {mode: {s: len(v) for s, v in symbols.items()}
                              for mode, symbols in data["invalid_marks"].items()},
            "verified_case_windows": [known_case(event_data, days, case) for case in CASES],
            "a_b_status": "BLOCKED_UNRECONCILED_COMPLETE_CORPORATE_LEDGER"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = audit(json.loads(raw), asix_price=16.41)  # Alpaca SIP raw, ASIX 2016-10-03.
    result["input_sha256"] = sha256(raw).hexdigest()
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
