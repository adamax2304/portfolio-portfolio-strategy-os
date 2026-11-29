from datetime import date
from fractions import Fraction

import pytest

from scripts.core_satellite_event_fixtures import EVENTS
from scripts.core_satellite_point_in_time import (
    ATTESTED, TAGS, Flow, flows, known_intervals, matched_snapshot, ttm_by_end,
)
from scripts.core_satellite_public_panel import FUNDS, parse_schedules
from scripts.core_satellite_security_windows import FACEBOOK_CLASS_A, SymbolWindow, stitch


def test_parser_reconciles_total_and_uses_continuations_without_collateral():
    data = []
    header = "<tr><th>Security Description</th><th>Shares</th><th>Value</th></tr>"
    for name in FUNDS:
        data.append(f"<div>The {name} Select Sector\n SPDR Fund</div>")
        data.append("<table>" + header + "<tr><td>COMMON STOCKS</td></tr>")
        data.extend(f"<tr><td>Share {i}</td><td>{i}</td><td>${i * 10}</td></tr>" for i in range(1, 9))
        data.append("</table>")
        data.append(f"<div>The {name} Select Sector SPDR Fund SCHEDULE OF INVESTMENTS (continued)</div>")
        data.append("<table>" + header)
        data.extend(f"<tr><td>Share {i}</td><td>{i}</td><td>{i * 10}</td></tr>" for i in range(9, 16))
        data.append("<tr><td>TOTAL COMMON STOCKS</td></tr><tr><td>(Cost $900)</td><td>1,200</td></tr></table>")
        data.append("<table>" + header + "<tr><td>Cash collateral</td><td>4</td><td>$20</td></tr></table>")
    raw = ("<body>" + "".join(data) + "</body>").encode()
    result = parse_schedules(raw)
    assert all(len(v) == 15 and v[0]["name_as_filed"] == "Share 15" for v in result.values())
    with pytest.raises(ValueError, match="original common-stock total"):
        parse_schedules(raw.replace(b"1,200", b"1,201", 1))


def make_flow(start, end, value, filed="2020-11-01", accession="a", tag="test"):
    return Flow(date.fromisoformat(start), date.fromisoformat(end), date.fromisoformat(filed),
                value, accession, 1, tag)


def test_conservative_filing_cutoff_and_conflicting_same_day_values():
    before = make_flow("2019-01-01", "2019-12-31", 100, "2020-02-02")
    revised = make_flow("2019-01-01", "2019-12-31", 99, "2020-02-03")
    collision = make_flow("2019-01-01", "2019-12-31", 98, "2020-02-03", "b")
    assert list(known_intervals([before, revised], date(2020, 2, 3)).values()) == [before]
    assert list(known_intervals([before, revised], date(2020, 2, 4)).values()) == [revised]
    assert not known_intervals([before, revised, collision], date(2020, 2, 4))


def test_cash_flow_annual_bridge_does_not_add_overlapping_ytd():
    annual = make_flow("2019-01-01", "2019-12-31", 100)
    prior_ytd = make_flow("2019-01-01", "2019-09-30", 60)
    latest_ytd = make_flow("2020-01-01", "2020-09-30", 75)
    evidence = ttm_by_end([annual, prior_ytd, latest_ytd], date(2020, 11, 2))
    assert evidence[date(2020, 9, 30)] == (115, (annual, latest_ytd, prior_ytd))
    assert date(2020, 9, 30) not in ttm_by_end([annual, latest_ytd], date(2020, 11, 2))


def test_same_end_and_different_financial_duration_cannot_form_pack():
    annual = make_flow("2019-10-01", "2020-09-30", 100)
    different = make_flow("2019-10-02", "2020-09-30", 10)
    tags = {entries[0]: [annual] for entries in TAGS.values()}
    tags[TAGS["capex"][0]] = [different]
    assert matched_snapshot(tags, date(2020, 11, 2))["status"] == "MISSING_OR_PERIOD_MISMATCH"


def test_exact_issuer_alias_not_a_blanket_capex_replacement():
    (issuer, accession, tag), (target, values) = next(iter(ATTESTED.items()))
    row = {"form": "10-Q", "start": "2015-01-01", "end": "2015-09-30", "filed": "2015-11-02",
           "accn": accession, "val": values["2015"]}
    shape = {"facts": {"us-gaap": {tag: {"units": {"USD": [row, {**row, "accn": "other"}]}}}}}
    got = flows(shape, issuer)[target]
    assert len(got) == 1 and got[0].tag == tag
    assert not flows(shape, issuer + 1)[target]


@pytest.mark.parametrize("name,qty,shares,cash", [
    ("GEHC", 3, {"GEHC": 1}, 0), ("GEV", 4, {"GEV": 1}, 0),
    ("UTX", 2, {"CARR": 2, "OTIS": 1}, 0),
    ("AGN", 10, {"ABBV": Fraction("8.66")}, 1203),
    ("T", 10, {"WBD": Fraction("2.41917")}, 0),
    ("CELG", 10, {"BMY": 10, "BMY.RT": 10}, 500),
])
def test_reconciled_issuer_terms_cannot_be_used_before_effective_date(name, qty, shares, cash):
    event = EVENTS[name]
    assert event.claim(qty, event.effective) == (shares, cash)
    with pytest.raises(ValueError, match="not yet effective"):
        event.claim(qty, date(2016, 1, 4))


def test_real_aplaca_fb_meta_tape_ignores_unrelated_instrument():
    old, change = date(2022, 6, 8), date(2022, 6, 9)
    marks = {"FB": {old: 196.64}, "META": {old: 12.31, change: 184.00}}
    joined = stitch(FACEBOOK_CLASS_A, [old, change], marks)
    assert [r["price"] for r in joined.values()] == [196.64, 184.00]
    del marks["FB"][old]
    with pytest.raises(ValueError, match="missing or invalid FB mark"):
        stitch(FACEBOOK_CLASS_A, [old, change], marks)


def test_refuses_two_valid_tickers_for_same_security_on_same_day():
    date_of_overlap = date(2022, 6, 9)
    uncertain = SymbolWindow("TEST", date_of_overlap, date(2022, 6, 10), "test fixture")
    with pytest.raises(ValueError, match="overlapping identity windows"):
        stitch([*FACEBOOK_CLASS_A, uncertain], [date_of_overlap], {})
