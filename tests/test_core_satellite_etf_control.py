from copy import deepcopy

import pytest

from scripts.core_satellite_etf_control import (
    SECTORS, SYMBOLS, confirm_vt_benchmark, signal_allocation, simulate, statistics, validate_prices,
)


DAYS = ("2011-12-30", "2012-01-03", "2012-01-31", "2012-02-01", "2012-02-29")


def marks():
    return {s: dict.fromkeys(DAYS, 100.) for s in SYMBOLS}


def month_end(data):
    return {s: {d: data[s][d] for d in DAYS[::2]} for s in SYMBOLS}


def test_crosscheck_allows_different_absolute_adjustment_anchors():
    data = marks()
    data["XLK"][DAYS[-1]] = 125.
    reference = {s: {d: p / 3 for d, p in k.items()} for s, k in month_end(data).items()}
    summary = validate_prices(data, reference, DAYS)
    assert summary["XLK"]["monthly_returns"] == 2
    assert summary["XLK"]["largest_month_difference_pp"] == pytest.approx(0)


def test_rejects_missing_session_and_missing_independent_month():
    data = marks()
    reference = month_end(data)
    del data["XLE"][DAYS[1]]
    with pytest.raises(ValueError, match="XLE: missing=1"):
        validate_prices(data, reference, DAYS)
    data = marks()
    del reference["XLE"][DAYS[-1]]
    with pytest.raises(ValueError, match="independent month-end calendar mismatch"):
        validate_prices(data, reference, DAYS)


def test_rejects_unexplained_adjustment_shift():
    data = marks()
    data["XLK"][DAYS[-1]] = 50
    with pytest.raises(ValueError, match="XLK: second feed disagrees"):
        validate_prices(data, month_end(marks()), DAYS)


def test_distribution_changes_with_measured_underweight_not_with_fees():
    values = dict.fromkeys(SECTORS, 500.)
    values["XLE"] = 250.
    assert signal_allocation("A", values, 0., 30.) == dict.fromkeys(SECTORS, 5.)
    assert signal_allocation("B", values, 0., 30.)["XLE"] == 30.


@pytest.mark.parametrize("policy", ["A", "B", "VT"])
def test_equal_cashflows_and_value_on_flat_market(policy):
    sim = simulate(policy, marks(), DAYS, 10.)
    assert len(sim["ledger"]) == 2
    assert all(row["gross_buys"]["VT"] == (100. if policy == "VT" else 70.) for row in sim["ledger"])
    assert sim["history"][-1]["deposits"] == 200
    assert sim["history"][-1]["costs"] == pytest.approx(200 - 200 / 1.001)
    assert sim["history"][-1]["nav"] == pytest.approx(10_000 + 200 / 1.001)


def test_first_session_close_changes_cap_but_cannot_change_signal_ranking():
    data = marks()
    bumped = deepcopy(data)
    bumped["XLK"][DAYS[1]] = 300.
    unchanged = simulate("A", data, DAYS, 0.)["ledger"][0]
    changed = simulate("A", bumped, DAYS, 0.)["ledger"][0]
    assert unchanged["signal_date"] == changed["signal_date"] == DAYS[0]
    assert unchanged["reference_requests"] == changed["reference_requests"]
    assert changed["gross_buys"]["XLK"] == 0.
    assert changed["gross_buys"]["BIL"] == 5.
    assert changed["gross_buys"]["XLE"] == 5.


def test_drawdown_uses_unit_series_not_balance_with_external_contributions():
    data = marks()
    for d in DAYS[1:]:
        data["VT"][d] = 50.
    history = simulate("VT", data, DAYS, 0.)["history"]
    state = statistics(history, DAYS[0], DAYS[-1])
    assert state["max_drawdown_pct"] == pytest.approx(50.)
    assert state["ending_nav_usd"] == pytest.approx(5_200.)
    assert state["net_contributions_usd"] == 200.


def test_issuer_return_crosscheck_is_separate_from_matching_quote_providers():
    vt = {"VT": {"2015-12-31": 1., "2025-12-31": (1. + .1177) ** 10}}
    assert confirm_vt_benchmark(vt)["calculated_pct"] == pytest.approx(11.77)
    vt["VT"]["2025-12-31"] = 1.5
    with pytest.raises(ValueError, match="VT differs from issuer"):
        confirm_vt_benchmark(vt)
