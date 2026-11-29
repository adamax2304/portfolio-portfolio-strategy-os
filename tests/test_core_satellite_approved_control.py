from datetime import date
from fractions import Fraction

import pytest

from scripts.core_satellite_action_audit import bundle_mark
from scripts.core_satellite_approved_control import crosscheck, gross_index, requests_at_signal, simulate
from scripts.core_satellite_event_fixtures import EVENTS


def test_underweight_uses_budget_and_never_sells_to_reach_target():
    values = {'UNDER': 300., 'OVER': 700.}
    weights = {'UNDER': .5, 'OVER': .5}
    assert requests_at_signal('B', values, weights, 50) == {'UNDER': 50}
    assert requests_at_signal('A', values, weights, 50) == {'UNDER': 25, 'OVER': 25}
    assert values == {'UNDER': 300, 'OVER': 700}


def test_approved_comparison_uses_preceding_close_even_if_fill_reverses_gap():
    dates = ['2024-05-31', '2024-06-03', '2024-06-04']
    marks = {'A': dict(zip(dates, [100, 85, 85])), 'B': dict(zip(dates, [100, 115, 115]))}
    sim = simulate('B', marks, dates, {'A': .5, 'B': .5}, 0)
    assert sim['moves'][0]['signal'] == dates[0]
    assert sim['moves'][0]['allocation_usd'] == {'A': 125, 'B': 125}
    assert sim['net_contributions'] == 250
    assert sim['ending_nav'] == pytest.approx(10250)
    assert sim['period_twr_pct'] == pytest.approx(0)


def test_dividend_gross_normalization_only_changes_on_its_ex_date():
    dates = ['2024-05-31', '2024-06-03', '2024-06-04']
    prices = dict(zip(dates, [100, 98, 99]))
    actual = gross_index(prices, dates, {dates[1]: 2})
    assert actual == {dates[0]: 100, dates[1]: 100, dates[2]: pytest.approx(100 * 99 / 98)}
    with pytest.raises(ValueError, match='calendar'):
        gross_index(prices, dates, {'2024-06-02': 2})


def test_market_checks_never_silently_drop_a_missing_or_disagreeing_symbol():
    dates = ['2024-05-31', '2024-06-03', '2024-06-28']
    b = dict(zip(dates, [100, 101, 105]))
    a = dict(zip(dates, [100, 101, 103]))
    result = crosscheck({'ONE': a, 'TWO': {}}, {'ONE': b, 'TWO': b}, dates, ('ONE', 'TWO'))
    assert result['ONE']['status'] == 'RECONCILIATION_REQUIRED'
    assert result['TWO']['primary_missing'] == 3


def test_organon_entitlement_does_not_create_parent_shares_or_cash():
    day = '2021-06-03'
    prices = {'MRK': {day: 73.91}, 'OGN': {day: 37.0}}
    value, receivable, _ = bundle_mark(EVENTS['OGN'], prices, day)
    assert value == Fraction('77.61') and receivable == 0
    with pytest.raises(ValueError, match='missing raw mark'):
        bundle_mark(EVENTS['OGN'], {'MRK': prices['MRK']}, day)
    with pytest.raises(ValueError, match='not yet effective'):
        EVENTS['OGN'].claim(Fraction(1), date(2021, 6, 2))
