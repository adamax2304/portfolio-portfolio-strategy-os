from datetime import date
from fractions import Fraction
from itertools import product

import pytest

from scripts.core_satellite_filing_recovery import (
    OIL_PROPERTIES, OTHER_PP_AND_E, PRODUCTIVE, extend_panel, reconcile, statement_path,
)
from scripts.core_satellite_event_fixtures import EVENTS
from scripts.core_satellite_fund_identity import IdentityAttestation, XLE_2019_ALIASES, match_issuer_lines, rank_bounds, read_nport
from scripts.core_satellite_point_in_time import CAPEX, TAGS, Flow, bridge_home_depot_revenue, known_intervals
from scripts.core_satellite_security_windows import BAKER_HUGHES_CLASS_A_2019, stitch


def flow(tag, value, *, start=date(2024, 1, 1), issuer=821189, acc="0000821189-25-000011"):
    return Flow(start, date(2024, 12, 31), date(2025, 2, 28), value, acc, issuer, tag)


def statement(*items, period=12):
    return (f'<table class="report"><tr><th>Statement USD ($) $ in Millions</th><th>{period} Months Ended</th></tr>'
            '<tr><th>Dec. 31, 2024</th></tr>' + ''.join(
                f'<tr><td><a onclick="def(\'defref_us-gaap_{tag}\')">{label}</a></td>'
                f'<td class="num">{shown}</td></tr>' for tag, label, shown in items
            ) + '</table>').encode()


def test_selected_capex_can_survive_cash_balance_presented_twice():
    source = statement((PRODUCTIVE, 'Capital Expenditures, net of non-cash capital expenditures', '(1,503)'),
                       ('Cash', 'Beginning cash', '10'), ('Cash', 'Ending cash', '13'))
    raw = flow(PRODUCTIVE, 1_503_000_000.)
    out = reconcile({PRODUCTIVE: [raw]}, (r'Capital Expenditures\b.*',), url='sec-source', body=source)
    assert len(out) == 1 and out[0].tag == CAPEX and out[0].value == raw.value
    assert out[0].verification['components'][0]['tag'] == PRODUCTIVE
    assert not known_intervals(out, raw.filed)
    assert known_intervals(out, date(2025, 3, 1))[(raw.start, raw.end)] == out[0]


def test_disjoint_eog_cash_line_items_sum_with_rounding_and_provenance():
    body = statement((OIL_PROPERTIES, 'Additions to Oil and Gas Properties', '(5,353)'),
                     (OTHER_PP_AND_E, 'Additions to Other Property, Plant and Equipment', '(1,019)'))
    f = flow(OIL_PROPERTIES, 5_353_100_000)
    g = flow(OTHER_PP_AND_E, 1_019_200_000)
    rows = {OIL_PROPERTIES: [f], OTHER_PP_AND_E: [g]}
    labels = ('Additions to Oil and Gas Properties', 'Additions to Other Property, Plant and Equipment')
    [result] = reconcile(rows, labels, url='sec-source', body=body)
    assert result.value == 6_372_300_000
    assert result.verification['components'][1]['rendered_usd'] == 1_019_000_000
    rows[OTHER_PP_AND_E] = [flow(OTHER_PP_AND_E, g.value, acc='not-the-same-filing')]
    assert reconcile(rows, labels, url='sec-source', body=body) == []
    rows[OTHER_PP_AND_E] = [flow(OTHER_PP_AND_E, g.value - 1_000_000)]
    assert reconcile(rows, labels, url='sec-source', body=body) == []


@pytest.mark.parametrize('period,price,label', ((3, '(100)', 'Capital expenditures'),
                                                (12, '100', 'Capital expenditures'),
                                                (12, '', 'Capital expenditures'),
                                                (12, '(100)', 'Noncash capital expenditures')))
def test_recovery_rejects_wrong_period_sign_blank_or_label(period, price, label):
    body = statement((PRODUCTIVE, label, price), period=period)
    assert not reconcile({PRODUCTIVE: [flow(PRODUCTIVE, 100_000_000)]},
                         (r'Capital expenditures\b.*',), url='src', body=body)


def test_old_summary_without_menu_category_and_with_a_parenthetical():
    summary = b'''<FilingSummary><MyReports>
      <Report><ShortName>Consolidated Statements of Cash Flows (Unaudited)</ShortName><HtmlFileName>R6.htm</HtmlFileName></Report>
      <Report><ShortName>Consolidated Statements of Cash Flows (Parenthetical)</ShortName><HtmlFileName>R7.htm</HtmlFileName></Report>
      </MyReports></FilingSummary>'''
    assert statement_path(summary) == 'R6.htm'


def test_legacy_cashflow_footnote_width_and_hidden_tag_preserve_amount():
    body = b'''<table class="report">
      <tr><th>Statement (USD $)<br>In Millions, unless otherwise specified</th><th colspan="2">12 Months Ended</th></tr>
      <tr><th colspan="2">Dec. 31, 2024</th></tr>
      <tr><td><a onclick="show(this, 'defref_us-gaap_PaymentsToAcquireProductiveAssets')">Capital Expenditures</a></td>
        <td class="num"><a title="tag">(1,503)</a><span style="display: none;">us-gaap-PaymentsToAcquireProductiveAssets</span></td>
        <td class="fn">[1]</td></tr></table>'''
    rows = {PRODUCTIVE: [flow(PRODUCTIVE, 1_503_000_000)]}
    [fact] = reconcile(rows, ('Capital Expenditures',), url='sec-source', body=body)
    assert fact.value == 1_503_000_000


def test_nport_validates_fund_and_date_and_ignores_non_cash_equity():
    xml = b'''<edgarSubmission xmlns="http://www.sec.gov/edgar/nport"><formData>
      <genInfo><regCik>0001064641</regCik><repPdDate>2024-09-30</repPdDate>
        <seriesName>The Technology Select Sector SPDR Fund</seriesName></genInfo>
      <invstOrSecs><invstOrSec><assetCat>EC</assetCat><units>NS</units><curCd>USD</curCd><payoffProfile>Long</payoffProfile>
        <name>Issuer</name><title>A</title><cusip>123456780</cusip><lei>12345678901234567890</lei>
        <balance>100.000</balance><valUSD>501.49</valUSD></invstOrSec>
        <invstOrSec><assetCat>DBT</assetCat></invstOrSec></invstOrSecs>
      </formData></edgarSubmission>'''
    fund, [row] = read_nport(xml, '2024-09-30')
    assert fund == 'XLK' and row['value_usd'] == '501.49'
    with pytest.raises(ValueError, match='date differs'):
        read_nport(xml, '2023-09-30')


def test_nport_both_classes_use_one_issuer_slot_and_no_rank_if_unresolved():
    ncsr = [{'name_as_filed': 'Issuer A', 'shares': 100, 'value_usd': 501},
            {'name_as_filed': 'Issuer C', 'shares': 50, 'value_usd': 241}]
    nport = [{'name': 'Issuer', 'title': 'Issuer A', 'shares': 200, 'value_usd': '1002.98',
              'lei': '12345678901234567890', 'cusip': '123456780'},
             {'name': 'Issuer', 'title': 'Issuer C', 'shares': 50, 'value_usd': '240.50',
              'lei': '12345678901234567890', 'cusip': '123456781'}]
    got = match_issuer_lines(ncsr, nport, pool_size=1)
    assert got['matched_cusips'] == 2 and got['resolved_issuer_lines'] == 2
    assert got['issuer_groups'][0]['fund_value_usd'] == 742 and len(got['issuer_groups']) == 1
    assert got['ranked_issuer_shortlist'] == ['12345678901234567890']
    assert match_issuer_lines(ncsr, nport[:1], pool_size=1)['ranked_issuer_shortlist'] == []
    ambiguous = [{**nport[0], 'cusip': '123456782'}, *nport]
    assert match_issuer_lines(ncsr, ambiguous, pool_size=1)['unresolved'][0]['reason'] == 'AMBIGUOUS_LABEL_AND_MARK'
    wrong_class = [{**nport[0], 'title': 'Issuer B'}, nport[1]]
    assert match_issuer_lines(ncsr, wrong_class, pool_size=1)['unresolved'][0]['reason'] == 'LABEL_MISMATCH'


def test_nvda_raw_cash_equity_close_and_split_preserve_economic_value():
    e = EVENTS['NVDA_SPLIT']
    with pytest.raises(ValueError, match='not yet effective'):
        e.claim(Fraction(1), date(2024, 6, 7))
    added, cash = e.claim(Fraction(1), date(2024, 6, 10))
    assert e.parent_retained and added == {'NVDA': 9} and cash == 0
    old_mark, new_mark = Fraction('1208.88'), Fraction('121.79')
    assert (1 + added['NVDA']) * new_mark == Fraction('1217.90')
    assert 0 < ((1 + added['NVDA']) * new_mark / old_mark - 1) < Fraction(1, 100)


def test_incremental_recovery_rejects_changed_cutoff_and_preserves_other_issuers():
    scope = 'STARTING_COHORT_FLOW_COVERAGE_NOT_FULL_ELIGIBILITY'
    timing = {'purchase_session': '2020-01-02', 'strict_filed_before': '2019-12-31'}
    before = {'scope': scope, 'securities': [{'symbol': 'HD', 'periods': []},
                                            {'symbol': 'T', 'periods': [timing], 'complete_count': 0}]}
    now = {'scope': scope, 'securities': [{'symbol': 'T', 'periods': [timing], 'complete_count': 1}]}
    updated = extend_panel(before, now, [{'symbol': 'T'}], 'hash')
    assert updated['securities'] == [before['securities'][0], now['securities'][0]]
    assert updated['updated_symbols'] == ['T']
    assert before['securities'][1]['complete_count'] == 0
    now['securities'][0]['periods'] = [{**timing, 'strict_filed_before': '2020-01-01'}]
    with pytest.raises(ValueError, match='calendar changed'):
        extend_panel(before, now, [], 'hash')


def test_rank_bounds_allow_new_issuers_and_ties_but_cannot_overclaim():
    candidates = {'A': 15, 'B': 9, 'C': 8, 'D': 4}
    groups = [{'lei': k, 'fund_value_usd': v} for k, v in candidates.items()]
    extra = [2, 3]
    outcome = rank_bounds(groups, [{'value_usd': x} for x in extra], pool_size=2)
    assert outcome['bounded_top_members'] == [{'issuer_key': 'A', 'known_value_usd': 15, 'worst_possible_rank': 1}]
    for ways in product('ABCDXY', repeat=len(extra)):
        actual = {**candidates, 'X': 0, 'Y': 0}
        for issuer, amount in zip(ways, extra, strict=True):
            actual[issuer] += amount
        for i in outcome['bounded_top_members']:
            rank = 1 + sum(v >= actual[i['issuer_key']] for k, v in actual.items() if k != i['issuer_key'])
            assert rank <= i['worst_possible_rank']
    one = rank_bounds([{'lei': 'A', 'fund_value_usd': 5}], [{'value_usd': 5}], pool_size=1)
    assert not one['bounded_top_members']


def test_hd_transition_uses_disclosed_legacy_amount_only_after_original_filing():
    modern, _, legacy = TAGS['revenue']
    raw = Flow(date(2018, 1, 29), date(2018, 10, 28), date(2018, 11, 20), 81_712_000_000.,
               '0000354950-18-000065', 354950, modern)
    out = {modern: [raw], legacy: []}
    bridge_home_depot_revenue(out)
    [f] = out[legacy]
    assert f.value == 81_582_000_000. and f.tag == legacy
    assert f.verification['adoption_impact_usd'] == raw.value - f.value
    assert not known_intervals(out[legacy], raw.filed)
    assert known_intervals(out[legacy], date(2018, 11, 21))[(raw.start, raw.end)] == f


def test_security_attestation_preserves_but_does_not_use_incorrect_affiliate_lei():
    ncsr = [{'name_as_filed': 'Parent', 'shares': 1, 'value_usd': 21}]
    affiliate = '12345678901234567890'
    nport = [{'title': 'Parent affiliate LLC', 'cusip': '123456780', 'lei': affiliate, 'name': 'Parent',
              'shares': 10, 'value_usd': '210.00'}]
    assert not match_issuer_lines(ncsr, nport, pool_size=1)['ranked_issuer_shortlist']
    alias = {'Parent': IdentityAttestation('123456780', 'Parent affiliate LLC', 'CIK:0001701605', 'src')}
    x = match_issuer_lines(ncsr, nport, pool_size=1, aliases=alias)
    assert x['ranked_issuer_shortlist'] == ['CIK:0001701605']
    assert x['matched_lines'][0]['nport_reported_lei'] == affiliate
    assert x['matched_lines'][0]['lei'] is None
    nport[0]['cusip'] = '123456781'
    assert not match_issuer_lines(ncsr, nport, pool_size=1, aliases=alias)['matched_lines']


def test_baker_hughes_quote_uses_only_ticker_valid_on_its_session():
    before, after = date(2019, 10, 17), date(2019, 10, 18)
    marks = {'BHGE': {before: 22.08}, 'BKR': {after: 21.77}}
    stitched = stitch(BAKER_HUGHES_CLASS_A_2019, [before, after], marks)
    assert stitched[before]['symbol'] == 'BHGE' and stitched[after]['symbol'] == 'BKR'
    with pytest.raises(ValueError, match='missing or invalid BHGE mark'):
        stitch(BAKER_HUGHES_CLASS_A_2019, [before], {'BKR': {before: 22.08}})


def test_baker_hughes_mark_within_one_reported_dollar_only_with_independent_close():
    label = 'Baker Hughes a GE Co.'
    rows = [{'name_as_filed': label, 'shares': 6339967, 'value_usd': 147087235}]
    xml = [{'name': label, 'title': 'Baker Hughes a GE Co LLC', 'shares': 6467467,
            'value_usd': '150045234.40', 'cusip': '05722G100', 'lei': '549300XU3XH6F05YEQ93'}]
    assert match_issuer_lines(rows, xml, aliases=XLE_2019_ALIASES)['matched_cusips'] == 1
    rows[0]['value_usd'] += 1
    assert match_issuer_lines(rows, xml, aliases=XLE_2019_ALIASES)['matched_cusips'] == 0
