"""Read-only comparison; never migrate, normalize, sell or relabel holdings."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from services import core_budget, core_ig_qs, core_intelligence as ci
from services import core_strategy_context as context

# User's October 15 reference, for comparison only, not a replacement policy.
REFERENCE_TARGETS = dict(RSST=10, VEA=8, VTV=8, IVV=6, GEV=6, ETN=5, PWR=1,
    AVGO=6, TSM=6, ANET=2, MU=1, CIBR=5, BWXT=4, WMB=3, EQIX=3, KKR=4,
    ISRG=4, XLV=3, XAR=2, GLDM=6, SGOV=4, DBMF=3)


def classification(ticker, mode, targets):
    if mode == 'opportunity':
        return 'OPPORTUNITY_POSITION'
    if ticker in core_ig_qs.EXPOSURE_PROXIES:
        return 'PROXY_HOLDING'
    if ticker in targets:
        return 'APPROVED_STRATEGIC_ASSET'
    return 'LEGACY_CORE_HOLDING' if mode == 'core' else 'UNKNOWN_CLASSIFICATION'


def reconcile(cfg, conn, quotes):
    if context.current(conn) is not None:
        cfg = core_ig_qs.current_config(cfg, conn)
        view = context.position_observation(cfg, conn, quotes)
        targets = core_ig_qs.validate(cfg)
        by_ticker = {p["ticker"]: p for p in view["positions"]}
        matrix = []
        for ticker, target in targets.items():
            direct = by_ticker.get(ticker)
            proxies = [p for t, p in by_ticker.items() if core_ig_qs.EXPOSURE_PROXIES.get(t) == ticker]
            sleeve = sum((p.get("market_value") or 0) for p in ([direct] if direct else []) + proxies)
            matrix.append({"ticker": ticker, "approved_target_pct": target["target"],
                           "known_sleeve_market_value_usd": sleeve,
                           "known_positions_weight_pct": 100 * sleeve / view["known_positions_value"] if view["known_positions_value"] else None,
                           "actual_weight_pct": None, "direct_position": direct, "proxy_positions": proxies})
        return {"as_of": ci.stamp(), "context_version": context.current(conn)["version"],
                "reference_source": "Recovered approved project history; no inferred target weights",
                "configured_total_pct": sum(t["target"] for t in targets.values()), "strategic_match": context.weights_complete(context.current(conn)),
                "desired_total_pct": None, "holdings_writes": 0, "automatic_orders": 0,
                "known_positions_value_usd": view["known_positions_value"], "broker_nav_usd": None,
                "broker_cash_usd": None, "user_confirmed_cash_usd": view["cash"], "reconciliation": view["reconciliation"],
                "quantity_basis": "USER_CONFIRMED_QUANTITIES" if view["reconciliation"]["ready"] else "ESTIMATED_REFERENCE_ONLY",
                "matrix": matrix, "canonical_positions": view["positions"], "budget": core_budget.status(conn),
                "historical_holdings": [], "historical_ledger_excluded": True,
                "estimated_quantities_grant_permission": False, "price_and_screenshot_clocks_proven_equal": False}
    targets = core_ig_qs.validate(cfg)
    cards = ci.latest_cards(conn)
    book = core_budget.position_view(conn) if core_budget.configured(conn) else {
        r['ticker']: dict(r) for r in conn.execute('SELECT * FROM core_ig_qs_ledger')}
    legacy = [dict(r) for r in conn.execute('SELECT * FROM holdings ORDER BY id')]
    latest = {r['ticker']: json.loads(r['decision_json']) for r in conn.execute('SELECT * FROM core_ig_qs_journal ORDER BY id')}
    def valued(ticker, holding):
        quote = quotes.get(ticker) or {}
        price = quote.get('price')
        qty = holding.get('quantity')
        cost = qty * holding['avg_price'] if qty is not None and holding.get('avg_price') is not None else None
        return {'ticker': ticker, 'quantity': qty, 'cost_basis_usd': cost,
                'market_value_usd': qty * price if qty is not None and price else None,
                'price': price, 'price_as_of': quote.get('market_as_of') or quote.get('price_as_of'),
                'price_source': quote.get('source'), 'holding_source': holding.get('source'),
                'holding_reconciled_at': holding.get('reconciled_at'),
                'quantity_status': holding.get('quantity_status', 'USER_RECONCILED_RECORD_NOT_CURRENT_BROKER_VERIFICATION')}
    known = [valued(t, h) for t, h in book.items()]
    known_value = sum(r['market_value_usd'] or 0 for r in known)
    matrix = []
    for ticker, target in targets.items():
        exact = book.get(ticker)
        proxy_tickers = [p for p, sleeve in core_ig_qs.EXPOSURE_PROXIES.items() if sleeve == ticker and p in book]
        position = valued(ticker, exact) if exact else None
        proxies = [valued(p, book[p]) for p in proxy_tickers]
        value = sum(p['market_value_usd'] or 0 for p in ([position] if position else []) + proxies)
        matrix.append({'ticker': ticker, 'approved_target_pct': REFERENCE_TARGETS.get(ticker),
            'configured_target_pct': target.get('target'), 'desired_pct': latest.get(ticker, {}).get('current_desired_pct'),
            'desired_as_of': latest.get(ticker, {}).get('decision_at'), 'direct_position': position,
            'proxy_positions': proxies, 'recorded_quantity': position['quantity'] if position else None,
            'direct_quantity_state': 'RECORDED' if exact else 'NO_CURRENT_LEDGER_ROW_NOT_BROKER_ZERO',
            'known_sleeve_market_value_usd': value if position or proxies else None,
            'actual_weight_pct': None, 'actual_weight_basis': 'UNKNOWN_FULL_BROKER_NAV_AND_CASH',
            'known_positions_weight_pct': 100 * value / known_value if known_value and (position or proxies) else None,
            'known_positions_weight_basis': 'WEIGHT_WITHIN_KNOWN_POSITIONS_ONLY',
            'in_card_registry': ticker in cards, 'in_research_universe': ticker in targets,
            'accumulation_universe_enabled': ci.enabled(cfg),
            'current_action': latest.get(ticker, {}).get('action'),
            'current_eligibility_gaps': latest.get(ticker, {}).get('blocking_data_gaps'),
            'target_match': REFERENCE_TARGETS.get(ticker) == target.get('target')})
    for row in legacy:
        ticker = row['ticker']
        row.update(valued(ticker, row))
        row.update(classification=classification(ticker, row['mode'], targets),
            strategic_target_pct=targets.get(ticker, {}).get('target'),
            strategic_target_state='PRESENT' if ticker in targets else 'ABSENT_NOT_ZERO',
            mapped_sleeve=core_ig_qs.EXPOSURE_PROXIES.get(ticker),
            legacy_sector_target_pct=(cfg.strategy.get('target_allocations') or {}).get(row.get('sector')),
            desired_pct=latest.get(ticker, {}).get('current_desired_pct'), actual_weight_pct=None,
            ownership_current_status='HISTORICAL_HOLDINGS_ROW_NOT_CURRENT_BROKER_PROOF',
            new_core_purchases_enabled=ticker in targets,
            approval_needed_for_reclassification=ticker not in targets and ticker not in core_ig_qs.EXPOSURE_PROXIES)
    return {'as_of': ci.stamp(), 'reference_source': 'User October 15 final closure section 8.2; comparison-only reference',
        'configuration_source': 'data/strategy.yaml:core_ig_qs.targets',
        'holdings_source': 'core_ig_qs_ledger + provisional overlay; holdings retained separately',
        'reference_total_pct': sum(REFERENCE_TARGETS.values()),
        'configured_total_pct': sum(t['target'] for t in targets.values()),
        'desired_total_pct': sum(r['desired_pct'] for r in matrix) if all(r['desired_pct'] is not None for r in matrix) else None,
        'missing_configured': sorted(set(REFERENCE_TARGETS) - set(targets)),
        'extra_configured': sorted(set(targets) - set(REFERENCE_TARGETS)),
        'strategic_match': set(targets) == set(REFERENCE_TARGETS) and all(r['target_match'] for r in matrix),
        'known_positions_value_usd': known_value, 'broker_nav_usd': None, 'broker_cash_usd': None,
        'matrix': matrix, 'canonical_positions': known, 'historical_holdings': legacy,
        'extra_or_proxy_rows': [r for r in legacy if r['ticker'] not in targets],
        'duplicate_legacy_tickers': sorted({r['ticker'] for r in legacy if sum(x['ticker'] == r['ticker'] for x in legacy) > 1}),
        'budget': core_budget.status(conn), 'holdings_writes': 0, 'automatic_orders': 0}


def markdown_reports(report):
    if "context_version" in report:
        lines = ["# CORE Current Account And Planning Estimates", "", report["context_version"], "",
                 "Estimates are not broker quantities or purchase authority. Screenshot values are not current NAV; budget is not cash.", "",
                 "| Ticker | Observed/Marked Value USD | Confirmed Quantity | Estimated Quantity | Weight Within Positions % |",
                 "| --- | ---: | ---: | ---: | ---: |"]
        for p in report["canonical_positions"]:
            lines.append(f"| {p['ticker']} | {p['market_value']} | {p['quantity']} | {p['estimated_quantity']} | {p['known_positions_weight_pct']:.4f} |")
        lines += ["", f"Known positions total: ${report['known_positions_value_usd']:.2f}. Broker NAV and cash are not inferred.",
                  "GLD maps once to GLDM; XAR remains legacy observation-only. No automatic sale."]
        return '\n'.join(lines) + '\n', "# Legacy Ledger\n\nExcluded from the current account view; original history remains preserved.\n"
    def fmt(value):
        return 'UNKNOWN' if value is None else str(round(value, 8)) if isinstance(value, float) else str(value)
    rows = ['# CORE: Approved, Configured and Recorded Portfolios', '',
        'October 15 reference is comparison-only. No original standalone signed master document was found in this repository; no approval history is invented. Current user reference, retained Phase 0 evidence and protected configuration agree.', '',
        'A = 22 approved destination sleeves. B = active YAML. C = separately reconciled ledger. Historical holdings are NOT added to C. Missing rows are not proven broker zero. All actual brokerage weights remain UNKNOWN because full NAV/cash are unverified.', '',
        '| Ticker | Approved % | Configured % | Desired % | Known Holding | Actual Weight | Match / Issue |',
        '|---|---:|---:|---:|---|---|---|']
    for r in report['matrix']:
        p = r['direct_position']
        holding = f"{fmt(p['quantity'])} shares; cost ${fmt(p['cost_basis_usd'])}" if p else 'NO CURRENT LEDGER ROW'
        if r['proxy_positions']:
            holding += '; proxy ' + ', '.join(p['ticker'] + ' ' + fmt(p['quantity']) for p in r['proxy_positions'])
        rows.append(f"| {r['ticker']} | {fmt(r['approved_target_pct'])} | {fmt(r['configured_target_pct'])} | {fmt(r['desired_pct'])} | {holding} | UNKNOWN | {'MATCH' if r['target_match'] else 'MISMATCH'}; {r['current_action']} |")
    rows += ['', f"Totals: approved {report['reference_total_pct']}%; configured {report['configured_total_pct']}%; desired {report['desired_total_pct']}%. Strategic match: {report['strategic_match']}.",
        '', '## Field-Level Evidence', '',
        '| Ticker | Direct Quantity | Proxy | Known Sleeve Value USD | Known-Positions-Only % | Card / Research | Sources |',
        '|---|---:|---|---:|---:|---|---|']
    for r in report['matrix']:
        positions = ([r['direct_position']] if r['direct_position'] else []) + r['proxy_positions']
        refs = '; '.join(f"{p['ticker']}: {p['holding_reconciled_at']}; price {p['price_as_of']} ({p['price_source']})" for p in positions) or 'no direct recorded position'
        rows.append(f"| {r['ticker']} | {fmt(r['recorded_quantity'])} | {','.join(p['ticker'] for p in r['proxy_positions']) or 'NONE'} | {fmt(r['known_sleeve_market_value_usd'])} | {fmt(r['known_positions_weight_pct'])} | {r['in_card_registry']} / {r['in_research_universe']} | {refs} |")
    rows += ['', 'Desired weights and actions come from the latest dated journal per ticker; exact timestamps, source descriptions, quantities, costs and zero/absent fields are retained in reports/core_portfolio_reconciliation_20261015.json. Known-position percentages are not brokerage-wide weights. No uninvested contribution enters this denominator.',
        '', 'GLD quantities/cost belong to GLD, mapped once to the GLDM economic sleeve. New recommendations use GLDM. Five approved sleeves lack a direct or proxy ledger row: RSST, IVV, ANET, MU, SGOV. This is not authority to manufacture positions or delete historical rows.']
    extras = ['# CORE: Historical, Unassigned and Proxy Records', '',
        'Historical holdings are records, not proof that these assets are still owned. They are excluded from the current IG-QS allocation/risk book unless separately reconciled. No records were sold, deleted, migrated or assigned new weights.', '',
        '| Ticker | Quantity | Current Record Classification | Strategic Target | Why Unassigned | Proposed Treatment | Approval Needed |',
        '|---|---:|---|---|---|---|---|']
    for r in report['extra_or_proxy_rows']:
        proxy = r['classification'] == 'PROXY_HOLDING'
        why = 'GLDM sleeve proxy; not a direct GLD target' if proxy else 'Opportunity, closed quantity zero' if r['classification'] == 'OPPORTUNITY_POSITION' else 'Retired v3.3 record, absent from approved IG-QS'
        treatment = 'Keep GLD identity; map exposure once; new buys GLDM' if proxy else 'Retain history; exclude new CORE purchases; ownership/status reconciliation if needed'
        extras.append(f"| {r['ticker']} | {fmt(r['quantity'])} | {r['classification']} ({r['status']}) | ABSENT / NULL, not 0 | {why} | {treatment} | {'No for existing proxy' if proxy else 'Yes for any ownership/classification change'} |")
    extras += ['', '## Full Historical Rows', '',
        '| Ticker | Recorded Quantity | Historical Cost USD | Marked Value USD | Current IG-QS Target | Old Sector Target | Canonical Ledger Overlap |',
        '|---|---:|---:|---:|---|---|---|']
    current = {r['ticker'] for r in report['canonical_positions']}
    for r in report['historical_holdings']:
        extras.append(f"| {r['ticker']} | {fmt(r['quantity'])} | {fmt(r['cost_basis_usd'])} | {fmt(r['market_value_usd'])} | {fmt(r['strategic_target_pct'])} | {fmt(r['legacy_sector_target_pct'])} | {r['ticker'] in current} |")
    extras += ['', 'NULL means no current IG-QS target entry. An explicit old sector target of 0 (e.g. KBE financials / IVV broad-index legacy sector) is retained as historical metadata, never substituted for the approved ticker target. RKLB remains opportunity/closed/zero in the legacy table, not a live strategic holding. FCX is planned/zero, not a current purchased position. All actual brokerage weights are UNKNOWN; duplicate population rows are not summed.']
    return '\n'.join(rows) + '\n', '\n'.join(extras) + '\n'


def main():
    from app.config import Config
    from services.prices import PriceProvider
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--markdown-dir', type=Path)
    parser.add_argument('--confirm-account', type=Path, help='Explicit complete user-confirmed quantities/cash JSON; never an estimate report')
    parser.add_argument('--operation-id', help='Required unique/idempotent identifier for explicit reconciliation')
    args = parser.parse_args()
    cfg = Config()
    conn = (sqlite3.connect(cfg.db_path) if args.confirm_account else
            sqlite3.connect(Path(cfg.db_path).resolve().as_uri() + '?mode=ro', uri=True))
    conn.row_factory = sqlite3.Row
    if args.confirm_account:
        if not args.operation_id:
            parser.error('--confirm-account requires --operation-id')
        context.reconcile_account(conn, json.loads(args.confirm_account.read_text(encoding='utf-8')), operation_id=args.operation_id)
    current = context.current(conn)
    tickers = (current.get('observed_tickers_from_user_photos') or []) if current else sorted(set(core_ig_qs.validate(cfg)) | {r[0] for r in conn.execute('SELECT ticker FROM holdings WHERE quantity>0')} | set(core_ig_qs.EXPOSURE_PROXIES))
    provider = PriceProvider(cfg.alpha_vantage_key, cfg.cache_ttl_hours, cfg=cfg)
    raw = provider.get_quotes(tickers, use_cache=False)
    result = reconcile(cfg, conn, {t: q.as_dict() if hasattr(q, 'as_dict') else dict(q) for t, q in raw.items()})
    conn.close()
    args.output.write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')
    if args.markdown_dir:
        for name, content in zip(('CORE_STRATEGIC_VS_SYSTEM_PORTFOLIO_RECONCILIATION.md', 'CORE_UNASSIGNED_AND_LEGACY_HOLDINGS.md'), markdown_reports(result)):
            (args.markdown_dir / name).write_text(content, encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('as_of', 'strategic_match', 'configured_total_pct', 'desired_total_pct', 'holdings_writes')}))


if __name__ == '__main__':
    main()
