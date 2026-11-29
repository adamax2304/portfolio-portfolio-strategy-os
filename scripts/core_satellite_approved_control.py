"""Fixed-investment, ex-post IG-QS A/B comparison, independent of production rules."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from datetime import date, timedelta
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path


START, END = "2024-05-01", "2025-12-31"
INITIAL, MONTHLY = 10_000., 250.
MONTHLY_ERROR_LIMIT = .0025
ANNUAL_ERROR_LIMIT = .001
TSM_SOURCE = "https://depositaryreceipts.citi.com/adr/guides/pgm_dispaDivd.aspx?cusip=874039100&pageId=15&subpageID=113"
ETN_SOURCE = "https://www.eaton.com/us/en-us/company/news-insights/news-releases/2025.html"
# Ex-date and gross USD per unit, only for this closed study window.
GROSS_DISTRIBUTIONS = {
    "ETN": {"2024-05-03": .94, "2024-08-05": .94, "2024-11-04": .94, "2025-03-10": 1.04,
            "2025-05-05": 1.04, "2025-08-07": 1.04, "2025-11-06": 1.04},
    "TSM": {"2024-06-13": .539924, "2024-09-12": .624826, "2024-12-12": .608106,
            "2025-03-18": .677693, "2025-06-12": .780305, "2025-09-16": .821965,
            "2025-12-11": .795420},
}


def calendar(start, end):
    import exchange_calendars as xc

    cal = xc.get_calendar("XNYS", start=start, end=str(date.fromisoformat(end) + timedelta(days=3)))
    return [d.date().isoformat() for d in cal.sessions_in_range(start, end)]


def reference_prices(symbols) -> dict:
    import yfinance as yf

    result = {}
    for ticker in sorted(symbols):
        rows = yf.Ticker(ticker).history(start=START, end="2026-01-01", auto_adjust=False, actions=False,
                                         timeout=10, raise_errors=True)
        if rows.empty or rows.index.has_duplicates:
            raise ValueError(f"missing or ambiguous secondary history for {ticker}")
        result[ticker] = {dt.date().isoformat(): float(p) for dt, p in rows["Adj Close"].items()}
        print("secondary", ticker, len(rows), flush=True)
    return result


def crosscheck(a: Mapping, b: Mapping, sessions, universe) -> dict:
    if len(sessions) < 2 or sessions != sorted(set(sessions)):
        raise ValueError("invalid reference sessions")
    month_end = list({s[:7]: s for s in sessions}.values())
    if len(month_end) < 2:
        raise ValueError("need at least two months")
    comparisons = list(dict.fromkeys((sessions[0], *month_end)))
    years = (date.fromisoformat(sessions[-1]) - date.fromisoformat(sessions[0])).days / 365.2425
    check = {}
    for ticker in universe:
        aa, bb = a.get(ticker, {}), b.get(ticker, {})
        expected = set(sessions)
        if any(set(p) != expected or any(not isfinite(x) or x <= 0 for x in p.values()) for p in (aa, bb)):
            check[ticker] = {"status": "MISSING_OR_INVALID_DAILY_MARKS", "primary_missing": len(expected - set(aa)),
                             "secondary_missing": len(expected - set(bb))}
            continue
        end = max((abs(aa[y] / aa[x] - bb[y] / bb[x]), y) for x, y in zip(comparisons, comparisons[1:]))
        ar = abs((aa[sessions[-1]] / aa[sessions[0]]) ** (1 / years)
                 - (bb[sessions[-1]] / bb[sessions[0]]) ** (1 / years))
        check[ticker] = {"status": "VERIFIED_MONTHLY" if end[0] <= MONTHLY_ERROR_LIMIT and ar <= ANNUAL_ERROR_LIMIT
                         else "RECONCILIATION_REQUIRED", "largest_month_gap_pp": 100 * end[0],
                         "largest_gap_date": end[1], "annualized_gap_pp": 100 * ar, "daily_marks": len(aa)}
    return check


def gross_index(raw, sessions, events):
    if (not sessions or set(raw) != set(sessions) or not set(events) <= set(sessions[1:])
            or any(not isfinite(v) or v <= 0 for v in (*raw.values(), *events.values()))):
        raise ValueError("invalid calendar, price or distribution input")
    result = {sessions[0]: raw[sessions[0]]}
    for prev, day in zip(sessions, sessions[1:]):
        denom = raw[prev] - events.get(day, 0.)
        if denom <= 0:
            raise ValueError("gross distribution must be smaller than the prior quotation")
        result[day] = result[prev] * raw[day] / denom
    return result


def verified_gross_basis(data, sessions):
    marks = dict(data["all"])
    for kind, observations in data["events"].items():
        if kind != "cash_dividends" and any(e.get(key) in GROSS_DISTRIBUTIONS for e in observations
                                            for key in ("symbol", "source_symbol", "old_symbol", "new_symbol")):
            raise ValueError("gross normalization only valid for locally verified no-split series")
    for ticker, schedule in GROSS_DISTRIBUTIONS.items():
        marks[ticker] = gross_index(data["raw"][ticker], sessions, schedule)
    return marks


def requests_at_signal(policy, values, weights, budget):
    """Compare only new-money allocation; do not sell to rebalance."""
    if not weights or min(weights.values()) <= 0 or abs(sum(weights.values()) - 1) > 1e-9:
        raise ValueError("weights must total 1")
    if policy == "A":
        return {k: w * budget for k, w in weights.items()}
    if policy != "B" or values.keys() != weights.keys() or budget <= 0:
        raise ValueError("invalid underweight calculation")
    total = fsum(values.values()) + budget
    gaps = {k: max(0., total * w - values[k]) for k, w in weights.items()}
    allocation = {}
    left = budget
    for k in sorted(gaps, key=lambda k: (-gaps[k], k)):
        commit = min(left, gaps[k])
        if commit > 1e-10:
            allocation[k] = commit
            left -= commit
    if abs(fsum(allocation.values()) - budget) > 1e-8:
        raise ValueError("incremental budget was not reconciled")
    return allocation


def simulate(policy, marks, sessions, weights, cost_bps):
    """Use normalized total-return units, not historical broker shares or cash."""
    if len(sessions) < 2 or not isfinite(cost_bps) or not 0 <= cost_bps <= 1000:
        raise ValueError("invalid simulation calendar or transaction cost")
    first, last = sessions[0], sessions[-1]
    scale = 1 + cost_bps / 10_000
    holdings = {k: INITIAL * w / marks[k][first] for k, w in weights.items()}
    moves, start_nav, index, peak, drawdown, fees = [], INITIAL, 1., 1., 0., 0.
    number_deposits = 0
    drift = peak_single = 0.
    nav = start_nav
    for prev, day in zip(sessions, sessions[1:]):
        contribution = MONTHLY if prev[:7] != day[:7] else 0.
        if contribution:
            number_deposits += 1
            before = {k: holdings[k] * marks[k][prev] for k in weights}
            buy = requests_at_signal(policy, before, weights, contribution)
            for k, gross in buy.items():
                net = gross / scale
                holdings[k] += net / marks[k][day]
                fees += gross - net
            moves.append({"signal": prev, "fill": day, "allocation_usd": buy})
        marked = {k: units * marks[k][day] for k, units in holdings.items()}
        finish_nav = fsum(marked.values())
        index *= (finish_nav - contribution) / nav
        peak = max(peak, index)
        drawdown = max(drawdown, 1 - index / peak)
        drift = max(drift, .5 * fsum(abs(marked[k] / finish_nav - w) for k, w in weights.items()))
        peak_single = max(peak_single, max(marked.values()) / finish_nav)
        nav = finish_nav
    years = (date.fromisoformat(last) - date.fromisoformat(first)).days / 365.2425
    return {"starting_nav": start_nav, "ending_nav": nav, "net_contributions": number_deposits * MONTHLY,
            "contribution_count": number_deposits, "num_purchases": sum(len(m["allocation_usd"]) for m in moves),
            "tickets_below_10_usd": sum(0 < v < 10. for m in moves for v in m["allocation_usd"].values()),
            "costs": fees, "annual_twr_pct": 100 * (index ** (1 / years) - 1), "period_twr_pct": 100 * (index - 1),
            "max_drawdown_pct": 100 * drawdown, "max_weight_drift_pct": 100 * drift,
            "max_single_instrument_pct": 100 * peak_single, "moves": moves}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--reference-input", type=Path)
    group.add_argument("--capture-reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--documented-gross", action="store_true", help="ex-post returns with issuer/depositary tie-out")
    args = parser.parse_args()
    if args.output.exists() or (args.capture_reference and args.capture_reference.exists()):
        parser.error("choose a new artifact path")
    raw = args.input.read_bytes()
    data = json.loads(raw)
    weights = {k: v / 100 for k, v in data["targets_percent"].items()}
    if data["scope"] != "approved" or len(weights) != 22 or (data["start"], data["end"]) != (START, END):
        raise ValueError("expected the 22-asset IG-QS reference universe on its registered window")
    schedule = calendar(START, END)
    symbols = sorted({*weights, "VT"})
    if args.reference_input:
        ref = json.loads(args.reference_input.read_bytes())
    else:
        ref = reference_prices(symbols)
        with args.capture_reference.open("x", encoding="utf-8") as out:
            json.dump(ref, out, sort_keys=True)
    marks = verified_gross_basis(data, schedule) if args.documented_gross else data["all"]
    coverage = crosscheck(marks, ref, schedule, symbols)
    blocked = {k: x for k, x in coverage.items() if x["status"] != "VERIFIED_MONTHLY"}
    report = {"scope": "IG_QS_22_EX_POST_FIXED_COMPOSITION_NOT_PRODUCTION_POLICY", "sessions": len(schedule),
              "start": START, "end": END, "targets": weights, "provider_checks": coverage,
              "input_sha256": sha256(raw).hexdigest(), "blocked": sorted(blocked), "runs": {}}
    if args.documented_gross:
        report["return_basis"] = "EX_POST_GROSS_DIVIDEND_REINVESTMENT_NOT_BROKER_LEDGER"
        report["distribution_reconciliations"] = {"ETN": ETN_SOURCE, "TSM": TSM_SOURCE}
    if not blocked:
        for cost in (0, 10, 25):
            report["runs"][str(cost)] = {policy: simulate(policy if policy != "VT" else "A", marks, schedule,
                                                         weights if policy != "VT" else {"VT": 1.}, cost)
                                          for policy in ("A", "B", "VT")}
        report["independent_feed_10_bps"] = {
            k: simulate(k if k != "VT" else "A", ref, schedule, weights if k != "VT" else {"VT": 1.}, 10)
            for k in ("A", "B", "VT")}
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, sort_keys=True, indent=2)
    print("qualified", len(coverage) - len(blocked), "/", len(coverage), "blocked", sorted(blocked), flush=True)


if __name__ == "__main__":
    main()
