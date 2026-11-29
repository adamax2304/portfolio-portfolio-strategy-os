"""ETF-only research control. Never imports the app or opens its database."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import date
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path


SECTORS = ("XLK", "XLI", "XLV", "XLP", "XLY", "XLE")
SYMBOLS = ("VT", "BIL", *SECTORS)
START_MARK, LAST_MARK = "2011-12-30", "2025-12-31"
CAP = 0.25
MONTHLY_TOLERANCE = 0.0025
ANNUALIZED_TOLERANCE = 0.001
EPS = 1e-8


def validate_prices(prices: Mapping, reference: Mapping, sessions: Sequence[str]) -> dict:
    """Reject calendar gaps and disagreements with the second provider."""
    days = set(sessions)
    if sorted(days) != list(sessions) or len(sessions) < 2:
        raise ValueError("expected unique, ordered exchange sessions")
    month_ends = {day[:7]: day for day in sessions}
    marks = list(month_ends.values())
    years = (date.fromisoformat(marks[-1]) - date.fromisoformat(marks[0])).days / 365.2425
    if years <= 0:
        raise ValueError("need at least two monthly marks")
    result = {}
    for symbol in SYMBOLS:
        series, other = prices.get(symbol, {}), reference.get(symbol, {})
        if set(series) != days:
            raise ValueError(f"{symbol}: missing={len(days - set(series))}, extra={len(set(series) - days)}")
        if set(other) != set(marks):
            raise ValueError(f"{symbol}: independent month-end calendar mismatch")
        if any(not isfinite(v) or v <= 0 for v in (*series.values(), *other.values())):
            raise ValueError(f"{symbol}: nonpositive or nonfinite price")
        errors = [
            (abs(series[b] / series[a] - other[b] / other[a]), b)
            for a, b in zip(marks, marks[1:])
        ]
        farthest, error_date = max(errors)
        annualized = abs((series[marks[-1]] / series[marks[0]]) ** (1 / years)
                         - (other[marks[-1]] / other[marks[0]]) ** (1 / years))
        if farthest > MONTHLY_TOLERANCE or annualized > ANNUALIZED_TOLERANCE:
            raise ValueError(f"{symbol}: second feed disagrees on {error_date}")
        result[symbol] = {"sessions": len(series), "monthly_returns": len(errors),
                          "largest_month_difference_pp": 100 * farthest,
                          "worst_month": error_date,
                          "annualized_difference_pp": 100 * annualized}
    return result


def signal_allocation(policy: str, values: Mapping[str, float], reserve: float,
                      budget: float) -> dict[str, float]:
    """Size dollar requests using only the preceding close."""
    if policy not in {"A", "B"}:
        raise ValueError("only ETF controls A and B are defined")
    base = fsum(values.values()) + reserve + budget
    headroom = {s: max(0., CAP * base - values[s]) for s in SECTORS}
    orders = dict.fromkeys(SECTORS, 0.)
    remaining = budget
    if policy == "B":
        gaps = {s: max(0., base / len(SECTORS) - values[s]) for s in SECTORS}
        for symbol in sorted(SECTORS, key=lambda s: (-gaps[s], s)):
            size = min(remaining, headroom[symbol], gaps[symbol])
            orders[symbol] = size
            headroom[symbol] -= size
            remaining -= size

    for _ in SECTORS:
        eligible = [s for s in SECTORS if headroom[s] > EPS]
        if remaining <= EPS or not eligible:
            break
        each = remaining / len(eligible)
        for symbol in eligible:
            spent = min(each, headroom[symbol])
            orders[symbol] += spent
            headroom[symbol] -= spent
            remaining -= spent
    return orders


def simulate(policy: str, prices: Mapping, sessions: Sequence[str], fee_bps: float) -> dict:
    """Invest at the first session's close in dividend-reinvested units."""
    if policy not in {"A", "B", "VT"} or not 0 <= fee_bps <= 1000:
        raise ValueError("invalid research policy or fee")
    fee = fee_bps / 10_000
    first = sessions[0]
    seed = {s: (10_000. if policy == "VT" else 7_000.) if s == "VT"
            else 0. if policy == "VT" or s == "BIL" else 500. for s in SYMBOLS}
    units = {s: seed[s] / prices[s][first] for s in SYMBOLS}
    history = [{"date": first, "nav": 10_000., "twr_index": 1., "deposits": 0,
                "costs": 0., "max_sector_weight": 0. if policy == "VT" else 1 / len(SECTORS)}]
    ledger = []
    deposits, costs, parked, sector_buys = 0, 0., 0., 0.
    for prev, today in zip(sessions, sessions[1:]):
        deposit = 100 if prev[:7] != today[:7] else 0
        if deposit:
            deposits += deposit
            before = {s: units[s] * prices[s][prev] for s in SYMBOLS}
            requested = signal_allocation(policy, {s: before[s] for s in SECTORS}, before["BIL"], 30.) \
                if policy != "VT" else {}
            current = {s: units[s] * prices[s][today] for s in SYMBOLS}
            post_sat_floor = fsum(current[s] for s in (*SECTORS, "BIL")) + 30. / (1 + fee)
            orders = {"VT": float(deposit) if policy == "VT" else 70.}
            for symbol, planned in requested.items():
                # Do not rerank with the execution mark. A tightened cap can only cut size.
                max_principal = max(0., CAP * post_sat_floor - current[symbol])
                orders[symbol] = min(planned, max_principal * (1 + fee))
            if policy != "VT":
                invested = fsum(orders[s] for s in SECTORS)
                orders["BIL"] = max(0., 30. - invested)
                parked += orders["BIL"]
                sector_buys += invested
            if abs(fsum(orders.values()) - deposit) > EPS:
                raise ValueError("contribution does not reconcile")
            for symbol, amount in orders.items():
                principal = amount / (1 + fee)
                units[symbol] += principal / prices[symbol][today]
                costs += amount - principal
            ledger.append({"signal_date": prev, "fill_date": today, "reference_requests": requested,
                           "gross_buys": orders})
        actual = {s: units[s] * prices[s][today] for s in SYMBOLS}
        nav = fsum(actual.values())
        prior = history[-1]
        satellite_nav = fsum(actual[s] for s in (*SECTORS, "BIL"))
        history.append({"date": today, "nav": nav, "deposits": deposits, "costs": costs,
                        "twr_index": prior["twr_index"] * ((nav - deposit) / prior["nav"]),
                        "max_sector_weight": max(actual[s] for s in SECTORS) / satellite_nav
                        if satellite_nav else 0.})
    return {"history": history, "ledger": ledger, "parked_total_usd": parked,
            "sector_gross_buys_usd": sector_buys}


def statistics(history: Sequence[dict], start: str, end: str) -> dict:
    steps = [r for r in history if start <= r["date"] <= end]
    if len(steps) < 2 or steps[0]["date"] != start or steps[-1]["date"] != end:
        raise ValueError("unobserved measurement window")
    begin, finish = steps[0], steps[-1]
    peak, drawdown = 0., 0.
    for s in steps:
        peak = max(peak, s["twr_index"])
        drawdown = max(drawdown, 1 - s["twr_index"] / peak)
    years = (date.fromisoformat(end) - date.fromisoformat(start)).days / 365.2425
    return {"opening_nav_usd": begin["nav"], "ending_nav_usd": finish["nav"],
            "net_contributions_usd": finish["deposits"] - begin["deposits"],
            "annualized_twr_pct": 100 * ((finish["twr_index"] / begin["twr_index"]) ** (1 / years) - 1),
            "max_drawdown_pct": 100 * drawdown, "costs_usd": finish["costs"] - begin["costs"],
            "peak_sector_weight_in_satellites_pct": 100 * max(r["max_sector_weight"] for r in steps)}


def fetch_prices() -> tuple[dict, dict]:
    import yfinance as yf

    marks, actions = {}, {}
    for symbol in SYMBOLS:
        bars = yf.Ticker(symbol).history(start=START_MARK, end="2026-01-01",
                                         auto_adjust=False, actions=True, timeout=10)
        if bars.empty or bars.index.has_duplicates:
            raise ValueError(f"{symbol}: incomplete observations")
        marks[symbol] = {idx.date().isoformat(): float(v) for idx, v in bars["Adj Close"].items()}
        actions[symbol] = {"cash_distributions": int(bars["Dividends"].ne(0).sum()),
                           "provider_splits": {idx.date().isoformat(): float(n)
                                               for idx, n in bars["Stock Splits"].items() if n}}
    return marks, actions


def confirm_vt_benchmark(prices: Mapping) -> dict:
    """Check the ETF-only baseline against the issuer's 2025 prospectus."""
    # Vanguard reports a market-price total return of 11.77% annualized.
    vt = prices["VT"]
    observed = (vt[LAST_MARK] / vt["2015-12-31"]) ** (1 / 10) - 1
    official = .1177
    if abs(observed - official) > ANNUALIZED_TOLERANCE:
        raise ValueError("VT differs from issuer's 2016-2025 market-price return")
    return {"calculated_pct": 100 * observed, "issuer_pct": 100 * official,
            "source": "https://fund-docs.vanguard.com/p3141.pdf"}


def main() -> None:
    import exchange_calendars as xc

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new isolated research JSON")
    saved = parser.add_mutually_exclusive_group()
    saved.add_argument("--prices-input", type=Path, help="replay a captured ETF data file")
    saved.add_argument("--capture-prices", type=Path, help="also save the validated ETF snapshot")
    args = parser.parse_args()
    reference_bytes = args.monthly_reference.read_bytes()
    reference = json.loads(reference_bytes)
    nyse = xc.get_calendar("XNYS", start="2011-12-01", end="2026-01-05")
    sessions = [s.date().isoformat() for s in nyse.sessions_in_range(START_MARK, LAST_MARK)]
    if args.prices_input:
        snapshot = json.loads(args.prices_input.read_bytes())
        prices, actions = snapshot["prices"], snapshot["provider_actions"]
    else:
        prices, actions = fetch_prices()
    coverage = validate_prices(prices, reference["adjusted_close"], sessions)
    vt_check = confirm_vt_benchmark(prices)
    if args.capture_prices:
        with args.capture_prices.open("x", encoding="utf-8") as out:
            json.dump({"prices": prices, "provider_actions": actions}, out, sort_keys=True)
    report = {"scope": "ETF_A_B_CONTROL_ONLY", "first_mark": START_MARK, "last_mark": LAST_MARK,
              "monthly_crosscheck": coverage, "provider_actions": actions,
              "issuer_vt_check": vt_check,
              "reference_sha256": sha256(reference_bytes).hexdigest(),
              "price_input_sha256": sha256(json.dumps(prices, sort_keys=True).encode()).hexdigest(),
              "fees_bps": {}}
    ranges = {"2012-2025": (START_MARK, LAST_MARK), "2016-2025": ("2015-12-31", LAST_MARK),
              "2016-2019": ("2015-12-31", "2019-12-31"), "2020-2022": ("2019-12-31", "2022-12-30"),
              "2023-2025": ("2022-12-30", LAST_MARK)}
    for fees in (0., 10., 25.):
        arms = {}
        for policy in ("A", "B", "VT"):
            sim = simulate(policy, prices, sessions, fees)
            arms[policy] = {"periods": {k: statistics(sim["history"], *bounds)
                                        for k, bounds in ranges.items()},
                            "monthly_purchases": len(sim["ledger"]),
                            "parked_total_usd": sim["parked_total_usd"],
                            "sector_gross_buys_usd": sim["sector_gross_buys_usd"]}
            if fees == 10.:
                arms[policy]["orders"] = sim["ledger"]
        report["fees_bps"][int(fees)] = arms
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, sort_keys=True)
    print(f"Validated {len(SYMBOLS)} ETFs, {len(sessions)} sessions each. {args.output}")


if __name__ == "__main__":
    main()
