"""Conservative as-filed SEC flow coverage, not A/B/C signal or valuation output."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import json
from math import isfinite
from pathlib import Path

from scripts.core_satellite_public_panel import PublicSEC


TAGS = {
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"),
    "operating_income": ("OperatingIncomeLoss",),
    "cfo": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
}
COHORT = {
    "XLK": "GOOGL AAPL MSFT META T",
    "XLI": "GE MMM BA UNP HON",
    "XLV": "JNJ PFE GILD MRK AGN",
    "XLP": "PG KO PM CVS WMT",
    "XLY": "AMZN DIS HD CMCSA MCD",
    "XLE": "XOM CVX SLB KMI EOG",
}
SYMBOLS = tuple(t for group in COHORT.values() for t in group.split())
TAG_NAMES = tuple(t for tags in TAGS.values() for t in tags)
END_OLDEST = date(2013, 1, 1)
DATE_LIMIT = date(2025, 12, 31)
MAX_AGE_DAYS = 150
CAPEX = TAGS["capex"][0]
CFO = TAGS["cfo"][0]
HD_2018_TRANSITION = "https://www.sec.gov/Archives/edgar/data/354950/000035495018000065/hd_10qx10282018.htm"
# Only the exact cells reconciled to the original consolidated 10-Q, not a
# blanket alias for productive assets or continuing-operations cash flow.
ATTESTED = {
    (732717, "0000732717-15-000121", "PaymentsToAcquireProductiveAssets"):
        (CAPEX, {"2015": 13_356_000_000., "2014": 16_829_000_000.}),
    (1578845, "0001564590-15-009844", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"):
        (CFO, {"2015": 2_974_500_000., "2014": 1_431_400_000.}),
}


@dataclass(frozen=True)
class Flow:
    start: date
    end: date
    filed: date
    value: float
    accession: str
    issuer: int
    tag: str
    verification: dict | None = None

    @property
    def days(self):
        return (self.end - self.start).days + 1


def flows(doc: dict, issuer: int, *, fiscal_last: date = DATE_LIMIT,
          additional_tags: tuple[str, ...] = ()) -> dict[str, list[Flow]]:
    """Only consolidated USD Company Facts and audited tag definitions."""
    us_gaap = doc["facts"].get("us-gaap", {})
    out = {}
    tags = dict.fromkeys((*TAG_NAMES, *additional_tags, *(k[2] for k in ATTESTED if k[0] == issuer)))
    for tag in tags:
        entries = []
        for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            if (r.get("form") not in {"10-Q", "10-K", "10-Q/A", "10-K/A"} or not r.get("start")
                    or not r.get("accn") or not r.get("filed") or not r.get("end")):
                continue
            end, start, filed = (date.fromisoformat(r[k]) for k in ("end", "start", "filed"))
            val = r.get("val")
            if (end < END_OLDEST or end > fiscal_last or not start <= end <= filed <= DATE_LIMIT
                    or not isinstance(val, (int, float)) or not isfinite(val)):
                continue
            entry = Flow(start, end, filed, float(val), r["accn"], issuer, tag)
            if 70 <= entry.days <= 380:
                entries.append(entry)
        out[tag] = entries
    for (cik, accession, tag), (target, values) in ATTESTED.items():
        if cik == issuer:
            alternatives = out.get(tag, ()) if tag in additional_tags else out.pop(tag, ())
            out[target].extend(f for f in alternatives if f.accession == accession
                               and f.start.strftime("%m-%d") == "01-01"
                               and f.end.strftime("%m-%d") == "09-30" and f.start.year == f.end.year
                               and values.get(str(f.end.year)) == f.value)
    if issuer == 354950:
        bridge_home_depot_revenue(out)
    return out


def bridge_home_depot_revenue(out: dict[str, list[Flow]]) -> None:
    """One attested transition cell; FY2017 was not restated to ASC 606."""
    newer, _, legacy = TAGS["revenue"]
    start, end, filed = date(2018, 1, 29), date(2018, 10, 28), date(2018, 11, 20)
    accession = "0000354950-18-000065"
    found = [f for f in out[newer] if (f.accession, f.start, f.end, f.filed) == (accession, start, end, filed)]
    if {f.value for f in found} == {81_712_000_000.}:
        # Note 2 reports a $130m uplift under ASC 606, not organic growth.
        out[legacy].append(Flow(start, end, filed, 81_582_000_000., accession, 354950, legacy,
                                {"method": "FILER_DISCLOSED_EXCLUDING_ASC_606_IMPACT",
                                 "statement": HD_2018_TRANSITION, "reported_asc_606_usd": 81_712_000_000,
                                 "adoption_impact_usd": 130_000_000}))


def known_intervals(rows: list[Flow], cutoff: date) -> dict[tuple[date, date], Flow]:
    candidates = defaultdict(list)
    for r in rows:
        # Company Facts gives filed dates, not acceptance time. Ignore the
        # entire cutoff day rather than assume the filing was public at close.
        if r.filed < cutoff:
            candidates[r.start, r.end].append(r)
    result = {}
    for key, rows_on_interval in candidates.items():
        latest = max(r.filed for r in rows_on_interval)
        equal_date = [r for r in rows_on_interval if r.filed == latest]
        if len({r.value for r in equal_date}) == 1:
            result[key] = min(equal_date, key=lambda r: (r.accession, r.issuer))
    return result


def ttm_by_end(rows: list[Flow], cutoff: date) -> dict[date, tuple[float, tuple[Flow, ...]]]:
    """Annual amount or annual + current YTD - same-length prior YTD."""
    intervals = known_intervals(rows, cutoff)
    results = {}
    annual_by_end = defaultdict(list)
    by_start = defaultdict(list)
    for fact in intervals.values():
        by_start[fact.start].append(fact)
        if 350 <= fact.days <= 380:
            annual_by_end[fact.end].append(fact)
    for end, choices in annual_by_end.items():
        if len(choices) == 1:
            results[end] = (choices[0].value, (choices[0],))

    bridges = defaultdict(list)
    for current in intervals.values():
        if not 70 <= current.days <= 300 or current.end in results:
            continue
        options = annual_by_end.get(current.start - timedelta(days=1), [])
        if len(options) != 1:
            continue
        full = options[0]
        prior_candidates = [q for q in by_start.get(full.start, ())
                            if q.end < full.end and abs(q.days - current.days) <= 7]
        if len(prior_candidates) > 1:
            # A later comparative in the same period publication is preferred.
            same_filing = [q for q in prior_candidates if q.accession == current.accession]
            if len(same_filing) == 1:
                prior_candidates = same_filing
        if len(prior_candidates) == 1:
            prior = prior_candidates[0]
            bridges[current.end].append((full.value + current.value - prior.value, (full, current, prior)))
    for end, options in bridges.items():
        if len(options) == 1:
            results[end] = options[0]
    return results


def matched_snapshot(by_tag: dict[str, list[Flow]], cutoff: date) -> dict:
    metrics = {}
    for metric, tags in TAGS.items():
        aligned = {}
        for tag in tags:
            for end, item in ttm_by_end(by_tag.get(tag, []), cutoff).items():
                if (cutoff - end).days <= MAX_AGE_DAYS:
                    aligned.setdefault(end, item)
        metrics[metric] = aligned
    common = set.intersection(*(set(v) for v in metrics.values()))
    if not common:
        return {"status": "MISSING_OR_PERIOD_MISMATCH",
                "missing_metrics": [k for k, v in metrics.items() if not v]}
    def interval_start(provenance):
        return provenance[0].start if len(provenance) == 1 else provenance[2].end + timedelta(days=1)

    matched = [end for end in common
               if len({interval_start(m[end][1]) for m in metrics.values()}) == 1]
    if not matched:
        return {"status": "MISSING_OR_PERIOD_MISMATCH", "missing_metrics": []}
    end = max(matched)
    picked = {m: metrics[m][end] for m in metrics}
    if picked["revenue"][0] <= 0 or picked["capex"][0] < 0:
        return {"status": "INVALID_INPUT_SIGN", "fiscal_end": str(end)}
    return {"status": "AS_FILED_FLOW_PACK", "fiscal_end": str(end),
            "values_usd": {m: p[0] for m, p in picked.items()},
            "fact_refs": {m: [{"issuer": f.issuer, "accession": f.accession, "tag": f.tag,
                                "start": str(f.start), "end": str(f.end), "filed": str(f.filed),
                                                "value": f.value,
                                                **({"verification": f.verification} if f.verification else {})}
                                              for f in p[1]] for m, p in picked.items()}}


def monthly_cutoffs() -> list[tuple[date, date]]:
    import exchange_calendars as xc

    cal = xc.get_calendar("XNYS", start="2016-01-01", end="2026-01-05")
    sessions = [s.date() for s in cal.sessions_in_range("2016-01-04", "2025-12-31")]
    return [(today, prev) for prev, today in zip(sessions, sessions[1:]) if today.month != prev.month]


def capture_cohort(source: PublicSEC, *, supplemental: dict[int, list[Flow]] | None = None,
                   symbols: tuple[str, ...] = SYMBOLS) -> dict:
    ticker_doc = json.loads(source.get("https://www.sec.gov/files/company_tickers.json"))
    cik = {v["ticker"]: int(v["cik_str"]) for v in ticker_doc.values()}
    # The starting list is from the 2015 report. This mapping does not admit
    # any additional present-day names. Historical identifiers are explicit.
    cik.update({"AGN": 1578845, "META": 1326801, "GOOGL": 1652044})
    probes = []
    cutoffs = monthly_cutoffs()
    for symbol in symbols:
        ids = [cik[symbol]]
        if symbol == "GOOGL":
            ids.append(1288776)
        dated = defaultdict(list)
        sources = []
        for issuer in ids:
            raw = source.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{issuer:010d}.json")
            j = json.loads(raw)
            sources.append({"cik": issuer, "sec_entity": j["entityName"],
                            "sha256": hashlib.sha256(raw).hexdigest()})
            cutoff = date(2015, 9, 30) if issuer == 1288776 else DATE_LIMIT
            for tag, rows in flows(j, issuer, fiscal_last=cutoff).items():
                dated[tag].extend(rows)
            dated[CAPEX].extend((supplemental or {}).get(issuer, []))
        periods = [{"purchase_session": str(fill), "strict_filed_before": str(mark),
                    **matched_snapshot(dated, mark)} for fill, mark in cutoffs
                   if symbol != "AGN" or fill < date(2020, 5, 8)]
        complete = sum(p["status"] == "AS_FILED_FLOW_PACK" for p in periods)
        print(f"{symbol}: {complete}/{len(periods)} aligned flow packs", flush=True)
        probes.append({"symbol": symbol, "sources": sources, "periods": periods,
                       "complete_count": complete})
    return {"scope": "STARTING_COHORT_FLOW_COVERAGE_NOT_FULL_ELIGIBILITY", "securities": probes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-agent", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = capture_cohort(PublicSEC(args.user_agent))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
