"""Recover cash CapEx from Company Facts only when the SEC statement corroborates it."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import date, datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from lxml import etree, html
from requests import RequestException

from scripts.core_satellite_point_in_time import CAPEX, Flow, capture_cohort, flows
from scripts.core_satellite_public_panel import PublicSEC, normalized


PRODUCTIVE = "PaymentsToAcquireProductiveAssets"
OIL_PROPERTIES = "PaymentsToAcquireOilAndGasPropertyAndEquipment"
OTHER_PP_AND_E = "PaymentsToAcquireOtherPropertyPlantAndEquipment"
POLICY = {
    "HD": (354950, (PRODUCTIVE,), (r"capital expenditures\b.*",)),
    "EOG": (821189, (OIL_PROPERTIES, OTHER_PP_AND_E),
            (r"additions to oil and gas properties", r"additions to other property, plant and equipment")),
    "T": (732717, (PRODUCTIVE,), (r"capital expenditures",)),
}
SEC_REPORT = re.compile(r"R[0-9]+\.htm")
ACC = re.compile(r"\d{10}-\d{2}-\d{6}")
PERIOD_HEADING = re.compile(r"(\d+) (months|weeks) ended", re.I)
REF = re.compile(r"'defref_us-gaap_([a-zA-Z0-9]+)'")
NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?")


def statement_path(xml: bytes) -> str:
    summary = etree.fromstring(xml, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    paths = [r.findtext("HtmlFileName") for r in summary.findall("./MyReports/Report")
             if r.findtext("MenuCategory") in {None, "Statements"}
             and re.fullmatch(r"(?:condensed )?consolidated (?:statements? of cash flows|cash flow statements?)(?: \(unaudited\))?",
                              (r.findtext("ShortName") or "").strip(), flags=re.I)]
    if len(paths) != 1 or not SEC_REPORT.fullmatch(paths[0] or ""):
        raise ValueError("unique consolidated cash-flow statement not found")
    return paths[0]


def full_date(value: str) -> date:
    for form in ("%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(value.replace(".", ""), form).date()
        except ValueError:
            continue
    raise ValueError(f"bad date column {value!r}")


def signed_amount(cell: str) -> Decimal | None:
    """Blank is missing; an explicitly rendered dash is zero."""
    cell = cell.replace("$", "").strip()
    if cell in {"\u2014", "\u2013", "-"}:
        return Decimal(0)
    if not NUMBER.fullmatch(cell):
        return None
    if cell.startswith("(") and cell.endswith(")"):
        cell = "-" + cell[1:-1]
    elif "(" in cell or ")" in cell:
        return None
    return Decimal(cell.replace(",", ""))


def rendered_cashflows(body: bytes, wanted: set[str]) -> tuple[int, dict[str, tuple[str, list]]]:
    tree = html.fromstring(body)
    tables = tree.xpath('//table[contains(concat(" ", normalize-space(@class), " "), " report ")]')
    if len(tables) != 1:
        raise ValueError("expected one SEC statement table")
    rows = tables[0].xpath("./tr | ./tbody/tr | ./thead/tr")
    if len(rows) < 3:
        raise ValueError("missing statement rows")
    heading = rows[0].xpath("./th")
    if not heading or "USD" not in normalized(heading[0]):
        raise ValueError("not a USD statement")
    units = re.search(r"\bin\s+(millions|thousands|billions)\b", normalized(heading[0]), re.I)
    scale = {"thousands": 1000, "millions": 10**6, "billions": 10**9}[units.group(1).lower()] if units else 1
    width_by_cell = []
    for th in heading[1:]:
        duration = PERIOD_HEADING.fullmatch(normalized(th))
        if not duration:
            raise ValueError("unrecognized duration heading")
        length = int(duration.group(1)) * (7 if duration.group(2).lower() == "weeks" else 30.4375)
        width_by_cell.extend([length] * int(th.get("colspan", "1")))
    dates, widths = [], []
    stop = 0
    for th in rows[1].xpath("./th"):
        start = stop
        stop += int(th.get("colspan", "1"))
        lengths = set(width_by_cell[start:stop])
        if len(lengths) != 1:
            raise ValueError("date spans different duration headings")
        dates.append(full_date(normalized(th)))
        widths.append(lengths.pop())
    if not dates or stop != len(width_by_cell):
        raise ValueError("date and duration columns do not align")
    items = {}
    for row in rows[2:]:
        anchors = row.xpath("./td[1]/a[@onclick]")
        if (len(anchors) != 1 or not (tag := REF.search(anchors[0].get("onclick")))
                or (key := tag.group(1)) not in wanted):
            continue
        cells = row.xpath("./td[contains(concat(' ',normalize-space(@class),' '),' num ')]"
                          " | ./td[contains(concat(' ',normalize-space(@class),' '),' nump ')]"
                          " | ./td[contains(concat(' ',normalize-space(@class),' '),' text ')]")
        if len(cells) != len(dates):
            continue
        if key in items:
            raise ValueError(f"duplicate row {key}")
        for cell in cells:
            for hidden in cell.xpath('.//span[contains(translate(@style," ",""),"display:none")]'):
                hidden.drop_tree()
        items[key] = (normalized(anchors[0]), list(zip(dates, widths,
                      (signed_amount(normalized(c)) for c in cells), strict=True)))
    return scale, items


def reconcile(rows: dict[str, list[Flow]], labels: tuple[str, ...], *,
              url: str, body: bytes) -> list[Flow]:
    """All components must reconcile in the same issuer, filing, unit and period."""
    scale, rendered = rendered_cashflows(body, set(rows))
    verified = defaultdict(dict)
    for (tag, candidates), label_pattern in zip(rows.items(), labels, strict=True):
        if tag not in rendered or not re.fullmatch(label_pattern, rendered[tag][0], re.I):
            continue
        label, observations = rendered[tag]
        indexed = defaultdict(list)
        for f in candidates:
            indexed[(f.issuer, f.accession, f.filed, f.start, f.end)].append(f)
        for key, facts in indexed.items():
            if len({f.value for f in facts}) != 1:
                continue
            fact = facts[0]
            possible = [v for end, days, v in observations if end == fact.end and abs(fact.days - days) <= 8]
            if len(possible) != 1 or (shown := possible[0]) is None or shown > 0 or fact.value < 0:
                continue
            if abs(Decimal(str(fact.value)) + shown * scale) > Decimal(scale) / 2:
                continue
            verified[key][tag] = (fact, {"tag": tag, "line": label, "value_usd": fact.value,
                                        "rendered_usd": int(-shown * scale)})
    out = []
    for components in verified.values():
        if set(components) == set(rows):
            items = [components[tag] for tag in rows]
            out.append(replace(items[0][0], value=sum(f.value for f, _ in items), tag=CAPEX,
                               verification={"method": "RENDERED_CONSOLIDATED_CASH_CAPEX",
                                             "statement": url, "statement_sha256": hashlib.sha256(body).hexdigest(),
                                             "components": [e for _, e in items]}))
    return out


def company_recovery(source: PublicSEC, symbol: str) -> tuple[list[Flow], dict]:
    issuer, tags, labels = POLICY[symbol]
    company_facts = json.loads(source.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{issuer:010d}.json"))
    if company_facts["cik"] != issuer:
        raise ValueError("unexpected Company Facts issuer")
    selected = flows(company_facts, issuer, additional_tags=tags)
    per_tag = {tag: defaultdict(list) for tag in tags}
    for tag in tags:
        for fact in selected[tag]:
            if fact.filed.year >= 2014 and ACC.fullmatch(fact.accession):
                per_tag[tag][fact.accession].append(fact)
    accessions = sorted(set.intersection(*(set(x) for x in per_tag.values())))
    result, failed = [], {}
    passed = 0
    for acc in accessions:
        base = f"https://www.sec.gov/Archives/edgar/data/{issuer}/{acc.replace('-', '')}/"
        try:
            url = base + statement_path(source.get(base + "FilingSummary.xml"))
            check = reconcile({t: per_tag[t][acc] for t in tags}, labels, url=url, body=source.get(url))
            if not check:
                raise ValueError("no matching consolidated cash CapEx cells")
        except RequestException as exc:
            failed[acc] = f"HTTP {exc.response.status_code}" if exc.response is not None else type(exc).__name__
        except (etree.LxmlError, ValueError) as exc:
            failed[acc] = str(exc)
        else:
            result.extend(check)
            passed += 1
    return result, {"symbol": symbol, "filings": len(accessions), "reconciled_filings": passed,
                    "verified_intervals": len(result), "failures": failed}


def extend_panel(baseline: dict, refreshed: dict, checks: list[dict], baseline_hash: str) -> dict:
    valid_scope = "STARTING_COHORT_FLOW_COVERAGE_NOT_FULL_ELIGIBILITY"
    if baseline.get("scope") != valid_scope or refreshed.get("scope") != valid_scope:
        raise ValueError("need a baseline and refreshed panel of the same type")
    before = {x["symbol"]: x for x in baseline["securities"]}
    after = {x["symbol"]: x for x in refreshed["securities"]}
    if (not after or not after.keys() <= before.keys()
            or len(after) != len(refreshed["securities"]) or len(before) != len(baseline["securities"])):
        raise ValueError("unexpected symbol or duplicate in refreshed panel")

    def calendar(row):
        return [(p["purchase_session"], p["strict_filed_before"]) for p in row["periods"]]

    for symbol, fresh in after.items():
        if calendar(fresh) != calendar(before[symbol]):
            raise ValueError(f"historical calendar changed for {symbol}")
    old_checks = {x["symbol"]: x for x in baseline.get("statement_recovery", [])}
    old_checks.update((x["symbol"], x) for x in checks)
    return {**baseline, "securities": [after.get(k, v) for k, v in before.items()],
            "statement_recovery": list(old_checks.values()), "baseline_sha256": baseline_hash,
            "updated_symbols": list(after)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-agent", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--symbols", choices=tuple(POLICY), nargs="+", default=list(POLICY))
    parser.add_argument("--baseline-panel", type=Path, help="keep all other rows unchanged")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing output")
    source = PublicSEC(args.user_agent)
    ledger, checks = {}, []
    for symbol in dict.fromkeys(args.symbols):
        recovered, receipt = company_recovery(source, symbol)
        ledger[POLICY[symbol][0]] = recovered
        checks.append(receipt)
        print(symbol, receipt["reconciled_filings"], "/", receipt["filings"], "filings", flush=True)
    if args.baseline_panel:
        raw = args.baseline_panel.read_bytes()
        panel = extend_panel(json.loads(raw), capture_cohort(source, supplemental=ledger,
                             symbols=tuple(dict.fromkeys(args.symbols))), checks, hashlib.sha256(raw).hexdigest())
    else:
        panel = capture_cohort(source, supplemental=ledger)
        panel["statement_recovery"] = checks
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(panel, file, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
