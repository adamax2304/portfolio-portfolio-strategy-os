"""Cross-check historical N-CSR holding lines against the same fund and date in N-PORT."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from lxml import etree
from requests import RequestException

from scripts.core_satellite_public_panel import CAPTION, FUNDS, PublicSEC


NS = "http://www.sec.gov/edgar/nport"
TRUST = 1064641
LEI = re.compile(r"[0-9A-Z]{18}[0-9]{2}")
CUSIP = re.compile(r"[0-9A-Z*@#]{8}[0-9]")
ACCESSION = re.compile(r"\d{10}-\d{2}-\d{6}")


@dataclass(frozen=True)
class IdentityAttestation:
    cusip: str
    nport_title: str
    issuer_key: str | None
    filing: str
    raw_sip_close: Decimal | None = None


XLE_2019_ALIASES = {
    "Kinder Morgan, Inc.": IdentityAttestation("49456B101", "Kinder Morgan Inc/DE", None,
                          "https://www.sec.gov/Archives/edgar/data/1506307/000093247117001293/kindermorganinc.htm"),
    "Williams Cos., Inc.": IdentityAttestation("969457100", "Williams Companies Inc/The", None,
                          "https://www.sec.gov/Archives/edgar/data/107263/000091957413001578/d1358505_13g-a.htm"),
    # The fund supplied the LLC's LEI for the listed parent's Class A shares.
    "Baker Hughes a GE Co.": IdentityAttestation("05722G100", "Baker Hughes a GE Co LLC", "CIK:0001701605",
                            "https://www.sec.gov/Archives/edgar/data/1422849/000142284919000019/edgbhge.txt",
                            Decimal("23.20")),
}


def read_nport(xml: bytes, report_date: str) -> tuple[str | None, list[dict]]:
    tree = etree.fromstring(xml, parser=etree.XMLParser(resolve_entities=False, no_network=True))
    ns = {"n": NS}
    gen = tree.find("./n:formData/n:genInfo", ns)
    if gen is None or int(gen.findtext("n:regCik", "-1", ns)) != TRUST:
        raise ValueError("N-PORT from wrong trust or missing general info")
    if gen.findtext("n:repPdDate", namespaces=ns) != report_date:
        raise ValueError("N-PORT date differs from N-CSR snapshot")
    series = CAPTION.fullmatch(gen.findtext("n:seriesName", "", ns))
    fund = FUNDS.get(series.group(1).lower()) if series else None
    if fund is None:
        return None, []
    holdings = []
    for h in tree.findall("./n:formData/n:invstOrSecs/n:invstOrSec", ns):
        def get(key):
            return h.findtext(f"n:{key}", "", ns).strip()

        if (get("assetCat"), get("units"), get("curCd"), get("payoffProfile")) != ("EC", "NS", "USD", "Long"):
            continue
        shares, value = Decimal(get("balance")), Decimal(get("valUSD"))
        if not shares.is_finite() or not value.is_finite() or shares <= 0 or value <= 0:
            raise ValueError("invalid N-PORT cash equity position")
        if shares != shares.to_integral_value():
            continue
        holdings.append({"name": get("name"), "title": get("title"), "cusip": get("cusip"), "lei": get("lei"),
                         "shares": int(shares), "value_usd": str(value)})
    if not holdings:
        raise ValueError(f"no usable cash equity rows for {fund}")
    return fund, holdings


def label_key(value: str) -> tuple[str, ...]:
    aliases = {"corporation": "corp", "incorporated": "inc", "company": "co", "limited": "ltd"}
    return tuple(aliases.get(word, word) for word in re.findall(r"[a-z0-9]+", value.casefold()))


def price_agrees(ncsr: dict, nport: dict) -> bool:
    a, b = Decimal(ncsr["shares"]), Decimal(nport["shares"])
    implied_ncsr = Decimal(ncsr["value_usd"]) / a
    implied_nport = Decimal(nport["value_usd"]) / b
    # Same mark within disclosure quantization (N-CSR dollars, N-PORT cents).
    return abs(implied_ncsr - implied_nport) <= Decimal(".50") / a + Decimal(".005") / b


def rank_bounds(groups: list[dict], unresolved: list[dict], *, pool_size: int = 15) -> dict:
    """Worst-case membership even if every unresolved dollar favors other issuers."""
    if pool_size <= 0:
        raise ValueError("pool size must be positive")
    weights = {(g.get("issuer_key") or g.get("lei")): g["fund_value_usd"] for g in groups}
    if None in weights or len(weights) != len(groups) or any(v <= 0 for v in weights.values()):
        raise ValueError("expected unique positive issuer weights")
    unallocated = [line["value_usd"] for line in unresolved]
    if any(v <= 0 for v in unallocated):
        raise ValueError("expected positive unresolved holding weight")
    unknown = sum(unallocated)
    proven = []
    for lei, weight in weights.items():
        # Each peer has its known amount, while every possible new issuer starts at zero.
        gaps = [max(0, weight - value) for peer, value in weights.items() if lei != peer]
        gaps.extend([weight] * len(unallocated))
        spent, passed = 0, 0
        for gap in sorted(gaps):
            if spent + gap > unknown:
                break
            spent += gap
            passed += 1
        if passed < pool_size:
            proven.append({"issuer_key": lei, "known_value_usd": weight, "worst_possible_rank": passed + 1})
    return {"pool_size": pool_size, "unresolved_weight_usd": unknown,
            "bounded_top_members": sorted(proven, key=lambda i: (-i["known_value_usd"], i["issuer_key"]))}


def match_issuer_lines(ncsr: list[dict], nport: list[dict], *, pool_size: int = 15,
                       aliases: dict[str, IdentityAttestation] | None = None) -> dict:
    """Require unique same-class label and implied mark; never borrow ranking weights."""
    by_label = defaultdict(list)
    for row in nport:
        by_label[label_key(row["title"])].append(row)
    aliases = aliases or {}

    def eligible_names(row):
        alias = aliases.get(row["name_as_filed"])
        if alias:
            return [x for x in nport if (x["cusip"], x["title"]) == (alias.cusip, alias.nport_title)]
        return by_label[label_key(row["name_as_filed"])]

    def corroborated(row, security):
        alias = aliases.get(row["name_as_filed"])
        if not alias or alias.raw_sip_close is None:
            return price_agrees(row, security)
        # Explicit independent tape tie-out; each filer amount must fit one reporting unit.
        mark = alias.raw_sip_close
        return (abs(Decimal(row["value_usd"]) - mark * row["shares"]) <= 1
                and abs(Decimal(security["value_usd"]) - mark * security["shares"]) <= Decimal(".01"))

    candidates_by_pos = [[x for x in eligible_names(r) if corroborated(r, x)] for r in ncsr]
    cusip_count = Counter(row["cusip"] for row in nport)
    unique_matches = Counter(c[0]["cusip"] for c in candidates_by_pos if len(c) == 1)
    matched, unresolved, groups = [], [], defaultdict(list)
    for original, candidates in zip(ncsr, candidates_by_pos, strict=True):
        if len(candidates) != 1:
            named = eligible_names(original)
            reason = "AMBIGUOUS_LABEL_AND_MARK" if candidates else ("MARK_MISMATCH" if named else "LABEL_MISMATCH")
            unresolved.append({**original, "reason": reason})
            continue
        row = candidates[0]
        if not CUSIP.fullmatch(row["cusip"]) or cusip_count[row["cusip"]] != 1 or unique_matches[row["cusip"]] != 1:
            unresolved.append({**original, "reason": "MISSING_OR_NONUNIQUE_CUSIP"})
            continue
        match = {**original, "cusip": row["cusip"], "lei": row["lei"], "match_method": "LABEL_AND_MARK",
                 "nport_name": row["name"], "nport_title": row["title"], "nport_shares": row["shares"],
                 "nport_value_usd": row["value_usd"]}
        alias = aliases.get(original["name_as_filed"])
        issuer = alias.issuer_key if alias and alias.issuer_key else row["lei"] if LEI.fullmatch(row["lei"]) else None
        if alias:
            match.update(match_method="ATTESTED_CUSIP_AND_MARK", identity_source=alias.filing)
            if alias.raw_sip_close is not None:
                match.update(raw_alpaca_sip_close_usd=str(alias.raw_sip_close))
            if alias.issuer_key:
                match.update(nport_reported_lei=row["lei"], lei=None)
        if issuer:
            match["issuer_key"] = issuer
        matched.append(match)
        if not issuer:
            unresolved.append({**original, "reason": "MISSING_ISSUER_LEI"})
            continue
        groups[issuer].append(match)
    ranked = sorted(({"lei": issuer if LEI.fullmatch(issuer) else None, "issuer_key": issuer,
                      "fund_value_usd": sum(x["value_usd"] for x in rows), "lines": rows}
                     for issuer, rows in groups.items()), key=lambda x: (-x["fund_value_usd"], x["issuer_key"]))
    # Do not claim ranks 1..15 when an unseen class could lift another issuer above the cutoff.
    complete = not unresolved and len(ranked) >= pool_size
    return {"status": "NPORT_LINE_AND_ISSUER_CROSSCHECKED" if complete else "PARTIAL_CROSSCHECK",
            "ncsr_rows": len(ncsr), "nport_rows": len(nport), "matched_cusips": len(matched),
            "resolved_issuer_lines": sum(len(lines) for lines in groups.values()),
            "matched_lines": matched, "unresolved": unresolved, "issuer_groups": ranked,
            "membership_bound": rank_bounds(ranked, unresolved, pool_size=pool_size),
            "ranked_issuer_shortlist": [g["issuer_key"] for g in ranked[:pool_size]] if complete else []}


def crosscheck(source: PublicSEC, archive: dict, *, only_date: str | None = None) -> dict:
    if archive.get("scope") != "NCSR_RECONCILED_SECURITY_LINES_NOT_ISSUER_ADMISSION":
        raise ValueError("need reconciled holdings archive")
    d = json.loads(source.get(f"https://data.sec.gov/submissions/CIK{TRUST:010d}.json"))
    cols = d["filings"]["recent"]
    ctx = defaultdict(list)
    for form, report, accepted, acc, primary in zip(*(cols[k] for k in (
            "form", "reportDate", "acceptanceDateTime", "accessionNumber", "primaryDocument")), strict=True):
        if form == "NPORT-P" and ACCESSION.fullmatch(acc) and primary.endswith("/primary_doc.xml"):
            timestamp = datetime.fromisoformat(accepted)
            if timestamp.tzinfo is not None:
                ctx[report].append((timestamp, acc))
    checks = []
    for snapshot in archive["snapshots"]:
        filing = snapshot["filing"]
        date = filing["reportDate"]
        if not "2019-09-30" <= date <= "2024-09-30" or (only_date and date != only_date):
            continue
        cutoff = datetime.fromisoformat(filing["acceptanceDateTime"])
        if cutoff.tzinfo is None:
            raise ValueError("ambiguous N-CSR cutoff")
        receipts, errors = {}, []
        for timestamp, acc in sorted(ctx[date]):
            if timestamp > cutoff:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{TRUST}/{acc.replace('-', '')}/primary_doc.xml"
            try:
                raw = source.get(url)
                fund, lines = read_nport(raw, date)
            except RequestException as exc:
                reason = f"HTTP {exc.response.status_code}" if exc.response is not None else type(exc).__name__
                errors.append({"accession": acc, "reason": reason})
                continue
            except (ValueError, ArithmeticError, etree.LxmlError) as exc:
                errors.append({"accession": acc, "reason": str(exc)})
                continue
            if fund is None:
                continue
            if fund in receipts:
                raise ValueError(f"multiple N-PORT originals for {date} {fund}")
            aliases = XLE_2019_ALIASES if (date, fund) == ("2019-09-30", "XLE") else None
            receipts[fund] = {"accession": acc, "accepted": timestamp.isoformat(), "url": url,
                              "sha256": hashlib.sha256(raw).hexdigest(),
                              **match_issuer_lines(snapshot["securities"][fund], lines, aliases=aliases)}
        print(date, len(receipts), "fund reports", flush=True)
        checks.append({"ncsr_date": date, "ncsr_accession": filing["accessionNumber"],
                       "ncsr_accepted": cutoff.isoformat(), "funds": receipts, "errors": errors,
                       "missing_funds": sorted(set(FUNDS.values()) - set(receipts))})
    return {"scope": "FUND_ISSUER_IDENTITY_CROSSCHECK_NOT_TICKER_OR_TRADING_ADMISSION", "dates": checks}


def annotate_archive(archive: dict, source_hash: str) -> dict:
    if archive.get("scope") != "FUND_ISSUER_IDENTITY_CROSSCHECK_NOT_TICKER_OR_TRADING_ADMISSION":
        raise ValueError("need a dated N-CSR/N-PORT identity crosscheck")
    results = []
    for date in archive["dates"]:
        funds = {}
        for ticker, data in date["funds"].items():
            if data["resolved_issuer_lines"] + len(data["unresolved"]) != data["ncsr_rows"]:
                raise ValueError(f"incomplete accounting of source lines for {date['ncsr_date']} {ticker}")
            funds[ticker] = {**data, "membership_bound": rank_bounds(data["issuer_groups"], data["unresolved"])}
        results.append({**date, "funds": funds})
    return {**archive, "dates": results, "bounds_source_sha256": source_hash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-agent")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ncsr", type=Path)
    inputs.add_argument("--bound-from", type=Path, help="compute rank bounds from a saved crosscheck without network")
    parser.add_argument("--report-date", help="limit live audit to one historical snapshot date")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing output")
    if args.bound_from:
        raw = args.bound_from.read_bytes()
        result = annotate_archive(json.loads(raw), hashlib.sha256(raw).hexdigest())
    else:
        if not args.user_agent:
            parser.error("--ncsr requires --user-agent for live SEC reads")
        archive = json.loads(args.ncsr.read_text(encoding="utf-8"))
        result = crosscheck(PublicSEC(args.user_agent), archive, only_date=args.report_date)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
