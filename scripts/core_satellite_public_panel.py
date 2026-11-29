"""Isolated SEC filing and starting-cohort inventory; no production imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import time
from datetime import datetime, timezone

import requests
from lxml import html


FUNDS = {"technology": "XLK", "industrial": "XLI", "health care": "XLV",
         "consumer staples": "XLP", "consumer discretionary": "XLY", "energy": "XLE"}
ALL_SECTORS = (*FUNDS, "communication services", "financial", "materials", "real estate", "utilities")
CAPTION = re.compile(
    r"^(?:the )?(" + "|".join(ALL_SECTORS) + r") select sector spdr\s*(?:\(r\)|\u00ae)?\s*fund"
    r"(?: schedule of investments(?:\s*\(continued\))?)?$", re.IGNORECASE)
HEADINGS = {"p", "div", "b", "font", "span", "strong"}
INT = re.compile(r"[\d,]+\Z")
def normalized(node):
    return " ".join(node.text_content().split())


def numbers(fields):
    return [int(v.replace(",", "")) for item in fields
            if INT.fullmatch(v := item.removeprefix("$").strip())]


def parse_schedules(body: bytes) -> dict[str, list[dict]]:
    """Extract security lines, not sector subtotals or funds held as collateral."""
    tree = html.fromstring(body)
    rows: dict[str, list[dict]] = {fund: [] for fund in FUNDS.values()}
    seen_values = {fund: set() for fund in FUNDS.values()}
    reported = {fund: set() for fund in FUNDS.values()}
    common_open = dict.fromkeys(FUNDS.values(), False)
    for table in tree.iter("table"):
        trs = table.xpath("./tr | ./tbody/tr | ./thead/tr")
        head = " ".join(normalized(tr).lower() for tr in trs[:6])
        if not all(word in head for word in ("security description", "shares", "value")):
            continue
        parents = table.xpath("preceding::*[self::p or self::div or self::b or self::font or self::span or self::strong]"
                              "[position() <= 96]")
        matches = (CAPTION.fullmatch(normalized(c)) for c in reversed(parents) if c.tag in HEADINGS)
        hit = next((m for m in matches if m), None)
        sector = hit.group(1).lower() if hit else None
        if sector not in FUNDS:
            continue
        fund = FUNDS[sector]
        for i, tr in enumerate(trs):
            fields = [normalized(cell) for cell in tr.xpath("./td | ./th")]
            clean = [x for x in fields if x and x != "$"]
            if not clean:
                continue
            name = clean[0]
            if name.upper().startswith("TOTAL COMMON STOCKS"):
                total = numbers(clean[1:])
                if not total and i + 1 < len(trs):
                    following = [normalized(c) for c in trs[i + 1].xpath("./td | ./th")]
                    if any("(cost" in v.lower() for v in following):
                        total = numbers(following)
                if len(total) == 1:
                    reported[fund].add(total[0])
                common_open[fund] = False
                break
            if name.upper().startswith("COMMON STOCKS"):
                common_open[fund] = True
                continue
            if name.upper().startswith(("SHORT TERM INVESTMENTS", "MONEY MARKET FUNDS",
                                        "TOTAL EQUITY", "SHORT-TERM INVESTMENTS", "SECURITIES LENDING")):
                common_open[fund] = False
                break
            amounts = numbers(clean[1:])
            if not common_open[fund] or len(clean) != 3 or len(amounts) != 2 or INT.fullmatch(name):
                continue
            shares, value = amounts
            name = re.sub(r"\s*(?:\([a-z]\))+\s*$", "", name, flags=re.I).strip()
            key = (name, shares, value)
            if min(shares, value) > 0 and key not in seen_values[fund]:
                seen_values[fund].add(key)
                rows[fund].append({"name_as_filed": name, "shares": shares, "value_usd": value})
    for fund, entries in rows.items():
        if len(entries) < 15:
            raise ValueError(f"{fund}: schedule only has {len(entries)} positions")
        actual = sum(i["value_usd"] for i in entries)
        if reported[fund] != {actual}:
            raise ValueError(f"{fund}: original common-stock total {sorted(reported[fund])} != extracted {actual}")
        entries.sort(key=lambda r: (-r["value_usd"], r["name_as_filed"]))
    return rows


def filings(rows: dict) -> list[dict]:
    columns = ("accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "form", "primaryDocument")
    out = []
    for items in zip(*(rows[c] for c in columns), strict=True):
        row = dict(zip(columns, items))
        stamp = row["reportDate"]
        if row["form"] != "N-CSR" or not stamp.endswith("-09-30") or not "2015" <= stamp[:4] <= "2024":
            continue
        accepted = datetime.fromisoformat(row["acceptanceDateTime"])
        if accepted.tzinfo is None or accepted.astimezone(timezone.utc).year != int(stamp[:4]):
            raise ValueError(f"unexpected publication timestamp for {stamp}")
        row["url"] = ("https://www.sec.gov/Archives/edgar/data/1064641/"
                      + row["accessionNumber"].replace("-", "") + "/" + row["primaryDocument"])
        out.append(row)
    out.sort(key=lambda x: x["reportDate"])
    if [r["reportDate"][:4] for r in out] != [str(y) for y in range(2015, 2025)]:
        raise ValueError("need exactly one original public snapshot per year")
    return out


class PublicSEC:
    def __init__(self, user_agent: str):
        if "@" not in user_agent:
            raise ValueError("SEC requests need a contact address")
        self.session = requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.last = 0.

    def get(self, url: str) -> bytes:
        time.sleep(max(0., .25 - (time.monotonic() - self.last)))
        self.last = time.monotonic()
        response = self.session.get(url, timeout=20)
        response.raise_for_status()
        return response.content


def capture_archives(source: PublicSEC) -> dict:
    index = json.loads(source.get("https://data.sec.gov/submissions/CIK0001064641.json"))
    snapshots = []
    for row in filings(index["filings"]["recent"]):
        data = source.get(row["url"])
        positions = parse_schedules(data)
        snapshots.append({"filing": row, "source_sha256": hashlib.sha256(data).hexdigest(),
                          "securities": positions})
        print(row["reportDate"], ", ".join(f"{f}:{len(r)}" for f, r in positions.items()), flush=True)
    return {"scope": "NCSR_RECONCILED_SECURITY_LINES_NOT_ISSUER_ADMISSION", "snapshots": snapshots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-agent", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = capture_archives(PublicSEC(args.user_agent))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, sort_keys=True, indent=2)


if __name__ == "__main__":
    main()
