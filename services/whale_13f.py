"""Quarter-over-quarter 13F ownership changes from SEC EDGAR."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Iterable

import requests

from services import sec_filings

log = logging.getLogger("whale13f")

_RAW_NAME_TICKER = {
    "NVIDIA": "NVDA", "MICROSOFT": "MSFT", "ALPHABET": "GOOGL",
    "TAIWAN SEMICONDUCTOR": "TSM", "ADVANCED MICRO DEVICES": "AMD", "BROADCOM": "AVGO",
    "ASML": "ASML", "MICRON TECHNOLOGY": "MU", "APPLIED MATERIALS": "AMAT",
    "LAM RESEARCH": "LRCX", "INTEL": "INTC", "MARVELL TECHNOLOGY": "MRVL",
    "PALANTIR TECHNOLOGIES": "PLTR", "LOCKHEED MARTIN": "LMT", "RTX": "RTX",
    "RAYTHEON": "RTX", "NORTHROP GRUMMAN": "NOC", "GENERAL DYNAMICS": "GD",
    "L3HARRIS TECHNOLOGIES": "LHX", "TRANSDIGM": "TDG", "HUNTINGTON INGALLS": "HII",
    "PALO ALTO NETWORKS": "PANW", "FORTINET": "FTNT", "CROWDSTRIKE": "CRWD",
    "ZSCALER": "ZS", "CYBERARK": "CYBR", "CLOUDFLARE": "NET", "OKTA": "OKTA",
    "SENTINELONE": "S", "FREEPORT-MCMORAN": "FCX", "BHP": "BHP", "RIO TINTO": "RIO",
    "SOUTHERN COPPER": "SCCO", "CAMECO": "CCJ", "MP MATERIALS": "MP", "ALBEMARLE": "ALB",
    "ELI LILLY": "LLY", "NOVO NORDISK": "NVO", "MEDTRONIC": "MDT",
    "THERMO FISHER": "TMO", "ABBOTT LABORATORIES": "ABT", "DANAHER": "DHR",
    "STRYKER": "SYK", "INTUITIVE SURGICAL": "ISRG", "XYLEM": "XYL", "ECOLAB": "ECL",
    "AMERICAN WATER WORKS": "AWK", "JPMORGAN": "JPM", "GOLDMAN SACHS": "GS",
    "MORGAN STANLEY": "MS", "BANK OF AMERICA": "BAC", "WELLS FARGO": "WFC",
    "ROCKET LAB": "RKLB", "IRIDIUM": "IRDM", "AST SPACEMOBILE": "ASTS",
    "INTERNATIONAL BUSINESS MACHINES": "IBM", "CONSTELLATION ENERGY": "CEG",
    "VISTRA": "VST", "EATON": "ETN", "QUANTA SERVICES": "PWR", "GE VERNOVA": "GEV",
    "VERTIV": "VRT", "DUKE ENERGY": "DUK", "ENTERGY": "ETR", "IONQ": "IONQ",
    "RIGETTI": "RGTI", "D-WAVE": "QBTS", "INFOSYS": "INFY", "ALIBABA": "BABA",
}

_SUFFIXES = re.compile(
    r"\b(CORP|CORPORATION|INC|INCORPORATED|CO|COMPANY|LTD|LIMITED|PLC|NV|SA|AG|"
    r"ADR|ADS|HLDG|HLDGS|HOLDING|HOLDINGS|GROUP|THE|COM|CL A|CLASS A|CL B|CLASS B|"
    r"SPON|SPONSORED|NEW|REIT|PARTNERS|LP)\b"
)


def _norm(name: str) -> str:
    value = re.sub(r"[.,/&'\"()-]", " ", (name or "").upper())
    value = _SUFFIXES.sub(" ", value)
    return re.sub(r"\s+", " ", value).strip()


_NAME_TICKER = {_norm(name): ticker for name, ticker in _RAW_NAME_TICKER.items()}


def match_ticker(issuer: str) -> str | None:
    normalized = _norm(issuer)
    if normalized in _NAME_TICKER:
        return _NAME_TICKER[normalized]
    for name, ticker in _NAME_TICKER.items():
        name_tokens = set(name.split())
        normalized_tokens = set(normalized.split())
        if len(name_tokens) >= 2 and name_tokens.issubset(normalized_tokens):
            return ticker
    return None


@dataclass
class Holding13F:
    actor: str
    ticker: str
    issuer: str
    value_usd: float
    shares: float
    direction: str
    delta_shares: float
    delta_pct: float | None
    filed_at: str
    accession: str

    @property
    def value(self) -> float:
        return self.value_usd

    def as_dict(self) -> dict:
        pct = "new" if self.delta_pct is None else f"{self.delta_pct:+.1f}%"
        detail = (f"{self.issuer}: {self.direction}, {self.shares:,.0f} shares; "
                  f"change {self.delta_shares:+,.0f} ({pct})")
        return {
            "ticker": self.ticker, "source": "sec_13f", "event_type": "13f_change",
            "actor": self.actor, "direction": self.direction, "shares": self.shares,
            "delta_shares": self.delta_shares, "delta_pct": self.delta_pct,
            "value_usd": self.value_usd, "filed_at": self.filed_at,
            "accession": self.accession, "detail": detail,
            "fingerprint": sec_filings.fingerprint(
                "13f", self.actor, self.ticker, self.accession, self.direction,
                self.shares, self.delta_shares
            ),
        }


def _local(tag: str) -> str:
    return tag.split("}")[-1]


def _to_float(text: str | None) -> float:
    try:
        return float(str(text or "0").replace(",", "").strip())
    except ValueError:
        return 0.0


def _info_table_url(cik: str, accession: str, primary_doc: str,
                    contact_email: str) -> str | None:
    base = (f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
            f"{accession.replace('-', '')}")
    response = requests.get(
        f"{base}/index.json", headers=sec_filings.headers(contact_email), timeout=25
    )
    response.raise_for_status()
    names = []
    for item in (response.json().get("directory", {}) or {}).get("item", []):
        name = str(item.get("name", ""))
        low = name.lower()
        if low.endswith(".xml") and name != primary_doc and "primary_doc" not in low:
            names.append(name)
    names.sort(key=lambda name: (0 if any(key in name.lower() for key in
                                         ("info", "table", "13f")) else 1, name))
    return f"{base}/{names[0]}" if names else None


def _filing_holdings(cik: str, accession: str, primary_doc: str,
                     contact_email: str, universe: set[str]) -> dict[str, dict]:
    url = _info_table_url(cik, accession, primary_doc, contact_email)
    if not url:
        return {}
    response = requests.get(url, headers=sec_filings.headers(contact_email), timeout=25)
    response.raise_for_status()
    root = ET.fromstring(response.content)
    out: dict[str, dict] = {}
    for info in root.iter():
        if _local(info.tag) != "infoTable":
            continue
        issuer = ""
        value = shares = 0.0
        for child in info.iter():
            tag = _local(child.tag)
            if tag == "nameOfIssuer":
                issuer = (child.text or "").strip()
            elif tag == "value":
                # SEC requires nearest-dollar 13F values for filings from
                # January 3, 2023 onward. Current filings must not be scaled.
                value = _to_float(child.text)
            elif tag == "sshPrnamt":
                shares = _to_float(child.text)
        ticker = match_ticker(issuer)
        if ticker and ticker in universe:
            existing = out.setdefault(ticker, {"issuer": issuer, "value_usd": 0.0, "shares": 0.0})
            existing["value_usd"] += value
            existing["shares"] += shares
    return out


def fetch_institution_changes(cik: str, label: str, contact_email: str,
                              universe: Iterable[str], min_change_pct: float = 5.0) -> list[Holding13F]:
    universe_set = {str(t).upper() for t in universe}
    try:
        payload = sec_filings.company_submissions(contact_email, str(cik).zfill(10))
        recent = (payload.get("filings", {}) or {}).get("recent", {})
        filings = []
        for form, accession, primary, filed in zip(
                recent.get("form", []), recent.get("accessionNumber", []),
                recent.get("primaryDocument", []), recent.get("filingDate", [])):
            if form == "13F-HR":
                filings.append((str(accession), str(primary), str(filed)))
            if len(filings) == 2:
                break
        if len(filings) < 2:
            return []
        current = _filing_holdings(str(cik), filings[0][0], filings[0][1],
                                   contact_email, universe_set)
        previous = _filing_holdings(str(cik), filings[1][0], filings[1][1],
                                    contact_email, universe_set)
    except Exception as exc:
        log.info("13F change fetch failed for %s (%s): %s", label, cik, exc)
        return []

    out: list[Holding13F] = []
    for ticker in sorted(set(current) | set(previous)):
        cur = current.get(ticker)
        prev = previous.get(ticker)
        issuer = str((cur or prev or {}).get("issuer") or ticker)
        if cur is None:
            cur = {"issuer": issuer, "value_usd": 0.0, "shares": 0.0}
        if prev is None:
            prev = {"issuer": issuer, "value_usd": 0.0, "shares": 0.0}
        cur_shares = float(cur["shares"])
        prev_shares = float(prev["shares"])
        delta = cur_shares - prev_shares
        if prev_shares <= 0 and cur_shares > 0:
            direction, delta_pct = "new_position", None
        elif cur_shares <= 0 and prev_shares > 0:
            direction, delta_pct = "exited", -100.0
        else:
            delta_pct = delta / prev_shares * 100.0 if prev_shares else None
            if delta_pct is None or abs(delta_pct) < min_change_pct:
                continue
            direction = "increased" if delta > 0 else "reduced"
        out.append(Holding13F(
            actor=label, ticker=ticker, issuer=issuer,
            value_usd=float(cur.get("value_usd") or 0.0), shares=cur_shares,
            direction=direction, delta_shares=delta, delta_pct=delta_pct,
            filed_at=filings[0][2], accession=filings[0][0],
        ))
    return out


def scan_changes(tracked: dict[str, str], contact_email: str,
                 universe: Iterable[str]) -> dict[str, list[Holding13F]]:
    by_ticker: dict[str, list[Holding13F]] = {}
    for cik, label in tracked.items():
        for event in fetch_institution_changes(cik, label, contact_email, universe):
            by_ticker.setdefault(event.ticker, []).append(event)
    return by_ticker


def positive_only(events: dict[str, list[Holding13F]]) -> dict[str, list[Holding13F]]:
    positive = {"new_position", "increased"}
    return {
        ticker: [event for event in rows if event.direction in positive]
        for ticker, rows in events.items()
        if any(event.direction in positive for event in rows)
    }


def reconcile_positive_with_history(conn, events: dict[str, list[Holding13F]]) -> dict[str, list[Holding13F]]:
    """Drop a live positive classification contradicted by the same stored filing."""
    positive = {"new_position", "increased"}
    reconciled: dict[str, list[Holding13F]] = {}
    for ticker, rows in events.items():
        kept: list[Holding13F] = []
        for event in rows:
            stored = conn.execute(
                """SELECT direction FROM smart_money_events
                   WHERE source='sec_13f' AND ticker=? AND actor=? AND accession=?
                   ORDER BY id DESC LIMIT 1""",
                (event.ticker, event.actor, event.accession),
            ).fetchone()
            if stored is not None and str(stored["direction"]) not in positive:
                log.warning(
                    "ignored conflicting positive 13F classification for %s/%s accession=%s; stored=%s",
                    event.actor, event.ticker, event.accession, stored["direction"],
                )
                continue
            kept.append(event)
        if kept:
            reconciled[ticker] = kept
    return reconciled


def scan(tracked: dict[str, str], contact_email: str,
         universe: Iterable[str]) -> dict[str, list[Holding13F]]:
    """Compatibility entry point: only genuine positive changes reach scoring."""
    return positive_only(scan_changes(tracked, contact_email, universe))
