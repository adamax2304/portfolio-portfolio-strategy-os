"""First-party catalyst feeds: SEC, USAspending and ClinicalTrials.gov."""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from typing import Any, Iterable

import requests

from services import sec_filings

log = logging.getLogger("official_catalysts")

_SEC_NEGATIVE_FORMS = {"S-1", "S-3", "S-3ASR", "424B3", "424B4", "424B5", "144"}
_SEC_OWNERSHIP_FORMS = {"SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A"}
_SEC_TEXT_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("dilution", ("registered direct offering", "public offering", "at-the-market offering",
                  "sales agreement", "convertible note", "securities purchase agreement")),
    ("contract", ("material definitive agreement", "purchase order", "contract award")),
    ("acquisition", ("merger agreement", "business combination", "acquisition agreement")),
    ("guidance", ("financial guidance", "updates its outlook", "revises its outlook")),
    ("bankruptcy", ("chapter 11", "bankruptcy", "going concern")),
    ("management_change", ("chief executive officer resigned", "chief financial officer resigned")),
    ("investigation", ("subpoena", "government investigation", "formal investigation")),
)


def _classify_sec_text(form: str, excerpt: str) -> tuple[str, bool, str]:
    upper_form = form.upper()
    text = excerpt.lower()
    if upper_form in _SEC_NEGATIVE_FORMS:
        event_type = "insider_sell" if upper_form == "144" else "dilution"
        return event_type, True, "negative"
    if upper_form in _SEC_OWNERSHIP_FORMS:
        return "ownership_filing", True, "unknown"
    for event_type, patterns in _SEC_TEXT_PATTERNS:
        if any(pattern in text for pattern in patterns):
            sentiment = "negative" if event_type in {
                "dilution", "bankruptcy", "management_change", "investigation"
            } else "positive"
            return event_type, True, sentiment
    return "sec_filing", False, "unknown"


def collect_sec(cfg, universe: Iterable[str], *, session=requests,
                filings: list[sec_filings.SecFiling] | None = None) -> list[dict[str, Any]]:
    settings = cfg.official_catalysts_cfg.get("sec", {})
    if not settings.get("enabled", True):
        return []
    forms = settings.get("forms", [
        "8-K", "6-K", "4", "4/A", "SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A",
        "S-1", "S-3", "S-3ASR", "424B3", "424B4", "424B5", "144",
    ])
    if filings is None:
        watched = tuple(universe)
        feed_count = max(int(settings.get("feed_count", 200)), 1)
        filings = []
        seen: set[tuple[str, str]] = set()
        # EDGAR's current-filings endpoint rejects oversized page requests.
        for start in range(0, feed_count, 100):
            page = sec_filings.latest_filings(
                cfg.sec_contact_email, watched, forms,
                count=min(100, feed_count - start), start=start, session=session,
            )
            for filing in page:
                key = (filing.cik, filing.accession)
                if key not in seen:
                    seen.add(key)
                    filings.append(filing)
    out: list[dict[str, Any]] = []
    min_form4_value = float(settings.get("min_form4_value_usd", 25_000))
    for filing in filings:
        if filing.form in {"4", "4/A"}:
            try:
                transactions = sec_filings.form4_transactions(
                    cfg.sec_contact_email, filing, session=session
                )
            except Exception as exc:
                log.info("Form 4 detail failed for %s: %s", filing.ticker, exc)
                transactions = []
            for tx in transactions:
                value = float(tx.get("value_usd") or 0.0)
                direction = str(tx["direction"])
                timing_eligible = bool(tx.get("timing_signal_eligible"))
                context = str(tx.get("transaction_context") or "OTHER")
                out.append({
                    "event_kind": "sec", "ticker": filing.ticker,
                    "event_type": (
                        "insider_buy" if direction == "buy" and timing_eligible
                        else "insider_sell" if direction == "sell"
                        else "ownership_context"
                    ),
                    "headline": f"SEC Form 4: {tx['detail']}", "url": filing.index_url,
                    "source": "SEC EDGAR", "published_at": filing.filed_at,
                    "eligible": value >= min_form4_value and (
                        direction == "sell" or timing_eligible
                    ),
                    "sentiment": (
                        "positive" if direction == "buy" and timing_eligible
                        else "negative" if direction == "sell" else "neutral"
                    ),
                    "direction": direction, "value_usd": value,
                    "transaction_context": context,
                    "accession": filing.accession, "smart_money_event": tx,
                })
            continue
        excerpt = ""
        try:
            excerpt = sec_filings.filing_excerpt(
                cfg.sec_contact_email, filing,
                limit=int(settings.get("excerpt_chars", 3500)), session=session,
            )
        except Exception as exc:
            log.info("SEC excerpt failed for %s %s: %s", filing.ticker, filing.form, exc)
        event_type, eligible, sentiment = _classify_sec_text(filing.form, excerpt)
        out.append({
            "event_kind": "sec", "ticker": filing.ticker, "event_type": event_type,
            "headline": f"SEC {filing.form}: {filing.company}", "url": filing.index_url,
            "source": "SEC EDGAR", "published_at": filing.filed_at,
            "eligible": eligible, "sentiment": sentiment, "form": filing.form,
            "accession": filing.accession, "excerpt": excerpt,
        })
    return out


def _normalize_name(value: str) -> str:
    value = re.sub(r"[^A-Z0-9 ]", " ", value.upper())
    return " ".join(value.split())


def _recipient_ticker(name: str, aliases: dict[str, list[str]]) -> str | None:
    normalized = _normalize_name(name)
    matches: list[tuple[int, str]] = []
    for ticker, values in aliases.items():
        for alias in values:
            candidate = _normalize_name(str(alias))
            if candidate and candidate in normalized:
                matches.append((len(candidate), ticker.upper()))
    return max(matches)[1] if matches else None


def collect_federal_awards(cfg, *, now: date | None = None,
                           session=requests) -> list[dict[str, Any]]:
    settings = cfg.official_catalysts_cfg.get("federal_awards", {})
    aliases = settings.get("recipient_aliases", {})
    if not settings.get("enabled", True) or not aliases:
        return []
    now = now or date.today()
    start = now - timedelta(days=max(int(settings.get("lookback_days", 7)), 1))
    search_terms = list(dict.fromkeys(
        str(alias) for values in aliases.values() for alias in values
    ))
    body = {
        "limit": int(settings.get("max_results", 100)), "page": 1,
        "sort": "Action Date", "order": "desc",
        "filters": {
            "time_period": [{"start_date": start.isoformat(), "end_date": now.isoformat()}],
            "award_type_codes": ["A", "B", "C", "D"],
            "recipient_search_text": search_terms,
        },
        "fields": ["Award ID", "Recipient Name", "Transaction Amount", "Action Date",
                   "Awarding Agency", "Transaction Description"],
    }
    response = session.post(
        "https://api.usaspending.gov/api/v2/search/spending_by_transaction/",
        json=body, timeout=45,
    )
    response.raise_for_status()
    minimum = float(settings.get("min_transaction_amount_usd", 500_000))
    out: list[dict[str, Any]] = []
    for row in response.json().get("results", []):
        ticker = _recipient_ticker(str(row.get("Recipient Name") or ""), aliases)
        if not ticker:
            continue
        amount = float(row.get("Transaction Amount") or 0.0)
        award_id = str(row.get("Award ID") or "")
        description = str(row.get("Transaction Description") or "").strip()
        out.append({
            "event_kind": "federal_award", "ticker": ticker,
            "event_type": "federal_contract", "headline": (
                f"Federal award ${amount:,.0f}: {description[:220]}" if description
                else f"Federal award transaction ${amount:,.0f}"
            ),
            "url": ("https://www.usaspending.gov/award/"
                    + str(row.get("generated_internal_id") or award_id)),
            "source": "USAspending", "published_at": row.get("Action Date"),
            "eligible": amount >= minimum, "sentiment": "positive" if amount > 0 else "neutral",
            "amount_usd": amount, "award_id": award_id,
            "agency": row.get("Awarding Agency"), "recipient": row.get("Recipient Name"),
            "description": description,
        })
    return out


def collect_clinical_trials(cfg, *, now: date | None = None,
                            session=requests) -> list[dict[str, Any]]:
    settings = cfg.official_catalysts_cfg.get("clinical_trials", {})
    sponsors = settings.get("sponsors", {})
    if not settings.get("enabled", True) or not sponsors:
        return []
    now = now or date.today()
    cutoff = now - timedelta(days=max(int(settings.get("lookback_days", 3)), 1))
    out: list[dict[str, Any]] = []
    negative_statuses = {"TERMINATED", "SUSPENDED", "WITHDRAWN"}
    for ticker, sponsor in sponsors.items():
        try:
            response = session.get(
                "https://clinicaltrials.gov/api/v2/studies",
                params={"query.spons": sponsor, "pageSize": int(settings.get("page_size", 5)),
                        "format": "json", "sort": "LastUpdatePostDate:desc"},
                timeout=30,
            )
            response.raise_for_status()
        except Exception as exc:
            log.info("ClinicalTrials fetch failed for %s: %s", ticker, exc)
            continue
        for study in response.json().get("studies", []):
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            status_module = protocol.get("statusModule", {})
            nct_id = str(identification.get("nctId") or "")
            updated = str((status_module.get("lastUpdatePostDateStruct") or {}).get("date") or "")
            try:
                if datetime.fromisoformat(updated).date() < cutoff:
                    continue
            except ValueError:
                continue
            status = str(status_module.get("overallStatus") or "UNKNOWN").upper()
            has_results = bool(study.get("hasResults"))
            if status in negative_statuses:
                event_type, eligible, sentiment = "clinical_trial_setback", True, "negative"
            elif has_results:
                event_type, eligible, sentiment = "clinical_trial_results", True, "unknown"
            elif status == "NOT_YET_RECRUITING":
                event_type, eligible, sentiment = "clinical_trial_started", True, "positive"
            else:
                event_type, eligible, sentiment = "clinical_trial_update", False, "unknown"
            title = str(identification.get("briefTitle") or nct_id)
            out.append({
                "event_kind": "clinical_trial", "ticker": str(ticker).upper(),
                "event_type": event_type, "headline": f"{nct_id} {status}: {title[:220]}",
                "url": f"https://clinicaltrials.gov/study/{nct_id}",
                "source": "ClinicalTrials.gov", "published_at": updated,
                "eligible": eligible, "sentiment": sentiment, "nct_id": nct_id,
                "status": status, "has_results": has_results, "sponsor": sponsor,
            })
    return out


def collect_13f_changes(cfg, universe: Iterable[str]) -> list[dict[str, Any]]:
    """Daily refresh; dedupe makes unchanged quarterly filings a no-op."""
    whale_cfg = cfg.whale_cfg
    if not whale_cfg.get("thirteen_f_enabled", True):
        return []
    from services import whale_13f
    changes = whale_13f.scan_changes(
        whale_cfg.get("tracked_institutions", {}), cfg.sec_contact_email, universe
    )
    out: list[dict[str, Any]] = []
    for ticker, events in changes.items():
        for event in events:
            payload = event.as_dict()
            positive = event.direction in {"new_position", "increased"}
            out.append({
                "event_kind": "sec", "ticker": ticker,
                "event_type": ("institutional_accumulation" if positive
                               else "institutional_reduction"),
                "headline": f"13F {event.actor}: {payload['detail']}",
                "url": "https://www.sec.gov/edgar/search/",
                "source": "SEC 13F", "published_at": event.filed_at,
                "eligible": False,  # delayed confirmation, never a standalone wake-up
                "sentiment": "positive" if positive else "negative",
                "accession": event.accession, "smart_money_event": payload,
            })
    return out


def collect_official(cfg, *, now: date | None = None,
                     session=requests) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        out.extend(collect_federal_awards(cfg, now=now, session=session))
    except Exception:
        log.exception("USAspending catalyst collection failed")
    try:
        out.extend(collect_clinical_trials(cfg, now=now, session=session))
    except Exception:
        log.exception("ClinicalTrials catalyst collection failed")
    return out
