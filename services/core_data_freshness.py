"""Cheap CORE publication surveillance; observations are not investment facts."""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import requests

from services import core_ig_qs, core_strategy_context, db, news, sec_filings

VERSION = "CORE-DATA-v1.0"
ALIASES = {
    "AVGO": ("broadcom",), "TSM": ("tsmc", "taiwan semiconductor"),
    "MU": ("micron",), "ANET": ("arista",), "ETN": ("eaton",),
    "GEV": ("ge vernova",), "PWR": ("quanta services",),
    "BWXT": ("bwxt", "bw x technologies"), "WMB": ("williams companies",),
    "EQIX": ("equinix",), "KKR": ("kkr",), "ISRG": ("intuitive surgical",),
}
MATERIAL_TYPES = {
    "earnings", "guidance", "filing", "dilution", "acquisition", "bankruptcy",
    "recall", "regulation", "lawsuit", "contract", "management_change",
}
FORMS = ("10-Q", "10-K", "20-F", "40-F", "8-K", "6-K")


def instant(value):
    try:
        point = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        # Legacy local receipts use the configured host's Cyprus timezone.
        if point.tzinfo is None:
            point = point.replace(tzinfo=ZoneInfo("Asia/Nicosia"))
        return point.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def exists(conn, table):
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (table,)).fetchone())


def ensure_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS core_publication_checks(
        ticker TEXT PRIMARY KEY,checked_at TEXT NOT NULL,last_success_at TEXT,
        status TEXT NOT NULL,payload_json TEXT NOT NULL,error TEXT)""")
    conn.commit()


class _BoundedSession:
    def get(self, url, **kwargs):
        kwargs["timeout"] = min(float(kwargs.get("timeout", 6)), 6)
        return requests.get(url, **kwargs)


def refresh(cfg, conn, *, now=None, force=False):
    """Metadata daily, cached calendar every six hours; zero model/search calls."""
    current = now or datetime.now(timezone.utc)
    ensure_schema(conn)
    targets = {t: core_ig_qs.research_definition(cfg, t) for t in core_ig_qs.research_tickers(cfg, conn)}
    result = {"version": VERSION, "as_of": current.isoformat(), "targets": len(targets),
              "filing_checks": {}, "llm_calls": 0, "document_downloads": 0}
    deadline = time.monotonic() + 90
    for ticker in targets:
        if ticker in core_ig_qs.ETF_LOOKTHROUGH:
            continue
        old = conn.execute("SELECT * FROM core_publication_checks WHERE ticker=?", (ticker,)).fetchone()
        checked = instant(old["checked_at"]) if old else None
        ttl = timedelta(hours=24 if old and old["status"] == "OK" else 1)
        if not force and checked and timedelta(0) <= current - checked < ttl:
            result["filing_checks"][ticker] = "CACHED_" + old["status"]
            continue
        if time.monotonic() >= deadline:
            result["filing_checks"][ticker] = "DEFERRED_DEADLINE"
            continue
        try:
            filings = sec_filings.recent_company_filings(
                cfg.sec_contact_email, ticker, FORMS, limit=25, session=_BoundedSession())
            values = [{"form": f.form, "filed_at": f.filed_at,
                       "accession": f.accession, "url": sec_filings.filing_document_url(f)}
                      for f in filings if f.filed_at <= current.date().isoformat()]
            if not values:
                raise ValueError("NO_VERIFIED_ISSUER_FILINGS")
            # Only the newest event filing needs a cheap materiality check.
            # A new director/dividend form is not automatically new business evidence.
            update = next((v for v in values if v["form"] in {"8-K", "6-K"}), None)
            previous = {v["accession"]: v for v in
                        (json.loads(old["payload_json"]).get("filings") or [])} if old else {}
            if update:
                cached = previous.get(update["accession"]) or {}
                if cached.get("materiality_status") == "CHECKED":
                    update.update({k: cached[k] for k in ("materiality_status", "event_type", "material", "sentiment")})
                else:
                    from services import official_catalysts
                    filing = next(f for f in filings if f.accession == update["accession"])
                    try:
                        result["document_downloads"] += 1
                        excerpt = sec_filings.filing_excerpt(cfg.sec_contact_email, filing,
                            limit=5000, session=_BoundedSession())
                        if not excerpt.strip():
                            raise ValueError("empty event filing excerpt")
                        event_type, material, sentiment = official_catalysts._classify_sec_text(filing.form, excerpt)
                        if re.search(r"quarterly (?:financial )?results|reports (?:third|second|first|fourth).{0,30}quarter|item\s+2\.02", excerpt, re.I):
                            event_type, material = "earnings", True
                        update.update(materiality_status="CHECKED", event_type=event_type,
                                      material=material, sentiment=sentiment)
                    except Exception:
                        update.update(materiality_status="UNAVAILABLE", material=False)
            payload, status, error = {"filings": values}, "OK", None
            if update and update.get("materiality_status") == "UNAVAILABLE":
                status, error = "PARTIAL", "EVENT_TEXT_UNAVAILABLE"
            success = (now or datetime.now(timezone.utc)).isoformat()
        except Exception as exc:
            payload = json.loads(old["payload_json"]) if old else {"filings": []}
            status, error = "UNAVAILABLE", type(exc).__name__
            success = old["last_success_at"] if old else None
        conn.execute("""INSERT INTO core_publication_checks VALUES(?,?,?,?,?,?)
            ON CONFLICT(ticker) DO UPDATE SET checked_at=excluded.checked_at,
            last_success_at=excluded.last_success_at,status=excluded.status,
            payload_json=excluded.payload_json,error=excluded.error""",
            (ticker, (now or datetime.now(timezone.utc)).isoformat(), success, status, json.dumps(payload), error))
        conn.commit()
        result["filing_checks"][ticker] = status
    from services import event_calendar
    try:
        # Reuse the existing provider, cache and caps, not a second event calendar.
        companies = [t for t in targets if t not in core_ig_qs.ETF_LOOKTHROUGH]
        result["calendar"] = event_calendar.refresh(cfg, conn, companies, now=current)
    except Exception as exc:
        conn.rollback()
        result["calendar"] = {"status": "error", "error": type(exc).__name__}
    try:
        funds = [t for t in targets if t in core_ig_qs.ETF_LOOKTHROUGH]
        due = [t for t in funds if not instant(db.get_setting(conn, "core_fund_actions_checked:" + t))
               or current - instant(db.get_setting(conn, "core_fund_actions_checked:" + t)) >= timedelta(hours=24)]
        if not cfg.alpaca_api_key or not cfg.alpaca_api_secret:
            result["fund_actions"] = {"status": "NOT_CONFIGURED", "checked": 0}
        elif due:
            events = event_calendar.fetch_alpaca_actions(cfg, due, current.date(), current.date() + timedelta(days=21))
            for event in events:
                db.save_calendar_event(conn, event)
            for ticker in due:
                db.set_setting(conn, "core_fund_actions_checked:" + ticker,
                               (now or datetime.now(timezone.utc)).isoformat())
            result["fund_actions"] = {"status": "OK", "checked": len(due), "events": len(events)}
        else:
            result["fund_actions"] = {"status": "CACHED", "checked": 0}
    except Exception as exc:
        conn.rollback()
        result["fund_actions"] = {"status": "UNAVAILABLE", "error": type(exc).__name__}
    result["status"] = ("PARTIAL" if result["calendar"].get("status") in {"error", "degraded"}
        or result["fund_actions"].get("status") in {"NOT_CONFIGURED", "UNAVAILABLE"}
        or any(v in {"UNAVAILABLE", "CACHED_UNAVAILABLE", "PARTIAL", "CACHED_PARTIAL", "DEFERRED_DEADLINE"}
               for v in result["filing_checks"].values()) else "OK")
    return result


def _issuer_match(ticker, headline):
    return news.headline_matches_ticker(headline, ticker) or any(
        re.search(r"\b" + re.escape(alias) + r"\b", headline, re.I)
        for alias in ALIASES.get(ticker, ()))


def record_news_check(cfg, conn, tickers, provider_status, *, now=None):
    """A zero-headline lookup still needs a receipt; it is not 'no news exists'."""
    if not core_ig_qs.enabled(cfg):
        return
    current = now or datetime.now(timezone.utc)
    targets = set(core_ig_qs.research_tickers(cfg, conn))
    for ticker in targets.intersection(tickers):
        db.set_setting(conn, "core_news_lookup:" + ticker, json.dumps({
            "checked_at": current.isoformat(), "status": "LOOKUP_REQUESTED",
            "providers": {k: {f: v.get(f) for f in ("status", "calls", "items", "error")}
                          for k, v in provider_status.items() if isinstance(v, dict)},
            "limitation": "Provider lookup is not proof of exhaustive news coverage"}))


def _events(conn, ticker, current):
    """Route material negative news too; never turn a headline into accounting."""
    if not exists(conn, "market_events"):
        return []
    result = {}
    for row in conn.execute("SELECT * FROM market_events WHERE ticker=? ORDER BY id DESC LIMIT 100", (ticker,)):
        row = dict(row)
        if row["event_type"] not in MATERIAL_TYPES or row["event_kind"] in {"market", "technical"}:
            continue
        published, available = instant(row["occurred_at"]), instant(row["created_at"])
        if not published or not available or published > current or available > current:
            continue
        if current - published > timedelta(days=90):
            continue
        payload = json.loads(row.get("payload_json") or "{}")
        headline = row.get("headline") or ""
        if row["event_kind"] == "news":
            tier = payload.get("source_tier") or news.source_tier(row.get("source") or "", {})
            if tier not in {"official", "trusted"} and not payload.get("corroborating_sources"):
                continue
            if not _issuer_match(ticker, headline) or float(payload.get("relevance") or 0) < 2:
                continue
            if re.search(r"preview|what to expect|set to report|earnings date|earnings call transcript", headline, re.I):
                continue
        else:
            url = row.get("url") or ""
            if not url.startswith("https://www.sec.gov/") and not _issuer_match(ticker, headline):
                continue
        key = row["event_type"]
        if key not in result:
            result[key] = {"event_id": row["id"], "type": key, "headline": headline[:700],
                "url": row.get("url"), "source": row.get("source"),
                "published_at": row["occurred_at"], "available_at": row["created_at"],
                "evidence_status": "REVIEW_HINT_NOT_FINANCIAL_FACT"}
    return list(result.values())


def attach(conn, ticker, record, *, now=None):
    current = now or datetime.now(timezone.utc)
    result = dict(record)
    # Retain previously reviewed observations; elapsed TTL must not churn fingerprints.
    events = {e.get("event_key") or e.get("type", str(e)): e for e in result.get("material_events") or []}
    for event in _events(conn, ticker, current):
        old = events.get(event["type"])
        if not old or (instant(event["published_at"]) or current) >= (instant(old.get("published_at")) or datetime.min.replace(tzinfo=timezone.utc)):
            events[event["type"]] = event
    data = {"version": VERSION}
    if exists(conn, "core_publication_checks"):
        row = conn.execute("SELECT * FROM core_publication_checks WHERE ticker=?", (ticker,)).fetchone()
        if row and instant(row["checked_at"]) and instant(row["checked_at"]) <= current:
            data["filings"] = {k: row[k] for k in ("checked_at", "last_success_at", "status", "error")}
            dates = [(record.get("company_facts") or {}).get("filed_at"),
                     (record.get("primary_reconciliation") or {}).get("published_at")]
            anchor = max(str(v or "")[:10] for v in dates)
            filings = json.loads(row["payload_json"]).get("filings") or []
            data["filings"]["event_filings"] = [{k: f.get(k) for k in (
                "form", "filed_at", "url", "materiality_status", "event_type", "material")}
                for f in filings if f["form"] in {"8-K", "6-K"}][:1]
            if ticker == "TSM":
                filings = [f for f in filings if not (f["form"] == "6-K" and any(
                    term in f["url"].casefold() for term in ("monthend", "dividend", "board", "fsx", "sony")))]
            selected = []
            for group in ({"10-Q", "10-K", "20-F", "40-F"}, {"8-K", "6-K"}):
                selected.extend(next(([f] for f in filings if f["form"] in group), []))
            updates = [f for f in selected if f["filed_at"] > anchor
                       and (f["form"] not in {"8-K", "6-K"} or f.get("material") is True)]
            result["unreviewed_publications"] = [f for f in updates
                if f["form"] in {"10-Q", "10-K", "20-F", "40-F"}
                and f["url"].rsplit("/", 1)[0] + "/" not in json.dumps(record.get("primary_reconciliation") or {})][:4]
            for filing in updates:
                key = "filing:" + filing["accession"]
                events[key] = {"event_key": key, "type": filing.get("event_type") or "filing", "url": filing["url"],
                    "headline": "New " + filing["form"] + " requires primary extraction",
                    "published_at": filing["filed_at"], "source": "SEC submissions",
                    "evidence_status": "REVIEW_HINT_NOT_FINANCIAL_FACT"}
    if exists(conn, "settings"):
        lookup = db.get_setting(conn, "core_news_lookup:" + ticker)
        if lookup:
            lookup = json.loads(lookup)
            if instant(lookup.get("checked_at")) and instant(lookup["checked_at"]) <= current:
                data["news"] = lookup
        checked = db.get_setting(conn, "calendar_checked:" + ticker)
        ok = db.get_setting(conn, "calendar_ok:" + ticker) == "1"
        point = instant(checked)
        data["calendar"] = {"checked_at": checked, "status": (
            "CURRENT" if ok and point and timedelta(0) <= current - point <= timedelta(hours=12)
            else "STALE" if point else "UNAVAILABLE"),
            "earnings_applicability": "NOT_APPLICABLE" if ticker in core_ig_qs.ETF_LOOKTHROUGH else "COMPANY"}
        if ticker in core_ig_qs.ETF_LOOKTHROUGH:
            checked = db.get_setting(conn, "core_fund_actions_checked:" + ticker)
            point = instant(checked)
            data["calendar"].update(checked_at=checked, status=(
                "CURRENT_ACTIONS_ONLY" if point and timedelta(0) <= current - point <= timedelta(hours=24)
                else "ACTIONS_UNAVAILABLE_OR_STALE"))
        if exists(conn, "corporate_calendar_events"):
            data["calendar"]["upcoming"] = [dict(r) for r in conn.execute(
                "SELECT event_type,event_date,event_time,source,confidence,last_seen_at FROM corporate_calendar_events "
                "WHERE ticker=? AND event_date>=? ORDER BY event_date LIMIT 5", (ticker, current.date().isoformat()))
                if not instant(r["last_seen_at"]) or instant(r["last_seen_at"]) <= current]
            earnings = [e for e in data["calendar"]["upcoming"] if e["event_type"] == "earnings"]
            data["calendar"]["earnings_date_status"] = (
                "NOT_APPLICABLE" if ticker in core_ig_qs.ETF_LOOKTHROUGH else
                "CONFIRMED_DATE" if any(e["confidence"] == "high" for e in earnings) else
                "ESTIMATED_DATE" if earnings else "DATE_UNAVAILABLE")
    if events:
        result["material_events"] = [events[k] for k in sorted(events)]
    result["data_freshness"] = data
    return result
