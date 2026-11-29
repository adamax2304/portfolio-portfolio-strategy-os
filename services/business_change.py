"""High-recall deterministic business-change discovery for Opportunity v3.

The module identifies research triggers; it never creates a BUY. Numeric
filing/release evidence is primary. Management language can support a trigger
but cannot create one without an economic observation.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import re
from statistics import median
from typing import Any, Iterable


RESEARCH_NOW = "RESEARCH_NOW"
WATCH = "WATCH"
IGNORE = "IGNORE"
RISK_REVIEW = "RISK_REVIEW"

STAGE_BUSINESS_LEADS = "BUSINESS_LEADS"
STAGE_EXPECTATIONS_FOLLOW = "EXPECTATIONS_FOLLOW"
STAGE_PRICE_FOLLOWS = "PRICE_FOLLOWS"
STAGE_NEGATIVE_RESET = "NEGATIVE_RESET"

POSITIVE_TRIGGER_CLASSES = {
    "ANALYST_REVISION", "ESTIMATE_REVISION", "REVENUE_INFLECTION", "SEGMENT_INFLECTION",
    "BACKLOG_INFLECTION", "ORDER_INFLECTION", "MARGIN_INFLECTION",
    "FCF_INFLECTION", "GUIDANCE_CHANGE", "CONTRACT",
    "CAPACITY_CONSTRAINT", "CUSTOMER_MIX_SHIFT", "END_MARKET_SHIFT",
    "PRICE_BUSINESS_DIVERGENCE", "INSIDER_CLUSTER", "STRATEGIC_INVESTMENT",
    "M&A_TRANSFORMATION",
}
NEGATIVE_TRIGGER_CLASSES = {
    "REVENUE_DECLINE", "SEGMENT_COLLAPSE", "BACKLOG_DECLINE", "ORDER_DECLINE",
    "MARGIN_COLLAPSE", "FCF_DETERIORATION", "GUIDANCE_CUT",
    "CUSTOMER_LOSS", "FUNDAMENTAL_RESET", "IMPAIRMENT",
    "BUSINESS_PERIMETER_CHANGE",
}

_OFFICIAL_TIERS = {"TIER_1", "TIER_2"}
_RESET_EVENTS = {
    "guidance_cut", "fundamental_reset", "impairment", "bankruptcy",
    "going_concern", "customer_loss", "accounting_change",
}
_CAPACITY_TERMS = (
    "capacity constrained", "supply constrained", "sold out", "booked through",
    "capacity reservation", "customer prepayment", "allocation", "long lead time",
    "expanding capacity", "capacity expansion", "plant expansion",
    "supply is the main constraint",
)
_EMERGING_MARKETS = (
    "ai", "cloud", "hyperscaler", "data center", "defense", "government",
    "robotics", "automotive",
)

# Parsers for a filing, earnings release, and earnings presentation frequently
# expose the same fact under a slightly different metric name. Availability is
# resolved across the current reporting cluster, so an explicit missing marker
# from one primary document cannot contradict an accepted fact from another.
_BUSINESS_FIELD_ALIASES = {
    "company_revenue_growth": "revenue_growth",
    "organic_revenue_growth": "revenue_growth",
    "free_cash_flow_prior": "free_cash_flow",
}


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "").replace("%", "").strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def _canonical_business_field(value: Any) -> str:
    """Normalize a field-state/gap label before cluster-level reconciliation."""
    field = str(value or "").split(":", 1)[0]
    return _BUSINESS_FIELD_ALIASES.get(field, field)


def source_tier(document: dict[str, Any]) -> str:
    explicit = str(document.get("source_tier") or "").lower()
    source = str(document.get("source") or "").lower()
    form = str(document.get("form") or document.get("document_type") or "").upper()
    if explicit in {"official", "primary"} or form in {"10-Q", "10-K", "6-K", "20-F", "40-F"}:
        return "TIER_1"
    if ("sec" in source or "investor relations" in source or "company release" in source
            or "earnings call" in source or explicit == "trusted"):
        return "TIER_2"
    if explicit in {"social", "opinion", "hint"}:
        return "HINT_ONLY"
    return "TIER_3"


def collect_recent_sec_documents(cfg: Any, *, session=None,
                                 filings: list[Any] | None = None) -> dict[str, Any]:
    """Bounded global filing discovery for Opportunity only.

    This is metadata/text ingestion, not a signal. The deterministic numerical
    parser still has to produce a trigger and all normal Opportunity gates run.
    """
    from services import sec_filings
    settings = getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}
    sec_settings = settings.get("global_sec_discovery") or {}
    if not sec_settings.get("enabled", True):
        return {"status": "disabled", "documents": [], "tickers": [], "errors": []}
    forms = sec_settings.get("forms", ["8-K", "6-K", "10-Q", "10-K", "20-F", "40-F"])
    limit = max(int(sec_settings.get("candidate_limit", 12)), 1)
    feed_count = max(int(sec_settings.get("feed_count", 500)), limit)
    page_size = min(max(int(sec_settings.get("page_size", 100)), 10), 100)
    max_pages = max(int(sec_settings.get(
        "max_pages", (feed_count + page_size - 1) // page_size
    )), 1)
    kwargs = {"session": session} if session is not None else {}
    errors = []
    try:
        pages_scanned = 0
        if filings is not None:
            rows = list(filings)
            pages_scanned = 1
        else:
            rows = []
            seen_accessions: set[str] = set()
            for page in range(max_pages):
                start = page * page_size
                if start >= feed_count:
                    break
                page_rows = sec_filings.latest_filings(
                    cfg.sec_contact_email, None, forms,
                    count=min(page_size, feed_count - start), start=start, **kwargs,
                )
                pages_scanned += 1
                for filing in page_rows:
                    accession = str(getattr(filing, "accession", "") or "")
                    if accession and accession in seen_accessions:
                        continue
                    if accession:
                        seen_accessions.add(accession)
                    rows.append(filing)
    except Exception as exc:
        return {"status": "degraded", "documents": [], "tickers": [],
                "errors": [str(exc)], "pages_scanned": locals().get("pages_scanned", 0),
                "feed_matches": len(locals().get("rows", [])), "pending": 0}
    selected = []
    seen = set()
    for filing in rows:
        ticker = str(getattr(filing, "ticker", "") or "").upper()
        if not ticker or ticker in seen:
            continue
        seen.add(ticker)
        selected.append(filing)
        if len(selected) >= limit:
            break
    documents = []
    excerpt_limit = int(sec_settings.get("excerpt_chars", 12000))
    for filing in selected:
        try:
            excerpt = sec_filings.filing_excerpt(
                cfg.sec_contact_email, filing, limit=excerpt_limit, **kwargs
            )
        except Exception as exc:
            errors.append(f"{getattr(filing, 'ticker', '?')}: {exc}")
            excerpt = ""
        documents.append({
            "ticker": str(filing.ticker).upper(), "source": "SEC EDGAR",
            "source_tier": "official", "form": filing.form,
            "published_at": filing.filed_at, "url": filing.index_url,
            "headline": f"SEC {filing.form}: {filing.company}",
            "excerpt": excerpt, "event_type": "sec_filing",
            "accession": filing.accession,
        })
    unique_matches = len({str(getattr(row, "ticker", "") or "").upper()
                          for row in rows if getattr(row, "ticker", None)})
    pending = max(unique_matches - len(selected), 0)
    status = "ok" if documents and not errors else "degraded" if documents else "empty"
    return {"status": status, "documents": documents,
            "tickers": [row["ticker"] for row in documents], "errors": errors,
            "pages_scanned": pages_scanned, "feed_matches": len(rows),
            "unique_matches": unique_matches, "pending": pending}


def _signed_pct(value: str) -> float | None:
    return _number(value.replace("up ", "").replace("down ", "-"))


def extract_text_metrics(text: str) -> dict[str, Any]:
    """Compatibility view over the evidence-first deterministic parser."""
    from services import opportunity_evidence
    result = opportunity_evidence.extract_document_evidence("TEXT", {
        "source": "deterministic text", "source_tier": "trusted",
        "published_at": datetime.now(timezone.utc).isoformat(), "text": text,
    })
    return opportunity_evidence.metrics_from_evidence(result["evidence"])


def normalize_document(ticker: str, document: dict[str, Any], *,
                       now: datetime | None = None) -> dict[str, Any]:
    from services import opportunity_evidence
    current = now or datetime.now(timezone.utc)
    extraction = opportunity_evidence.extract_document_evidence(ticker, document, now=current)
    evidence_rows = extraction["evidence"]
    metrics = opportunity_evidence.metrics_from_evidence(evidence_rows)
    tier = source_tier(document)
    document_date = (document.get("published_at") or document.get("filed_at")
                     or document.get("document_date"))
    stamp = _parse_time(document_date)
    age_days = ((current - stamp).total_seconds() / 86400.0) if stamp else None
    evidence = evidence_rows
    document_type = (document.get("form") or document.get("document_type")
                     or document.get("event_type"))
    identity = json.dumps({
        "ticker": ticker.upper(), "date": document_date,
        "source": document.get("source"), "type": document_type,
        "metrics": metrics,
    }, sort_keys=True, default=str)
    return {
        "ticker": ticker.upper(), "period_end": document.get("period_end"),
        "document_date": document_date,
        "document_type": document_type, "source": document.get("source"),
        "source_tier": tier, "metrics": metrics, "evidence": evidence,
        "data_quality": {
            "status": extraction["status"],
            "age_days": round(age_days, 2) if age_days is not None else None,
            "numeric_evidence": _numeric_evidence_count(metrics),
            "language_only": _numeric_evidence_count(metrics) == 0,
            "field_states": opportunity_evidence.field_states(evidence_rows),
        },
        "fingerprint": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
    }


MATERIAL_EVIDENCE_METRICS = {
    "revenue_growth", "revenue", "revenue_share", "orders_growth",
    "orders_current", "orders_prior", "orders_revenue_ratio",
    "backlog_growth", "backlog_current", "backlog_prior",
    "backlog_revenue_ratio", "book_to_bill", "margin", "gross_margin",
    "operating_margin", "free_cash_flow", "annual_recurring_revenue",
    "annual_recurring_revenue_growth", "net_new_arr", "subscription_revenue",
    "subscription_revenue_growth",
    "guidance", "customer_mix", "end_market", "capacity",
    "legacy_end_markets", "incremental_growth_driver",
    "strategic_investment", "transformation", "acquisition", "contract",
    "impairment", "business_perimeter_change", "margin_deterioration",
}


def is_research_document(snapshot: dict[str, Any]) -> bool:
    """Return whether a normalized document belongs in business history.

    Primary documents and explicit provider failures preserve field-state
    evidence. Secondary media is retained only when it yielded a material
    business fact, rather than merely carrying a generic event classification.
    """
    evidence = snapshot.get("evidence") or []
    if any(str(row.get("field_state")) == "PROVIDER_UNAVAILABLE" for row in evidence):
        return True
    source_types = {str(row.get("source_type") or "") for row in evidence}
    if source_types.intersection({"sec_filing", "company_release"}):
        return True
    return any(
        str(row.get("field_state")) == "AVAILABLE"
        and str(row.get("metric") or "") in MATERIAL_EVIDENCE_METRICS
        for row in evidence
    )


def _snapshot_sources(snapshot: dict[str, Any]) -> set[str]:
    return {
        str(row.get("source_document"))
        for row in snapshot.get("evidence") or []
        if isinstance(row, dict) and row.get("source_document")
    }


def _dedupe_source_documents(documents: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Choose one canonical fetch per URL before parser reconciliation.

    Fetch retries can create duplicate rows for an immutable IR release when an
    early adapter lacks a publication date and falls back to retrieval time.
    Reprocessing both rows makes their fact sets supersede one another solely
    because the timestamp differs. Prefer an independently dated publication
    over a retrieval-time fallback; otherwise retain the most recent version.
    """
    selected: dict[str, dict[str, Any]] = {}
    for raw in documents:
        document = dict(raw)
        source = str(document.get("url") or document.get("accession")
                     or document.get("document_id") or "")
        key = source.casefold() if source else f"inline:{id(raw)}"
        existing = selected.get(key)
        if existing is None:
            selected[key] = document
            continue
        candidate_stamp = _parse_time(document.get("published_at") or document.get("filed_at"))
        existing_stamp = _parse_time(existing.get("published_at") or existing.get("filed_at"))
        candidate_retrieved = _parse_time(document.get("retrieved_at"))
        existing_retrieved = _parse_time(existing.get("retrieved_at"))
        candidate_dated = bool(candidate_stamp and candidate_retrieved
                               and candidate_stamp < candidate_retrieved - timedelta(minutes=5))
        existing_dated = bool(existing_stamp and existing_retrieved
                              and existing_stamp < existing_retrieved - timedelta(minutes=5))
        if candidate_dated != existing_dated:
            if candidate_dated:
                selected[key] = document
        elif candidate_stamp and (not existing_stamp or candidate_stamp > existing_stamp):
            selected[key] = document
    return list(selected.values())


def _deep_merge(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    output = dict(left)
    for key, value in right.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = _deep_merge(output[key], value)
        elif value is not None:
            output[key] = value
    return output


def _numeric_evidence_count(value: Any) -> int:
    if isinstance(value, dict):
        return sum(_numeric_evidence_count(item) for item in value.values())
    if isinstance(value, list):
        return sum(_numeric_evidence_count(item) for item in value)
    return int(_number(value) is not None)


def company_fact_documents(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted((dict(row) for row in rows), key=lambda row: str(
        row.get("period_end") or row.get("filed_at") or ""
    ))
    output = []
    for index, row in enumerate(ordered):
        try:
            payload = json.loads(row.get("payload_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            payload = {}
        cik = str(row.get("cik") or "").zfill(10)
        source_url = (
            f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
            if cik.strip("0") else "SEC Company Facts"
        )

        def fact_span(metric: str, value: Any) -> str:
            source = (payload.get("metric_sources") or {}).get(metric) or {}
            concept = source.get("tag") or metric
            namespace = source.get("namespace")
            qualified = f"{namespace}:{concept}" if namespace else concept
            period = " to ".join(value for value in (
                str(row.get("period_start") or ""), str(row.get("period_end") or "")
            ) if value) or "period unavailable"
            return (f"SEC Company Facts {qualified}={value}; period {period}; "
                    f"filed {row.get('filed_at') or 'unknown'}")

        def free_cash_flow_span() -> str:
            return (
                "Derived from SEC Company Facts: operating_cash_flow="
                f"{row.get('operating_cash_flow')} minus absolute capex={row.get('capex')}; "
                f"period {row.get('period_start') or ''} to {row.get('period_end') or ''}; "
                f"filed {row.get('filed_at') or 'unknown'}"
            )

        revenue = _number(row.get("revenue"))
        comparable = None
        comparable_period = None
        period_end = _parse_time(row.get("period_end"))
        if revenue is not None and period_end:
            candidates = []
            for older in ordered[:index]:
                older_end = _parse_time(older.get("period_end"))
                older_revenue = _number(older.get("revenue"))
                if older_end and older_revenue not in {None, 0}:
                    distance = (period_end - older_end).days
                    if 300 <= distance <= 430 and older.get("period_kind") == row.get("period_kind"):
                        candidates.append((abs(distance - 365), older_revenue,
                                           str(older.get("period_end") or "")))
            if candidates:
                _, comparable, comparable_period = min(candidates)
        growth = ((revenue / comparable - 1.0) * 100.0
                  if revenue is not None and comparable not in {None, 0} else None)
        metrics = {
            "group_revenue": revenue, "group_revenue_growth_yoy": growth,
            "group_revenue_value_source_span": fact_span("revenue", revenue),
            "group_revenue_source_span": (
                f"Derived from SEC Company Facts revenue {revenue} for "
                f"{row.get('period_end')} versus {comparable} for {comparable_period}"
                if growth is not None else None
            ),
            "net_income": _number(row.get("net_income")),
            "fcf": {
                "value": _number(row.get("free_cash_flow")),
                "source_span": free_cash_flow_span(),
            },
            "operating_cash_flow": _number(row.get("operating_cash_flow")),
            "capex": _number(row.get("capex")), "cash": _number(row.get("cash")),
            "debt": _number(row.get("debt")),
        }
        output.append(normalize_document(str(row.get("ticker") or ""), {
            "period_start": row.get("period_start"), "period_end": row.get("period_end"),
            "period_kind": row.get("period_kind"), "filed_at": row.get("filed_at"),
            "document_type": payload.get("form") or row.get("fiscal_period") or row.get("period_kind"),
            "source": row.get("source") or "SEC Company Facts", "source_tier": "official",
            "url": source_url, "metrics": metrics,
        }))
    return output


def analyst_revision_breadth(actions: list[dict[str, Any]] | None) -> dict[str, Any]:
    rows = [row for row in actions or [] if str(row.get("analyst_freshness") or "FRESH") != "STALE"]
    positive, negative, changes = 0, 0, []
    firms = set()
    revising_firms = set()
    upgrades = downgrades = initiations = 0
    for row in rows:
        firm = str(row.get("institution") or "").strip().lower()
        if firm:
            firms.add(firm)
        change = _number(row.get("price_target_change_pct"))
        if change is not None:
            if change != 0:
                changes.append(change)
                positive += int(change > 0)
                negative += int(change < 0)
                if firm:
                    revising_firms.add(firm)
        action = str(row.get("action") or "").lower()
        before = str(row.get("previous_rating") or "").lower()
        after = str(row.get("new_rating") or "").lower()
        upgrades += int(bool(before and after and before != after and (
            "up" in action or (before in {"sell", "hold"} and after in {"buy", "outperform"})
        )))
        downgrades += int(bool(before and after and before != after and (
            "down" in action or (before in {"buy", "outperform"} and after in {"hold", "sell"})
        )))
        initiations += int("init" in action)
    return {
        "positive_revisions_count": positive, "negative_revisions_count": negative,
        "unique_firms": len(firms), "unique_revising_firms": len(revising_firms),
        "net_revision_breadth": positive - negative,
        "largest_revision_pct": round(max(changes), 2) if changes else None,
        "median_revision_pct": round(median(changes), 2) if changes else None,
        "rating_upgrades": upgrades, "rating_downgrades": downgrades,
        "coverage_initiations": initiations, "analyst_count": len(firms),
    }


def revision_acceleration(revisions: dict[str, Any] | None) -> dict[str, Any]:
    periods = (revisions or {}).get("periods") or {}
    series = {days: _number((periods.get(str(days)) or {}).get("eps_pct"))
              for days in (7, 30, 60, 90)}
    available = {key: value for key, value in series.items() if value is not None}
    if len(available) < 2:
        return {"status": "DATA_GAP", "eps": series, "acceleration": None}
    recent = series[7] if series[7] is not None else series[30]
    older = series[90] if series[90] is not None else series[60]
    acceleration = (recent - older) if recent is not None and older is not None else None
    monotonic = all(
        left is None or right is None or left >= right
        for left, right in ((series[7], series[30]), (series[30], series[60]),
                            (series[60], series[90]))
    )
    return {"status": "AVAILABLE", "eps": series,
            "acceleration": round(acceleration, 2) if acceleration is not None else None,
            "accelerating": bool(monotonic and acceleration is not None and acceleration > 0)}


def consensus_dispersion(estimate_snapshot: dict[str, Any] | None,
                         target_snapshot: dict[str, Any] | None) -> dict[str, Any]:
    estimate = estimate_snapshot or {}
    fy1 = estimate.get("fy1") if isinstance(estimate.get("fy1"), dict) else estimate
    eps_avg, eps_low, eps_high = (_number(fy1.get(key)) for key in ("eps", "eps_low", "eps_high"))
    target = target_snapshot or {}
    target_mean, target_low, target_high = (_number(target.get(key)) for key in
                                            ("mean", "low", "high"))
    return {
        "eps_dispersion_pct": (
            round((eps_high - eps_low) / abs(eps_avg) * 100.0, 2)
            if eps_avg not in {None, 0} and None not in {eps_low, eps_high} else None
        ),
        "target_dispersion_pct": (
            round((target_high - target_low) / abs(target_mean) * 100.0, 2)
            if target_mean not in {None, 0} and None not in {target_low, target_high} else None
        ),
    }


def revenue_growth_trend(snapshot: dict[str, Any], history: list[dict[str, Any]] | None
                         ) -> dict[str, Any]:
    """Compare reported YoY growth for the same fiscal quarter/year only."""
    current_end = _parse_time(snapshot.get("period_end"))
    current_kind = str(snapshot.get("document_type") or "").upper()
    if current_end is None:
        return {
            "state": "INSUFFICIENT_DATA", "latest_period": None,
            "latest_growth": None, "previous_comparable_growth": None,
            "older_comparable_growth": None, "observations": [],
        }
    observations = []
    seen_periods = set()
    for row in [snapshot, *(history or [])]:
        end = _parse_time(row.get("period_end"))
        kind = str(row.get("document_type") or "").upper()
        metrics = row.get("metrics") or {}
        growth = _number(metrics.get("group_revenue_growth_yoy"))
        if (end is None or growth is None or (current_kind and kind != current_kind)
                or end > current_end or end.date() in seen_periods):
            continue
        years = current_end.year - end.year
        if years == 0 and end.date() != current_end.date():
            continue
        if years and (abs(current_end.timetuple().tm_yday - end.timetuple().tm_yday) > 45
                      or not 300 * years <= (current_end - end).days <= 430 * years):
            continue
        seen_periods.add(end.date())
        filing_stamp = _parse_time(row.get("document_date"))
        source_fact = next((fact for fact in row.get("evidence") or []
                            if fact.get("metric") in {"revenue", "revenue_growth"}
                            and fact.get("field_state") == "AVAILABLE"), {})
        observations.append({
            "fiscal_period": row.get("period_end"),
            "filing_date": row.get("document_date"),
            "basis": "YoY",
            "actual_value": _number(metrics.get("group_revenue")),
            "growth_value": growth,
            "source_timestamp": row.get("document_date"),
            "source_type": row.get("source"),
            "source_document": source_fact.get("source_document"),
            "freshness_days": (row.get("data_quality") or {}).get("age_days"),
            "comparative_republished": bool(filing_stamp and (filing_stamp - end).days > 180),
        })
    observations.sort(key=lambda row: row["fiscal_period"], reverse=True)
    latest = observations[0] if observations else None
    previous = observations[1] if len(observations) > 1 else None
    older = observations[2] if len(observations) > 2 else None
    if latest is None or latest["fiscal_period"] != snapshot.get("period_end") or previous is None:
        state = "INSUFFICIENT_DATA"
    elif previous["growth_value"] <= 0 < latest["growth_value"]:
        state = "TURNING_POSITIVE"
    elif previous["growth_value"] >= 0 > latest["growth_value"]:
        state = "TURNING_NEGATIVE"
    elif latest["growth_value"] - previous["growth_value"] >= 2:
        state = "ACCELERATING"
    elif latest["growth_value"] - previous["growth_value"] <= -2:
        state = "DECELERATING"
    else:
        state = "STABLE"
    if older is not None and state == "STABLE":
        prior_delta = previous["growth_value"] - older["growth_value"]
        latest_delta = latest["growth_value"] - previous["growth_value"]
        if prior_delta * latest_delta < 0 and abs(latest_delta) >= 0.5:
            state = "MIXED"
    return {
        "state": state, "latest_period": latest["fiscal_period"] if latest else None,
        "latest_growth": latest["growth_value"] if latest else None,
        "previous_comparable_growth": previous["growth_value"] if previous else None,
        "older_comparable_growth": older["growth_value"] if older else None,
        "observations": observations[:3],
    }


def detect_triggers(snapshot: dict[str, Any], history: list[dict[str, Any]] | None,
                    cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = cfg or {}
    metrics = snapshot.get("metrics") or {}
    prior = [(row.get("metrics") or {}) for row in history or []
             if row.get("fingerprint") != snapshot.get("fingerprint")]
    segment_cfg = settings.get("segment", {})
    demand_cfg = settings.get("demand", {})
    triggers: list[dict[str, Any]] = []
    gaps: list[str] = []
    field_states = (snapshot.get("data_quality") or {}).get("field_states") or {}
    for field, state in field_states.items():
        if str(state) != "AVAILABLE":
            gaps.append(f"{field}:{state}")
    group_growth = _number(metrics.get("group_revenue_growth_yoy")
                           or metrics.get("company_growth"))
    group_revenue = _number(metrics.get("group_revenue"))

    revenue_trend = revenue_growth_trend(snapshot, history)
    if group_growth is not None and not snapshot.get("period_end"):
        gaps.append("revenue_growth:fiscal_period_unavailable")
    comparable_growth = revenue_trend["previous_comparable_growth"]
    revenue_acceleration = (
        group_growth - comparable_growth
        if group_growth is not None and comparable_growth is not None else None
    )
    acceleration_cfg = settings.get("revenue_acceleration", {}) or {}
    if (group_growth is not None and group_growth >= 30
            and revenue_trend["state"] in {"ACCELERATING", "TURNING_POSITIVE"}):
        triggers.append(_trigger(
            "REVENUE_INFLECTION", "POSITIVE", min(90, 58 + group_growth * .4),
            f"group revenue growth {group_growth:+.1f}%",
        ))
    elif (revenue_trend["state"] == "ACCELERATING"
          and group_growth is not None and revenue_acceleration is not None
          and group_growth >= float(acceleration_cfg.get("minimum_current_growth_pct", 15))
          and revenue_acceleration >= float(acceleration_cfg.get("minimum_acceleration_pp", 5))):
        # A mature company can have a material inflection well below a 30% absolute
        # growth rate. Compare the same reporting period when it is available; this
        # is first-party numerical evidence, not a narrative inference.
        score = min(90.0, 64.0 + group_growth * .45 + revenue_acceleration * .45)
        triggers.append(_trigger(
            "REVENUE_INFLECTION", "POSITIVE", score,
            f"group revenue growth accelerated {comparable_growth:+.1f}% to {group_growth:+.1f}%",
            prior_growth_yoy=comparable_growth,
            growth_acceleration_pp=revenue_acceleration,
            fiscal_period=snapshot.get("period_end"),
            filing_date=snapshot.get("document_date"),
            growth_history=revenue_trend["observations"],
        ))
    elif (group_growth is not None and group_growth <= -20
          and revenue_trend["latest_period"]
          and revenue_trend["latest_period"] == snapshot.get("period_end")):
        triggers.append(_trigger(
            "REVENUE_DECLINE", "NEGATIVE", min(95, 68 + abs(group_growth) * .5),
            f"group revenue growth {group_growth:.1f}%",
        ))

    segments = metrics.get("segments") or []
    if isinstance(segments, dict):
        segments = [{"segment_name": name, **(values if isinstance(values, dict) else {})}
                    for name, values in segments.items()]
    if not segments and not any(value.startswith("segment_revenue_growth:") for value in gaps):
        gaps.append("segment_history")
    for segment in segments:
        growth = _number(segment.get("segment_growth_yoy") or segment.get("growth_yoy"))
        revenue = _number(segment.get("segment_revenue") or segment.get("revenue"))
        share = _number(segment.get("revenue_share_pct"))
        if share is None and revenue is not None and group_revenue not in {None, 0}:
            share = revenue / group_revenue * 100.0
        gap = growth - group_growth if growth is not None and group_growth is not None else None
        if growth is not None and growth <= -20:
            triggers.append(_trigger("SEGMENT_COLLAPSE", "NEGATIVE", 85,
                                     f"{segment.get('segment_name')} growth {growth:.1f}%"))
            continue
        if (growth is None or growth < float(segment_cfg.get("minimum_growth_pct", 30))
                or gap is None or gap < float(segment_cfg.get("minimum_growth_gap_pp", 20))):
            continue
        score = min(98.0, 60.0 + max(gap, 0.0) * 0.35)
        if share is not None and share < float(segment_cfg.get("tiny_share_pct", 1)):
            score *= 0.55
        elif share is None:
            score *= 0.9
            gaps.append(f"segment_materiality:{segment.get('segment_name')}")
        tags = ["SEGMENT_INFLECTION"]
        if growth >= 50:
            tags.extend(["EMERGING_SEGMENT", "HIDDEN_GROWTH_ENGINE"])
        triggers.append(_trigger(
            "SEGMENT_INFLECTION", "POSITIVE", score,
            f"{segment.get('segment_name')} {growth:.1f}% vs group {group_growth:.1f}% ({gap:+.1f}pp)",
            tags=tags, materiality_pct=share, segment_growth_gap_pp=gap,
        ))

    for key, klass in (("orders", "ORDER_INFLECTION"), ("backlog", "BACKLOG_INFLECTION")):
        block = metrics.get(key) or {}
        if not isinstance(block, dict):
            block = {"growth_yoy": block}
        growth = _number(block.get("growth_yoy") or block.get("growth_pct"))
        current_value = _number(block.get("value") or block.get("current"))
        prior_value = _number(block.get("prior"))
        ratio = _number(block.get("revenue_ratio") or block.get("orders_revenue_ratio")
                        or block.get("backlog_revenue_ratio"))
        base_effect = bool(
            growth is not None and growth >= 100 and prior_value is not None
            and group_revenue not in {None, 0} and prior_value / group_revenue < 0.01
        )
        if growth is not None and growth <= -20:
            triggers.append(_trigger(klass.replace("INFLECTION", "DECLINE"), "NEGATIVE", 80,
                                     f"{key} declined {abs(growth):.1f}%"))
        elif growth is not None and growth >= float(demand_cfg.get("minimum_growth_pct", 25)):
            score = min(95.0, 58.0 + growth * 0.4)
            if base_effect:
                score *= 0.55
            triggers.append(_trigger(
                klass, "POSITIVE", score, f"{key} growth {growth:.1f}%",
                base_effect_penalty=base_effect, value=current_value, revenue_ratio=ratio,
                leading_revenue=bool(group_growth is not None and growth >= group_growth + 20),
            ))
    # First-party releases often disclose orders/backlog at segment level. These
    # are genuine leading-demand facts, but must not be relabelled as a
    # company-wide metric. Surface them with their economic scope and apply the
    # same demand test conservatively when materiality is not yet disclosed.
    for item in metrics.get("demand_segments") or []:
        metric = str(item.get("metric") or "")
        growth = _number(item.get("growth_yoy"))
        name = str(item.get("segment_name") or "segment")
        if metric not in {"orders_growth", "backlog_growth"} or growth is None:
            continue
        klass = "ORDER_INFLECTION" if metric == "orders_growth" else "BACKLOG_INFLECTION"
        if growth <= -20:
            triggers.append(_trigger(klass.replace("INFLECTION", "DECLINE"), "NEGATIVE", 78,
                                     f"{name} {metric.replace('_growth', '')} declined {abs(growth):.1f}%"))
        elif growth >= float(demand_cfg.get("minimum_growth_pct", 25)):
            score = min(90.0, 54.0 + growth * 0.36)
            triggers.append(_trigger(
                klass, "POSITIVE", score,
                f"{name} {metric.replace('_growth', '')} growth {growth:.1f}%",
                segment=name, scope="segment", materiality_unknown=True,
                leading_revenue=bool(group_growth is not None and growth >= group_growth + 20),
            ))
    book_to_bill = _number(metrics.get("book_to_bill"))
    if book_to_bill is not None and book_to_bill >= float(demand_cfg.get("minimum_book_to_bill", 1.1)):
        triggers.append(_trigger("ORDER_INFLECTION", "POSITIVE", min(90, 55 + book_to_bill * 20),
                                 f"book-to-bill {book_to_bill:.2f}", book_to_bill=book_to_bill))
    orders_block = metrics.get("orders") or {}
    if (isinstance(orders_block, dict)
            and _number(orders_block.get("current")) not in {None, 0}
            and _number(orders_block.get("conversion_12m_pct")) is not None
            and bool(orders_block.get("long_term_orders"))
            and not any(row["class"] == "ORDER_INFLECTION" for row in triggers)):
        triggers.append(_trigger(
            "ORDER_INFLECTION", "POSITIVE", 76,
            "material order intake includes long-term orders with disclosed conversion timing",
            value=_number(orders_block.get("current")),
            conversion_12m_pct=_number(orders_block.get("conversion_12m_pct")),
            leading_revenue=True,
        ))

    margin = metrics.get("margin") or metrics.get("margins") or {}
    current_margin = _number(margin.get("current_pct") if isinstance(margin, dict) else None)
    previous_margin = _number(margin.get("previous_pct") if isinstance(margin, dict) else None)
    if previous_margin is None:
        previous_margin = next((_number((row.get("margin") or {}).get("current_pct"))
                                for row in prior if isinstance(row.get("margin"), dict)), None)
    margin_change = (current_margin - previous_margin
                     if current_margin is not None and previous_margin is not None else None)
    material_margin = float((settings.get("margins") or {}).get("material_change_pp", 2))
    if margin_change is not None and margin_change >= material_margin:
        triggers.append(_trigger("MARGIN_INFLECTION", "POSITIVE", min(92, 58 + margin_change * 7),
                                 f"margin improved {margin_change:+.1f}pp"))
    elif margin_change is not None and margin_change <= -material_margin:
        triggers.append(_trigger("MARGIN_COLLAPSE", "NEGATIVE", min(95, 65 + abs(margin_change) * 6),
                                 f"margin deteriorated {margin_change:.1f}pp"))

    fcf = metrics.get("fcf") or {}
    current_fcf = _number(fcf.get("value") if isinstance(fcf, dict) else fcf)
    previous_fcf = _number(fcf.get("previous")) if isinstance(fcf, dict) else None
    if previous_fcf is None:
        previous_fcf = next((_number((row.get("fcf") or {}).get("value"))
                             for row in prior if isinstance(row.get("fcf"), dict)), None)
    if current_fcf is not None and previous_fcf is not None:
        if current_fcf > 0 >= previous_fcf:
            triggers.append(_trigger("FCF_INFLECTION", "POSITIVE", 82,
                                     "free cash flow crossed from non-positive to positive"))
        elif current_fcf < 0 <= previous_fcf:
            triggers.append(_trigger("FCF_DETERIORATION", "NEGATIVE", 85,
                                     "free cash flow crossed from non-negative to negative"))

    guidance = metrics.get("guidance") or {}
    if isinstance(guidance, dict):
        status = str(guidance.get("status") or "").upper()
        old_mid, new_mid = _number(guidance.get("old_midpoint")), _number(guidance.get("new_midpoint"))
        midpoint_change = ((new_mid / old_mid - 1) * 100
                           if old_mid not in {None, 0} and new_mid is not None else None)
        if status in {"CUT", "RESET", "WITHDRAWN"} or (midpoint_change is not None and midpoint_change < -2):
            triggers.append(_trigger("GUIDANCE_CUT", "NEGATIVE", 95,
                                     f"guidance {status.lower() or 'midpoint cut'}"))
        elif status == "RAISED" or (midpoint_change is not None and midpoint_change > 2):
            triggers.append(_trigger("GUIDANCE_CHANGE", "POSITIVE", 78,
                                     f"guidance midpoint changed {midpoint_change:+.1f}%"
                                     if midpoint_change is not None else "guidance raised"))
        elif status in {"REITERATED", "MAINTAINED"} and any(
                trigger["class"] in {"ORDER_INFLECTION", "BACKLOG_INFLECTION"}
                and trigger["direction"] == "POSITIVE" for trigger in triggers):
            triggers.append(_trigger("GUIDANCE_CHANGE", "POSITIVE", 68,
                                     "guidance reiterated while leading demand accelerated",
                                     tag="FUNDAMENTALS_LEADING_GUIDANCE"))

    language = " ".join(metrics.get("supporting_language") or []).lower()
    capacity = metrics.get("capacity") or {}
    capacity_language = language or str(capacity.get("language") if isinstance(capacity, dict) else "").lower()
    capacity_claim = any(term in capacity_language for term in _CAPACITY_TERMS)
    capacity_support = any(
        trigger["class"] in {"ORDER_INFLECTION", "BACKLOG_INFLECTION"}
        and trigger["direction"] == "POSITIVE" for trigger in triggers
    ) or any(_number(metrics.get(key)) not in {None, 0} for key in
             ("customer_prepayment_usd", "capex_growth_pct")) \
        or _number((metrics.get("orders") or {}).get("current")) not in {None, 0}
    if capacity_claim and capacity_support:
        triggers.append(_trigger("CAPACITY_CONSTRAINT", "POSITIVE", 82,
                                 "capacity language confirmed by economic evidence",
                                 status="CONFIRMED"))
    elif capacity_claim:
        gaps.append("capacity_economic_confirmation")

    customer_mix = metrics.get("customer_mix") or {}
    if isinstance(customer_mix, dict):
        emerging_growth = _number(customer_mix.get("emerging_growth_pct"))
        group = group_growth
        if emerging_growth is not None and (group is None or emerging_growth >= group + 20):
            triggers.append(_trigger("CUSTOMER_MIX_SHIFT", "POSITIVE", min(92, 60 + emerging_growth * .3),
                                     f"emerging customer growth {emerging_growth:.1f}%"))
    emerging_markets = metrics.get("emerging_end_markets") or []
    legacy_markets = metrics.get("legacy_end_markets") or []
    incremental = metrics.get("incremental_growth_driver")
    if emerging_markets and (legacy_markets or incremental):
        triggers.append(_trigger("END_MARKET_SHIFT", "POSITIVE", 82,
                                 "incremental growth comes from a new end market",
                                 tag="MISCLASSIFICATION_CANDIDATE"))

    if metrics.get("strategic_investment"):
        triggers.append(_trigger("STRATEGIC_INVESTMENT", "POSITIVE", 78,
                                 "strategic investment or customer financing disclosed"))
    transformation = metrics.get("transformation") or metrics.get("acquisition")
    if transformation:
        status = str(transformation.get("status") if isinstance(transformation, dict) else "").upper()
        target = str(transformation.get("target") if isinstance(transformation, dict) else "").casefold()
        prior_targets = {
            str((row.get("acquisition") or {}).get("target") or "").casefold()
            for row in prior if isinstance(row.get("acquisition"), dict)
        }
        is_current_transformation = status == "INTEGRATION" or bool(target and target not in prior_targets)
        materiality = _number(transformation.get("revenue_share_pct")
                              if isinstance(transformation, dict) else None)
        score = 86 if materiality is not None and materiality >= 20 else 72
        if is_current_transformation:
            triggers.append(_trigger("M&A_TRANSFORMATION", "POSITIVE", score,
                                     "current transaction changes business mix",
                                     materiality_pct=materiality))
    contract = metrics.get("contract") or {}
    if isinstance(contract, dict) and any(_number(contract.get(key)) not in {None, 0}
                                          for key in ("value_usd", "prepayment_usd", "duration_years")):
        triggers.append(_trigger("CONTRACT", "POSITIVE", 72,
                                 "contract has disclosed economic terms"))
    event_type = str(metrics.get("event_type") or "").lower()
    if event_type in _RESET_EVENTS:
        triggers.append(_trigger("FUNDAMENTAL_RESET", "NEGATIVE", 100,
                                 f"official reset event: {event_type}"))

    severe_reset_anchor = any(
        row["class"] in {"GUIDANCE_CUT", "FCF_DETERIORATION", "MARGIN_COLLAPSE"}
        and row["direction"] == "NEGATIVE" for row in triggers
    ) or bool(metrics.get("margin_deterioration"))
    reset_evidence = int(severe_reset_anchor)
    if metrics.get("impairment") is not None:
        if severe_reset_anchor:
            triggers.append(_trigger("IMPAIRMENT", "NEGATIVE", 82,
                                     "impairment supports a broader verified reset"))
        reset_evidence += 1
    if metrics.get("business_perimeter_change"):
        direction = "NEGATIVE" if severe_reset_anchor else "POSITIVE"
        triggers.append(_trigger(
            "BUSINESS_PERIMETER_CHANGE", direction, 84 if severe_reset_anchor else 62,
            "divestiture changes the business perimeter",
        ))
        reset_evidence += 1
    if metrics.get("margin_deterioration"):
        triggers.append(_trigger("MARGIN_COLLAPSE", "NEGATIVE", 76,
                                 "management disclosed margin deterioration"))
        reset_evidence += 1
    if (severe_reset_anchor and reset_evidence >= 2
            and not any(row["class"] == "FUNDAMENTAL_RESET" for row in triggers)):
        triggers.append(_trigger(
            "FUNDAMENTAL_RESET", "NEGATIVE", 98,
            "multiple verified reset indicators changed normalized business economics",
        ))

    triggers.sort(key=lambda row: (-float(row["score"]), row["class"]))
    return {"triggers": triggers, "data_gaps": sorted(set(gaps)),
            "revenue_growth_trend": revenue_trend}


def _comparable_group_growth(snapshot: dict[str, Any], history: list[dict[str, Any]]) -> float | None:
    """Return the closest same-period historical revenue-growth observation.

    SEC Company Facts frequently provide quarterly revenue without a complete IR
    release. A comparable year-ago growth rate is still enough to detect a real
    acceleration. Never fall back to an arbitrary quarter: that would confuse
    seasonality with an inflection.
    """
    current_end = _parse_time(snapshot.get("period_end") or snapshot.get("document_date"))
    current_kind = str(snapshot.get("document_type") or "").upper()
    if current_end is None:
        return None
    candidates: list[tuple[float, float]] = []
    for row in history:
        if row.get("fingerprint") == snapshot.get("fingerprint"):
            continue
        older_end = _parse_time(row.get("period_end") or row.get("document_date"))
        older_kind = str(row.get("document_type") or "").upper()
        growth = _number((row.get("metrics") or {}).get("group_revenue_growth_yoy")
                         or (row.get("metrics") or {}).get("company_growth"))
        if older_end is None or growth is None or (current_kind and older_kind and current_kind != older_kind):
            continue
        distance = (current_end - older_end).days
        if 300 <= distance <= 430:
            candidates.append((abs(distance - 365), growth))
    return min(candidates, default=(0.0, None), key=lambda row: row[0])[1]


def _trigger(klass: str, direction: str, score: float, evidence: str, **details: Any) -> dict[str, Any]:
    return {"class": klass, "direction": direction,
            "strength": "STRONG" if score >= 75 else "MEDIUM",
            "score": round(max(0.0, min(float(score), 100.0)), 1),
            "evidence": evidence, **details}


def evaluate_discovery(*, ticker: str, snapshots: list[dict[str, Any]],
                       expectation: dict[str, Any] | None = None,
                       quote: Any = None, cfg: dict[str, Any] | None = None,
                       as_of: datetime | None = None) -> dict[str, Any]:
    settings = cfg or {}
    current = snapshots[0] if snapshots else {
        "ticker": ticker.upper(), "metrics": {}, "data_quality": {"status": "DATA_GAP"},
    }
    # A newer empty headline must not hide a numerical filing/release. Promote
    # signals only from the newest reporting cluster; older rows are comparison
    # context for that cluster. This prevents an old contraction and a later
    # recovery from becoming simultaneous active reset/inflection signals.
    trigger_map: dict[tuple[str, str], dict[str, Any]] = {}
    gaps: set[str] = set()
    meaningful_current = None
    meaningful_rows: list[tuple[int, dict[str, Any], datetime | None]] = []
    for index, snapshot in enumerate(snapshots[:64]):
        metrics = snapshot.get("metrics") or {}
        quality = snapshot.get("data_quality") or {}
        tier = str(snapshot.get("source_tier") or "TIER_3").upper()
        # Secondary/aggregator pages remain available as research context, but
        # they cannot supersede a dated filing or company release and manufacture
        # a fundamental inflection. Business-change promotion is primary-source
        # driven; secondary facts may still lead to a separate web research pass.
        primary_numeric = tier in _OFFICIAL_TIERS
        meaningful = bool(
            (primary_numeric and int(quality.get("numeric_evidence") or 0) > 0)
            or str(metrics.get("event_type") or "").lower() in _RESET_EVENTS
            or any(metrics.get(key) for key in (
                "strategic_investment", "transformation", "acquisition", "contract"
            ))
        )
        if not meaningful:
            continue
        if meaningful_current is None:
            meaningful_current = snapshot
        meaningful_rows.append((index, snapshot, _parse_time(
            snapshot.get("document_date") or snapshot.get("period_end")
            or snapshot.get("created_at")
        )))

    newest_stamp = next((stamp for _, _, stamp in meaningful_rows if stamp is not None), None)
    reported_periods = [
        _parse_time(row.get("period_end"))
        for _, row, _ in meaningful_rows
        if row.get("period_end") and str(row.get("document_type") or "").lower() != "mixed"
        and int((row.get("data_quality") or {}).get("numeric_evidence") or 0) > 0
    ]
    latest_reported = max((value for value in reported_periods if value), default=None)
    current_as_of = as_of or datetime.now(timezone.utc)
    reporting_fresh = bool(
        latest_reported and (current_as_of - latest_reported).days <= float(
            settings.get("max_current_fundamental_age_days", 210)
        )
    )
    promotion_window_days = float(settings.get("active_document_cluster_days", 7))
    active_rows = [
        row for row in meaningful_rows
        if (
            # Filing dates on comparative SEC facts may be current even when
            # their fiscal periods are years old. Only the newest reported
            # period can publish current numerical inflections.
            reporting_fresh and latest_reported is not None
            and _parse_time(row[1].get("period_end")) == latest_reported
            and str(row[1].get("document_type") or "").lower() != "mixed"
        ) or (
            not row[1].get("period_end") and (
                newest_stamp is None or row[2] is None
                or abs((newest_stamp - row[2]).total_seconds())
                <= promotion_window_days * 86400
            )
        )
    ]
    if latest_reported and not reporting_fresh:
        gaps.add("financial_reporting_period:STALE")
    for index, snapshot, _ in active_rows:
        result = detect_triggers(snapshot, snapshots[index + 1:], settings)
        gaps.update(result["data_gaps"])
        for trigger in result["triggers"]:
            trigger.setdefault("fiscal_period", snapshot.get("period_end"))
            trigger.setdefault("filing_date", snapshot.get("document_date"))
            trigger.setdefault("source_type", snapshot.get("source"))
            key = (str(trigger["class"]), str(trigger["direction"]))
            previous = trigger_map.get(key)
            if previous is None or float(trigger["score"]) > float(previous["score"]):
                trigger_map[key] = trigger
    # A reporting period can have a 10-Q, earnings release, presentation, and
    # Company Facts snapshot. A field marked NOT_DISCLOSED in one must not
    # survive as a current gap after a peer primary document in the same active
    # reporting cluster supplied it. This preserves genuinely missing fields
    # while eliminating false degraded-data diagnostics.
    cluster_available_fields = {
        _canonical_business_field(field)
        for _, snapshot, _ in active_rows
        for field, field_state in ((snapshot.get("data_quality") or {}).get("field_states") or {}).items()
        if str(field_state) == "AVAILABLE"
    }
    gaps = {
        gap for gap in gaps
        if _canonical_business_field(gap) not in cluster_available_fields
    }
    if meaningful_current is None:
        # A generic news event is not evidence that the important business
        # fields were checked and unchanged. Surface the missing research
        # coverage explicitly so downstream layers cannot read silence as
        # high-confidence stability.
        gaps.update({
            "business_evidence:NOT_DISCLOSED",
            "company_revenue_growth:NOT_DISCLOSED",
            "segment_revenue_growth:NOT_DISCLOSED",
            "leading_demand:NOT_DISCLOSED",
            "guidance:NOT_DISCLOSED",
        })
    current = meaningful_current or current
    triggers = sorted(trigger_map.values(), key=lambda row: (-float(row["score"]), row["class"]))
    positives = [row for row in triggers if row["direction"] == "POSITIVE"]
    negatives = [row for row in triggers if row["direction"] == "NEGATIVE"]
    business_score = _aggregate_trigger_score([
        row for row in positives if row["class"] not in {"ORDER_INFLECTION", "BACKLOG_INFLECTION"}
    ])
    demand_score = _aggregate_trigger_score([
        row for row in positives if row["class"] in {"ORDER_INFLECTION", "BACKLOG_INFLECTION",
                                                      "CAPACITY_CONSTRAINT", "CONTRACT"}
    ])
    expectation = expectation or {}
    expectation_score = _number((expectation.get("components") or {}).get("expectation_change"))
    expectation_score = expectation_score if expectation_score is not None else 0.0
    expectation_momentum = _number(expectation.get("expectation_momentum"))
    price_momentum = _number(_get(quote, "return_20d_pct"))
    business_positive = max(business_score, demand_score)
    business_negative = _aggregate_trigger_score(negatives)
    verified_reset = any(row["class"] == "FUNDAMENTAL_RESET" for row in negatives)
    severe_negative_count = sum(
        row["score"] >= 75 and row["class"] in {
            "GUIDANCE_CUT", "FCF_DETERIORATION", "MARGIN_COLLAPSE",
            "REVENUE_DECLINE", "SEGMENT_COLLAPSE", "BACKLOG_DECLINE",
            "ORDER_DECLINE", "FUNDAMENTAL_RESET",
        } for row in negatives
    )
    if verified_reset or severe_negative_count >= 2:
        stage, divergence_score = STAGE_NEGATIVE_RESET, 0.0
    elif business_positive >= 55 and expectation_momentum is not None and expectation_momentum >= 3:
        if price_momentum is not None and price_momentum > 5:
            stage, divergence_score = STAGE_PRICE_FOLLOWS, 35.0
        else:
            stage, divergence_score = STAGE_EXPECTATIONS_FOLLOW, 90.0
    elif business_positive >= 55:
        stage = STAGE_BUSINESS_LEADS
        divergence_score = 95.0 if price_momentum is not None and price_momentum <= 2 else 70.0
    else:
        stage, divergence_score = "UNCONFIRMED", 0.0

    market_cap = _number(_get(quote, "market_cap"))
    dollar_volume = _number(_get(quote, "avg_dollar_volume"))
    quality_flags = []
    if market_cap is not None and market_cap < float(settings.get("minimum_market_cap_usd", 1e8)):
        quality_flags.append("market_cap_below_floor")
    if dollar_volume is not None and dollar_volume < float(
            settings.get("minimum_avg_dollar_volume_usd", 250_000)):
        quality_flags.append("liquidity_below_floor")
    catastrophic = any(row["class"] in {"FUNDAMENTAL_RESET"} and row["score"] >= 90
                       for row in negatives)
    quality_score = 20.0 if catastrophic else 45.0 if quality_flags else 65.0
    if market_cap is None:
        gaps.add("market_cap")
    forward_pe = _number(_get(quote, "forward_pe"))
    valuation_score = 0.0 if forward_pe is None else (
        80.0 if forward_pe <= 18 else 60.0 if forward_pe <= 28 else 35.0
    )
    if forward_pe is None:
        gaps.add("valuation")
    weights = settings.get("score_weights") or {
        "business_change": .30, "expectation_change": .20,
        "leading_demand": .15, "price_divergence": .15,
        "company_quality": .10, "valuation_context": .10,
    }
    components = {
        "business_change": business_score, "expectation_change": expectation_score,
        "leading_demand": demand_score, "price_divergence": divergence_score,
        "company_quality": quality_score, "valuation_context": valuation_score,
    }
    weighted = sum(components[key] * float(weights.get(key, 0)) for key in components)
    strongest = max((row["score"] for row in positives), default=0.0)
    # High recall: a single exceptional first-party trigger reaches enrichment,
    # but downstream research remains responsible for precision.
    strong_floor = float(settings.get("strong_trigger_priority_floor", 72))
    priority = max(weighted, strong_floor if strongest >= float(settings.get("strong_trigger_score", 72)) else 0.0)
    if catastrophic or stage == STAGE_NEGATIVE_RESET:
        decision = RISK_REVIEW
    elif not quality_flags and priority >= float(settings.get("research_priority_min", 58)):
        decision = RESEARCH_NOW
    elif priority >= float(settings.get("watch_priority_min", 35)):
        decision = WATCH
    else:
        decision = IGNORE
    critical_gaps = sum(
        any(marker in value for marker in ("PROVIDER_UNAVAILABLE", "EXTRACTION_FAILED"))
        for value in gaps
    )
    ordinary_gaps = max(len(gaps) - critical_gaps, 0)
    discovery_confidence = max(15.0, 100.0 - critical_gaps * 18.0 - ordinary_gaps * 4.0)
    fingerprint = hashlib.sha256(json.dumps({
        "ticker": ticker.upper(), "stage": stage,
        "triggers": [(row["class"], row["direction"], row["score"]) for row in triggers],
        "expectation": expectation_score, "price": price_momentum,
    }, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "ticker": ticker.upper(), "decision": decision,
        "discovery_priority": round(min(max(priority, 0), 100), 1),
        "discovery_stage": stage, "components": {key: round(value, 1)
                                                   for key, value in components.items()},
        "primary_trigger": triggers[0]["class"] if triggers else None,
        "latest_reported_period": latest_reported.date().isoformat() if latest_reported else None,
        "revenue_growth_trend": revenue_growth_trend(
            next((row for row in snapshots if _parse_time(row.get("period_end")) == latest_reported
                  and _number((row.get("metrics") or {}).get("group_revenue_growth_yoy")) is not None),
                 {}),
            snapshots,
        ),
        "triggers": triggers, "data_gaps": sorted(gaps),
        "company_quality_floor": "BLOCK" if catastrophic else (
            "LIMITED" if quality_flags else "PASS"
        ),
        "quality_flags": quality_flags, "business_change_score": round(business_score, 1),
        "discovery_confidence": round(discovery_confidence, 1),
        "leading_demand_score": round(demand_score, 1),
        "negative_change_score": round(business_negative, 1),
        "expectation_momentum": expectation_momentum, "price_momentum": price_momentum,
        "fingerprint": fingerprint,
        "updated_at": (as_of or datetime.now(timezone.utc)).isoformat(),
        "latest_snapshot": current,
    }


def _aggregate_trigger_score(rows: list[dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    scores = sorted((float(row["score"]) for row in rows), reverse=True)
    return min(100.0, scores[0] + sum(scores[1:3]) * 0.15)


def scan_universe(cfg: Any, conn: Any, tickers: Iterable[str], quotes: dict[str, Any],
                  *, documents: list[dict[str, Any]] | None = None,
                  expectations: dict[str, dict[str, Any]] | None = None,
                  now: datetime | None = None,
                  persist: bool = True) -> dict[str, dict[str, Any]]:
    """Cheap high-recall pass. It persists research evidence, never trades."""
    from services import db
    settings = getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}
    if not settings.get("enabled", True):
        return {}
    current = now or datetime.now(timezone.utc)
    as_of_iso = current.isoformat(timespec="seconds")
    by_ticker: dict[str, list[dict[str, Any]]] = {}
    for document in documents or []:
        ticker = str(document.get("ticker") or "").upper()
        if ticker:
            by_ticker.setdefault(ticker, []).append(document)
    output = {}
    max_age = float(settings.get("source_max_age_days", 550))
    for ticker in dict.fromkeys(str(value).upper() for value in tickers if value):
        if persist:
            db.invalidate_zero_cik_companyfacts(conn, ticker)
            db.invalidate_unknown_document_evidence(conn, ticker)
            db.quarantine_uncertain_opportunity_document_evidence(conn, ticker)
            db.reconcile_duplicate_opportunity_document_versions(conn, ticker)
        snapshots = db.business_change_snapshots(conn, ticker, limit=64, as_of=as_of_iso)
        for facts_snapshot in company_fact_documents(
                db.company_facts_history(conn, ticker, 16, as_of=as_of_iso)):
            if persist:
                db.save_business_change_snapshot(conn, facts_snapshot)
                for evidence in facts_snapshot.get("evidence") or []:
                    db.save_opportunity_evidence(conn, evidence)
            snapshots.append(facts_snapshot)
        stored_documents = []
        for row in db.opportunity_documents(conn, ticker, as_of=as_of_iso, limit=20):
            official_source = str(row.get("official_source") or "")
            source_tier = "official" if official_source.casefold().startswith((
                "sec", "official company", "company ir", "regulatory",
            )) else "trusted"
            stored_documents.append({
                "ticker": ticker, "issuer_id": row.get("issuer_id"),
                "source": official_source, "source_tier": source_tier,
                "document_type": row.get("document_type"),
                "form": (row.get("metadata") or {}).get("form"),
                "published_at": row.get("publication_timestamp"),
                "period_end": row.get("period"), "url": row.get("source_url"),
                "accession": row.get("accession"), "text": row.get("content_text") or "",
                "content_hash": row.get("content_hash"), "retrieved_at": row.get("retrieved_at"),
                "provider_status": row.get("provider_status", "AVAILABLE"),
                "document_id": row.get("document_id"),
                "metadata": row.get("metadata") or {},
            })
        since = (current - timedelta(days=max_age)).isoformat(timespec="seconds")
        for row in db.market_events_for_ticker(
                conn, ticker, since, limit=40, as_of=as_of_iso):
            try:
                payload = json.loads(row["payload_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                payload = {}
            stored_documents.append({
                **payload, "ticker": ticker, "headline": row["headline"],
                "source": row["source"], "published_at": row["occurred_at"],
                "event_type": row["event_type"],
                "source_tier": payload.get("source_tier") or (
                    "official" if str(row["event_kind"]).lower() in {"sec", "official"}
                    else "trusted"
                ),
            })
        for document in _dedupe_source_documents([*stored_documents, *by_ticker.get(ticker, [])]):
            if (document.get("historical_provenance_uncertain") or
                    (document.get("metadata") or {}).get("historical_provenance_uncertain")):
                if persist and document.get("document_id"):
                    db.update_opportunity_document_extraction(
                        conn, str(document["document_id"]), "PROVENANCE_UNCERTAIN"
                    )
                continue
            if persist:
                source = str(document.get("url") or document.get("accession") or "")
                published = str(document.get("published_at") or document.get("filed_at") or "")
                if source and published:
                    db.supersede_document_evidence_versions(conn, ticker, source, published)
            document_stamp = _parse_time(
                document.get("published_at") or document.get("filed_at")
                or document.get("document_date")
            )
            if document_stamp and document_stamp > current.astimezone(timezone.utc):
                continue
            snapshot = normalize_document(ticker, document, now=current)
            age = (snapshot.get("data_quality") or {}).get("age_days")
            if age is not None and age > max_age:
                if persist and document.get("document_id"):
                    db.update_opportunity_document_extraction(
                        conn, str(document["document_id"]), "STALE_SKIPPED"
                    )
                continue
            # Social/opinion is a hint only and cannot become confirmation.
            if snapshot["source_tier"] == "HINT_ONLY":
                continue
            if not is_research_document(snapshot):
                if persist and document.get("document_id"):
                    db.update_opportunity_document_extraction(
                        conn, str(document["document_id"]), "NO_MATERIAL_EVIDENCE"
                    )
                continue
            source_documents = _snapshot_sources(snapshot)
            if source_documents:
                snapshots = [
                    row for row in snapshots
                    if not (_snapshot_sources(row) & source_documents)
                    or row.get("fingerprint") == snapshot.get("fingerprint")
                ]
            if persist:
                active_ids_by_source = {
                    source: {
                        str(row.get("evidence_id"))
                        for row in snapshot.get("evidence") or []
                        if str(row.get("source_document") or "") == source
                        and row.get("evidence_id")
                    }
                    for source in source_documents
                }
                for source, active_ids in active_ids_by_source.items():
                    db.reconcile_document_evidence(conn, ticker, source, active_ids)
                    db.replace_document_business_snapshots(
                        conn, ticker, source, str(snapshot["fingerprint"])
                    )
                db.save_business_change_snapshot(conn, snapshot)
                for evidence in snapshot.get("evidence") or []:
                    db.save_opportunity_evidence(conn, evidence)
                if document.get("document_id"):
                    db.update_opportunity_document_extraction(
                        conn, str(document["document_id"]),
                        "AVAILABLE" if (snapshot.get("data_quality") or {}).get(
                            "numeric_evidence", 0
                        ) else "PARTIAL",
                    )
            snapshots.append(snapshot)
        unique = {row["fingerprint"]: row for row in snapshots if row.get("fingerprint")}
        snapshots = sorted(unique.values(), key=lambda row: str(
            row.get("period_end") or row.get("document_date") or row.get("created_at") or ""
        ), reverse=True)
        state = evaluate_discovery(
            ticker=ticker, snapshots=snapshots,
            expectation=(expectations or {}).get(ticker), quote=quotes.get(ticker), cfg=settings,
            as_of=current,
        )
        state["_source_snapshots"] = snapshots[:64]
        if persist:
            db.upsert_business_change_state(conn, state)
        output[ticker] = state
    return output


def rescore_with_expectations(cfg: Any, conn: Any,
                              states: dict[str, dict[str, Any]],
                              expectations: dict[str, dict[str, Any]],
                              quotes: dict[str, Any], *, now: datetime | None = None,
                              persist: bool = True) -> dict[str, dict[str, Any]]:
    """Re-score the cheap board after the bounded revision-provider pass."""
    from services import db
    settings = getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}
    output = {}
    for ticker in states:
        current = now or datetime.now(timezone.utc)
        persisted_snapshots = db.business_change_snapshots(
            conn, ticker, limit=64, as_of=current.isoformat(timespec="seconds")
        )
        in_memory = list(states[ticker].get("_source_snapshots") or [])
        # The current parser output must win for an identical source fingerprint.
        # Otherwise a read-only/manual rescore can silently restore an older DB
        # snapshot after extraction logic has recovered additional evidence.
        snapshots = list({
            row.get("fingerprint"): row for row in [*persisted_snapshots, *in_memory]
            if row.get("fingerprint")
        }.values())
        snapshots.sort(key=lambda row: str(
            row.get("period_end") or row.get("document_date") or row.get("created_at") or ""
        ), reverse=True)
        state = evaluate_discovery(
            ticker=ticker, snapshots=snapshots, expectation=expectations.get(ticker),
            quote=quotes.get(ticker), cfg=settings, as_of=current,
        )
        state["_source_snapshots"] = snapshots[:64]
        if persist:
            db.upsert_business_change_state(conn, state)
        output[ticker] = state
    return output


def discovery_board(states: dict[str, dict[str, Any]], *, limit: int = 100) -> dict[str, Any]:
    sections = {
        "NEW_BUSINESS_INFLECTIONS": [], "NEW_EXPECTATION_REVISIONS": [],
        "PRICE_FUNDAMENTAL_DIVERGENCES": [], "ORDER_BACKLOG_INFLECTIONS": [],
        "CAPACITY_CONSTRAINTS": [], "TRANSFORMATION_MA": [], "NEGATIVE_RESETS": [],
    }
    mapping = {
        "REVENUE_INFLECTION": "NEW_BUSINESS_INFLECTIONS",
        "SEGMENT_INFLECTION": "NEW_BUSINESS_INFLECTIONS",
        "MARGIN_INFLECTION": "NEW_BUSINESS_INFLECTIONS",
        "FCF_INFLECTION": "NEW_BUSINESS_INFLECTIONS",
        "ANALYST_REVISION": "NEW_EXPECTATION_REVISIONS",
        "ESTIMATE_REVISION": "NEW_EXPECTATION_REVISIONS",
        "PRICE_BUSINESS_DIVERGENCE": "PRICE_FUNDAMENTAL_DIVERGENCES",
        "ORDER_INFLECTION": "ORDER_BACKLOG_INFLECTIONS",
        "BACKLOG_INFLECTION": "ORDER_BACKLOG_INFLECTIONS",
        "CAPACITY_CONSTRAINT": "CAPACITY_CONSTRAINTS",
        "M&A_TRANSFORMATION": "TRANSFORMATION_MA",
    }
    ranked = sorted(states.values(), key=lambda row: -float(row.get("discovery_priority") or 0))[:limit]
    for state in ranked:
        if state.get("discovery_stage") in {STAGE_BUSINESS_LEADS, STAGE_EXPECTATIONS_FOLLOW}:
            sections["PRICE_FUNDAMENTAL_DIVERGENCES"].append(state)
        for trigger in state.get("triggers") or []:
            section = ("NEGATIVE_RESETS" if trigger.get("direction") == "NEGATIVE"
                       else mapping.get(trigger.get("class")))
            if section and state not in sections[section]:
                sections[section].append(state)
    return {key: value[:limit] for key, value in sections.items()}
