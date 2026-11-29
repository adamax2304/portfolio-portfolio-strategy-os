"""Deterministic research integrity for Emerging Business Discovery.

The module keeps arithmetic and evidence sufficiency outside the LLM.  Every
derived number retains its period, unit, comparison basis and source.  Missing
evidence remains missing; it is never converted into a neutral numeric score.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import re
from typing import Any, Iterable


PRIMARY_TIERS = {"TIER_1", "TIER_2"}
GROWTH_METRICS = {
    "revenue_growth", "annual_recurring_revenue_growth",
    "subscription_revenue_growth", "backlog_growth", "orders_growth",
    "organic_revenue_growth",
}
MONETARY_METRICS = {
    "revenue", "net_revenue", "subscription_revenue", "annual_recurring_revenue",
    "backlog_current", "orders_current", "operating_cash_flow", "capital_expenditures",
    "free_cash_flow", "cash", "debt", "ebitda", "net_income", "gross_profit",
    "operating_income", "enterprise_value", "working_capital", "debt_maturities",
    "grants", "customer_prepayments", "atm_remaining", "shelf_capacity",
    "funding_required_to_next_milestone", "funding_required_to_scale",
    "stock_based_compensation", "acquisition_revenue_contribution",
}


def number(value: Any) -> float | None:
    if isinstance(value, dict):
        for key in ("value", "current", "current_pct", "amount", "committed_value"):
            if key in value:
                return number(value.get(key))
        return None
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(str(value).replace(",", "").replace("%", "").strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def normalized_numeric(row: dict[str, Any]) -> float | None:
    value = number(row.get("value"))
    if value is None:
        return None
    if str(row.get("metric") or "") not in MONETARY_METRICS:
        return value
    unit = str(row.get("unit") or "").casefold()
    scale = {"thousand": 1_000, "thousands": 1_000,
             "million": 1_000_000, "millions": 1_000_000,
             "billion": 1_000_000_000, "billions": 1_000_000_000}.get(unit, 1)
    return value * scale


def parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None \
            else parsed.astimezone(timezone.utc)
    except (TypeError, ValueError):
        return None


def issuer_binding_usable(row: dict[str, Any]) -> bool:
    """Reject a proven generic-name match without changing source history."""
    metadata = row.get("metadata") or row.get("metadata_json") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except ValueError:
            return False
    validation = metadata.get("entity_validation") if isinstance(metadata, dict) else None
    if not isinstance(validation, dict):
        return True
    if str(validation.get("status") or "").upper() in {"FAIL", "REJECTED"}:
        return False
    if validation.get("reason") != "issuer_name_in_content":
        return True
    generic = {"company", "companies", "corporation", "corporations", "inc",
               "incorporated", "corp", "group", "holdings", "limited", "ltd",
               "plc", "the", "sa", "nv"}
    terms = validation.get("matched_terms")
    if not isinstance(terms, list) or not terms:
        return True
    return any(str(term).strip().casefold().strip(".,") not in generic for term in terms)


def available(rows: Iterable[dict[str, Any]], metric: str | None = None,
              *, scopes: set[str] | None = None) -> list[dict[str, Any]]:
    return [dict(row) for row in rows
            if str(row.get("field_state") or "").upper() == "AVAILABLE"
            and issuer_binding_usable(row)
            and (metric is None or str(row.get("metric")) == metric)
            and (not scopes or str(row.get("scope")) in scopes)]


_PERIOD_RE = re.compile(
    r"period\s+(?P<start>\d{4}-\d{2}-\d{2})\s+to\s+"
    r"(?P<end>\d{4}-\d{2}-\d{2})", re.I,
)


def _period_bounds(row: dict[str, Any]) -> tuple[datetime | None, datetime | None]:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    start = parse_time(metadata.get("period_start") or metadata.get("start"))
    end = parse_time(metadata.get("period_end") or metadata.get("end") or row.get("period"))
    match = _PERIOD_RE.search(str(row.get("source_span") or ""))
    if match:
        start = start or parse_time(match.group("start"))
        end = end or parse_time(match.group("end"))
    return start, end


def _period_kind(start: datetime | None, end: datetime | None,
                 metadata: dict[str, Any]) -> tuple[str, int | None]:
    explicit = str(metadata.get("period_kind") or metadata.get("fiscal_period_kind") or "").upper()
    days = (end.date() - start.date()).days + 1 if start and end else None
    if explicit:
        return explicit, days if days is not None and days > 0 else None
    if days is None or days <= 0:
        return "UNSPECIFIED", None
    if 70 <= days <= 110:
        return "QUARTER", days
    if 160 <= days <= 210:
        return "YTD_6M", days
    if 245 <= days <= 305:
        return "YTD_9M", days
    if 330 <= days <= 385:
        return "ANNUAL", days
    return "OTHER", days


def typed_series(rows: Iterable[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    """Return comparable observations without losing XBRL period semantics."""
    observations: list[dict[str, Any]] = []
    for row in available(rows, metric):
        value = normalized_numeric(row)
        if value is None:
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        start, end = _period_bounds(row)
        kind, duration = _period_kind(start, end, metadata)
        observations.append({
            "metric": metric, "value": value,
            "unit": "currency" if metric in MONETARY_METRICS else row.get("unit"),
            "raw_value": row.get("value"), "raw_unit": row.get("unit"),
            "period_start": start.date().isoformat() if start else None,
            "period_end": end.date().isoformat() if end else None,
            "period_kind": kind, "duration_days": duration,
            "source": row.get("source_document"),
            "source_timestamp": row.get("source_timestamp"),
            "source_tier": row.get("source_tier"),
            "source_field": metadata.get("source_field") or metadata.get("tag") or metric,
            "source_field_status": "EXACT" if (
                metadata.get("source_field") or metadata.get("tag")
            ) else "CANONICAL_FALLBACK",
            "evidence_id": row.get("evidence_id"),
            "source_span": row.get("source_span"),
        })
    # Prefer duration facts over duplicate instant facts for the same period/value.
    observations.sort(key=lambda item: (
        parse_time(item.get("period_end")) or datetime.min.replace(tzinfo=timezone.utc),
        0 if item.get("duration_days") else 1,
    ))
    selected: dict[tuple[str, float, str], dict[str, Any]] = {}
    for item in observations:
        key = (str(item.get("period_end") or ""), float(item["value"]),
               str(item.get("unit") or ""))
        prior = selected.get(key)
        if prior is None or (not prior.get("duration_days") and item.get("duration_days")):
            selected[key] = item
    return sorted(selected.values(), key=lambda item: (
        parse_time(item.get("period_end")) or datetime.min.replace(tzinfo=timezone.utc),
        item.get("duration_days") or 0,
    ))


def _pct(current: float, comparison: float) -> float | None:
    if comparison == 0:
        return None
    return round((current / comparison - 1.0) * 100.0, 2)


def _comparable(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left.get("period_kind") != right.get("period_kind"):
        return False
    ld, rd = left.get("duration_days"), right.get("duration_days")
    return ld is not None and rd is not None and abs(int(ld) - int(rd)) <= 14


def _derived_growth_records(series: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for index, current in enumerate(series):
        current_end = parse_time(current.get("period_end"))
        if not current_end or current.get("period_kind") == "UNSPECIFIED":
            continue
        yoy = []
        qoq = []
        for previous in series[:index]:
            previous_end = parse_time(previous.get("period_end"))
            if not previous_end or not _comparable(current, previous):
                continue
            distance = (current_end.date() - previous_end.date()).days
            if 330 <= distance <= 400:
                yoy.append((abs(distance - 365), previous))
            if current.get("period_kind") == "QUARTER" and 70 <= distance <= 120:
                qoq.append((abs(distance - 91), previous))
        for basis, candidates in (("YOY", yoy), ("QOQ", qoq)):
            if not candidates:
                continue
            previous = min(candidates, key=lambda item: item[0])[1]
            growth = _pct(float(current["value"]), float(previous["value"]))
            if growth is None:
                continue
            output.append({
                "metric": current["metric"], "current_value": current["value"],
                "comparison_value": previous["value"], "growth_pct": growth,
                "comparison_basis": basis, "unit": current.get("unit"),
                "growth_unit": "percent",
                "period": current.get("period_end"),
                "comparison_period": previous.get("period_end"),
                "period_kind": current.get("period_kind"),
                "source": current.get("source"),
                "comparison_source": previous.get("source"),
                "source_field": current.get("source_field"),
                "comparison_source_field": previous.get("source_field"),
                "source_field_status": current.get("source_field_status"),
                "comparison_source_field_status": previous.get("source_field_status"),
                "evidence_ids": [value for value in (
                    current.get("evidence_id"), previous.get("evidence_id")
                ) if value],
                "derivation": "current/comparison-1",
                "verified": True,
            })
    return output


def _explicit_growth_records(rows: Iterable[dict[str, Any]], metric: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for row in available(rows, metric):
        value = number(row.get("value"))
        unit = str(row.get("unit") or "").casefold()
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        span = str(row.get("source_span") or "")
        basis = str(metadata.get("comparison_basis") or "").upper()
        if not basis:
            if re.search(r"\b(?:yoy|year[- ]over[- ]year|year on year)\b", span, re.I):
                basis = "YOY"
            elif re.search(r"\b(?:qoq|quarter[- ]over[- ]quarter|sequential)\b", span, re.I):
                basis = "QOQ"
            else:
                dates = re.findall(r"\d{4}-\d{2}-\d{2}", span)
                if len(dates) >= 2:
                    current, comparison = parse_time(dates[0]), parse_time(dates[-1])
                    if current and comparison:
                        days = abs((current.date() - comparison.date()).days)
                        basis = "YOY" if 330 <= days <= 400 else \
                            "QOQ" if 70 <= days <= 120 else ""
        current_value = number(metadata.get("current_value"))
        comparison_value = number(metadata.get("comparison_value"))
        metric_unit = metadata.get("metric_unit") or metadata.get("underlying_unit")
        source_field = metadata.get("source_field") or metadata.get("tag")
        valid = value is not None and unit in {"percent", "percentage", "pct", "%"} \
            and basis in {"YOY", "QOQ", "TTM"} \
            and current_value is not None and comparison_value is not None \
            and bool(metric_unit) and bool(source_field) and bool(row.get("period")) \
            and bool(row.get("source_document"))
        record = {
            "metric": metric, "growth_pct": value, "comparison_basis": basis or "UNVERIFIED",
            "current_value": current_value, "comparison_value": comparison_value,
            "period": row.get("period"),
            "comparison_period": metadata.get("comparison_period"),
            "unit": metric_unit, "growth_unit": "percent",
            "source": row.get("source_document"), "source_field": source_field,
            "evidence_ids": [row.get("evidence_id")] if row.get("evidence_id") else [],
            "verified": valid,
        }
        (accepted if valid else rejected).append(record)
    return accepted, rejected


def growth_analysis(rows: Iterable[dict[str, Any]], metric: str) -> dict[str, Any]:
    series = typed_series(rows, metric)
    derived = _derived_growth_records(series)
    explicit_metric = metric if metric in GROWTH_METRICS else f"{metric}_growth"
    explicit, rejected = _explicit_growth_records(rows, explicit_metric)
    # Explicit first-party disclosures take precedence when their period is current.
    records = derived + explicit
    deduplicated: dict[tuple[str, str, float], dict[str, Any]] = {}
    for row in records:
        key = (str(row.get("comparison_basis") or ""), str(row.get("period") or ""),
               round(float(row.get("growth_pct") or 0), 4))
        prior = deduplicated.get(key)
        if prior is None or (row.get("comparison_value") is not None
                             and prior.get("comparison_value") is None):
            deduplicated[key] = row
    records = list(deduplicated.values())
    records.sort(key=lambda row: parse_time(row.get("period")) or datetime.min.replace(
        tzinfo=timezone.utc
    ))
    primary = None
    for basis in ("YOY", "TTM"):
        candidates = [row for row in records if row.get("comparison_basis") == basis]
        if candidates:
            latest_period = max(
                (parse_time(row.get("period")) for row in candidates if parse_time(row.get("period"))),
                default=None,
            )
            latest = [row for row in candidates
                      if parse_time(row.get("period")) == latest_period] if latest_period else candidates
            primary = max(latest, key=lambda row: (
                row.get("comparison_value") is not None,
                row.get("current_value") is not None,
            ))
            break
    qoq = [row for row in records if row.get("comparison_basis") == "QOQ"]
    # Sequential changes are supplemental unless a same-season comparison exists.
    seasonality_checked = bool(primary and primary.get("comparison_basis") in {"YOY", "TTM"})
    if primary is None and qoq and seasonality_checked:
        primary = qoq[-1]
    prior_same_basis = None
    if primary:
        same = [row for row in records if row is not primary
                and row.get("comparison_basis") == primary.get("comparison_basis")
                and str(row.get("period") or "") != str(primary.get("period") or "")]
        if same:
            latest_prior_period = max(
                (parse_time(row.get("period")) for row in same if parse_time(row.get("period"))),
                default=None,
            )
            latest_prior = [row for row in same
                            if parse_time(row.get("period")) == latest_prior_period] \
                if latest_prior_period else same
            prior_same_basis = max(latest_prior, key=lambda row: (
                row.get("comparison_value") is not None,
                row.get("current_value") is not None,
            ))
    acceleration = None
    if primary and prior_same_basis:
        acceleration = round(float(primary["growth_pct"]) - float(prior_same_basis["growth_pct"]), 2)
    return {
        "metric": metric, "status": "AVAILABLE" if primary else "UNVERIFIED",
        "primary": primary, "supplemental_qoq": qoq[-1] if qoq else None,
        "prior_same_basis": prior_same_basis, "acceleration_pct_points": acceleration,
        "seasonality_checked": seasonality_checked,
        "observations": series, "growth_records": records,
        "rejected_growth_claims": rejected,
        "rule": "YOY_THEN_TTM_THEN_SEASONALITY_CHECKED_QOQ",
    }


def change_detector(rows: list[dict[str, Any]]) -> dict[str, Any]:
    features: dict[str, Any] = {}
    score_parts: list[float] = []
    evidence_ids: list[str] = []
    for metric in ("revenue", "annual_recurring_revenue", "subscription_revenue",
                   "backlog_current", "orders_current"):
        analysis = growth_analysis(rows, metric)
        if metric == "revenue":
            normalized = [row for row in available(rows, "normalized_revenue_growth")
                          if row.get("source_tier") in PRIMARY_TIERS
                          and (row.get("metadata") or {}).get("normalization") ==
                          "REPORTED_REVENUE_MINUS_PATENT_SETTLEMENT"]
            normalized.sort(key=lambda row: str(row.get("period") or ""))
            latest_period = str((analysis.get("primary") or {}).get("period") or "")
            if normalized and latest_period and str(normalized[-1].get("period")) == latest_period:
                row = normalized[-1]
                metadata = row.get("metadata") or {}
                reported = analysis.get("primary")
                analysis = {**analysis, "reported_primary": reported,
                            "normalization": metadata.get("normalization"),
                            "primary": {
                                "growth_pct": number(row.get("value")),
                                "comparison_basis": "YOY", "period": row.get("period"),
                                "current_value": metadata.get("normalized_current_usd"),
                                "comparison_value": metadata.get("normalized_prior_usd"),
                                "unit": "currency", "source": row.get("source_document"),
                                "evidence_ids": [row.get("evidence_id")],
                                "normalization_bridge": metadata,
                            }}
        primary = analysis.get("primary") or {}
        if analysis.get("observations"):
            features[metric] = analysis
        if primary:
            growth = float(primary.get("growth_pct") or 0)
            acceleration = analysis.get("acceleration_pct_points")
            score_parts.append(min(max(50.0 + growth * 0.7 + (
                max(min(float(acceleration), 20), -20) * 0.5 if acceleration is not None else 0
            ), 0), 100))
            evidence_ids.extend(primary.get("evidence_ids") or [])
    # Margins are percentage-point series, not revenue growth rates.
    for metric in ("gross_margin", "operating_margin"):
        series = typed_series(rows, metric)
        if series:
            features[metric] = {"observations": series, "status": "AVAILABLE"}
            evidence_ids.extend(row.get("evidence_id") for row in series[-2:] if row.get("evidence_id"))
    qualitative = [row for row in available(rows) if str(row.get("metric")) in {
        "commercialization_stage", "customer_validation", "capacity", "contract",
        "government_award", "strategic_investment", "business_model_change",
        "acquisition", "design_win", "new_product", "program_award",
    }]
    if qualitative:
        score_parts.append(min(55 + len(qualitative) * 7, 90))
        evidence_ids.extend(str(row["evidence_id"]) for row in qualitative if row.get("evidence_id"))
    score = round(sum(score_parts) / len(score_parts), 1) if score_parts else 0.0
    return {
        "score": score, "features": features,
        "growth_statement_contract": (
            "metric/current_value/comparison_value/comparison_basis/period/unit/source"
        ),
        "qualitative_change_count": len(qualitative),
        "evidence_ids": list(dict.fromkeys(value for value in evidence_ids if value)),
        "status": "DETECTED" if score >= 60 and evidence_ids else
                  "POSSIBLE" if evidence_ids else "INSUFFICIENT_EVIDENCE",
    }


def evidence_quality(rows: list[dict[str, Any]], *, causal_chain: dict[str, Any] | None = None,
                     expectations: dict[str, Any] | None = None) -> dict[str, Any]:
    facts = available(rows)
    primary = [row for row in facts if str(row.get("source_tier")) in PRIMARY_TIERS]
    primary_docs = {str(row.get("source_document")) for row in primary if row.get("source_document")}
    primary_score = min(100.0, 30 + len(primary) * 5 + len(primary_docs) * 8) if primary else 0.0
    conflicts = sum(str(row.get("provenance_status") or "").upper().startswith("INVALID") for row in facts)
    typed = sum(bool(row.get("unit") and (row.get("period") or not isinstance(row.get("value"), (int, float))))
                for row in primary)
    consistency = max(min(55 + typed * 3 - conflicts * 20, 100), 0) if primary else 0.0
    chain = causal_chain or {}
    links = chain.get("links") or []
    verified = sum(row.get("status") == "VERIFIED" for row in links)
    plausible = sum(row.get("status") == "PLAUSIBLE" for row in links)
    causal = round((verified + plausible * 0.45) / max(len(links), 1) * 100, 1) if links else 0.0
    exp = expectations or {}
    expectations_score = float(exp.get("coverage_pct") or 0)
    composite = round(primary_score * 0.35 + consistency * 0.25 + causal * 0.2
                      + expectations_score * 0.2, 1)
    return {
        "score": composite,
        "primary_source_quality": round(primary_score, 1),
        "data_consistency": round(consistency, 1),
        "causal_thesis_confidence": causal,
        "expectations_evidence_quality": round(expectations_score, 1),
        "available_count": len(facts), "primary_material_count": len(primary),
        "independent_primary_documents": len(primary_docs),
        "evidence_ids": [str(row["evidence_id"]) for row in primary if row.get("evidence_id")],
        "confidence": "HIGH" if composite >= 75 else "MEDIUM" if composite >= 50 else "LOW",
    }


def _latest(rows: list[dict[str, Any]], metrics: set[str]) -> dict[str, Any] | None:
    candidates = [row for row in available(rows) if str(row.get("metric")) in metrics]
    if not candidates:
        return None
    return max(candidates, key=lambda row: parse_time(row.get("period") or row.get("source_timestamp"))
               or datetime.min.replace(tzinfo=timezone.utc))


def _fact(row: dict[str, Any] | None, *, basis: str | None = None) -> dict[str, Any] | None:
    if not row:
        return None
    return {
        "metric": row.get("metric"), "value": normalized_numeric(row)
        if number(row.get("value")) is not None else row.get("value"),
        "unit": "currency" if row.get("metric") in MONETARY_METRICS else row.get("unit"),
        "raw_value": row.get("value"), "raw_unit": row.get("unit"),
        "period": row.get("period"), "comparison_basis": basis,
        "source": row.get("source_document"), "source_field": (
            (row.get("metadata") or {}).get("source_field")
            if isinstance(row.get("metadata"), dict) else None
        ), "evidence_id": row.get("evidence_id"),
    }


def _market_returns(conn: Any, ticker: str, quote: dict[str, Any], *, as_of: datetime
                    ) -> dict[str, float | None]:
    current = number(quote.get("price"))
    if current is None:
        return {"3m": None, "6m": None, "1y": None}
    output: dict[str, float | None] = {}
    for label, days in (("3m", 91), ("6m", 182), ("1y", 365)):
        cutoff = datetime.fromtimestamp(as_of.timestamp() - days * 86400, tz=timezone.utc)
        window_start = datetime.fromtimestamp(cutoff.timestamp() - 45 * 86400, tz=timezone.utc)
        window_end = datetime.fromtimestamp(cutoff.timestamp() + 45 * 86400, tz=timezone.utc)
        row = conn.execute(
            "SELECT price,snapshot_at FROM price_snapshots WHERE ticker=? "
            "AND snapshot_at BETWEEN ? AND ? AND snapshot_at<=? "
            "ORDER BY ABS(julianday(snapshot_at)-julianday(?)) LIMIT 1",
            (ticker.upper(), window_start.isoformat(timespec="seconds"),
             window_end.isoformat(timespec="seconds"), as_of.isoformat(timespec="seconds"),
             cutoff.isoformat(timespec="seconds")),
        ).fetchone()
        prior = number(row["price"]) if row else None
        output[label] = round((current / prior - 1) * 100, 2) if prior not in {None, 0} else None
    return output


def expectations_packet(conn: Any, ticker: str, rows: list[dict[str, Any]],
                        quote: dict[str, Any], *, as_of: datetime | None = None) -> dict[str, Any]:
    from services import db
    current = as_of or datetime.now(timezone.utc)
    cutoff = current.isoformat(timespec="seconds")
    revision = db.latest_opportunity_revision_state(conn, ticker, as_of=cutoff) or {}
    events = db.opportunity_expectation_events(conn, ticker, as_of=cutoff, limit=50)
    valuation_available = any(available(rows, metric) for metric in {
        "enterprise_value", "market_cap", "price_to_sales", "ev_to_revenue",
        "ev_to_ebitda", "forward_ev_to_ebitda", "fcf_yield", "price_to_earnings",
    }) or any(number(quote.get(key)) is not None for key in (
        "market_cap", "enterprise_value", "forward_pe", "trailing_pe"
    ))
    price_performance = _market_returns(conn, ticker, quote, as_of=current)
    for label, key in (("3m", "return_3m_pct"), ("6m", "return_6m_pct"),
                       ("1y", "return_1y_pct")):
        supplied = number(quote.get(key))
        if supplied is not None:
            price_performance[label] = supplied
    compact_revision = {key: revision.get(key) for key in (
        "expectation_score", "eps_revision_7d", "eps_revision_30d",
        "revenue_revision_30d", "target_revision_30d", "rating_revision_score",
        "consensus_revenue", "consensus_ebitda", "consensus_eps",
    ) if revision.get(key) is not None}
    fields = {
        "current_valuation": valuation_available,
        "price_performance_3m_6m_1y": all(value is not None for value in price_performance.values()),
        "historical_valuation_range": bool(available(rows, "historical_valuation_range")),
        "consensus_estimates": any(revision.get(key) is not None for key in (
            "consensus_revenue", "consensus_ebitda", "consensus_eps", "expectation_score"
        )),
        "estimate_revisions": bool(revision) or bool(events),
        "guidance_changes": bool(available(rows, "guidance")),
        "earnings_price_reaction": bool(available(rows, "earnings_price_reaction")),
        "peer_multiples": bool(available(rows, "peer_valuation")),
    }
    missing = [field for field, present in fields.items() if not present]
    coverage = round((len(fields) - len(missing)) / len(fields) * 100, 1)
    return {
        "status": "AVAILABLE" if not missing else "INSUFFICIENT_DATA",
        "score": None, "rating": "UNRATED" if missing else "PENDING_CALCULATION",
        "coverage_pct": coverage, "fields": fields, "missing": missing,
        "price_performance": price_performance, "revision_state": compact_revision,
        "analyst_action_count": len(events),
        "rule": "No Expectations Gap score until every minimum expectations field is verified.",
    }


def score_expectations_gap(packet: dict[str, Any], change_score: float) -> dict[str, Any]:
    output = dict(packet)
    if packet.get("status") != "AVAILABLE":
        output.update(score=None, rating="UNRATED")
        return output
    revision = packet.get("revision_state") or {}
    expectation = number(revision.get("expectation_score"))
    if expectation is None:
        output.update(status="INSUFFICIENT_DATA", score=None, rating="UNRATED")
        return output
    score = min(max(float(change_score) - expectation * 0.45 + 30, 0), 100)
    output.update(score=round(score, 1), rating=(
        "HIGH" if score >= 70 else "MEDIUM" if score >= 50 else "LOW"
    ))
    return output


def freshness(rows: list[dict[str, Any]], quote: dict[str, Any], *, now: datetime) -> dict[str, Any]:
    primary = [row for row in available(rows) if str(row.get("source_tier")) in PRIMARY_TIERS]
    financial = [row for row in primary if str(row.get("metric")) in {
        "revenue", "revenue_growth", "gross_margin", "operating_margin",
        "operating_cash_flow", "free_cash_flow", "cash", "debt", "guidance",
    }]
    financial_stamps = [parse_time(row.get("source_timestamp")) for row in financial]
    material_stamps = [parse_time(row.get("source_timestamp")) for row in primary]
    newest_financial = max((stamp for stamp in financial_stamps if stamp), default=None)
    newest_material = max((stamp for stamp in material_stamps if stamp), default=None)
    age = (now - newest_financial).total_seconds() / 86400 if newest_financial else None
    score = None if age is None else 100.0 if age <= 30 else 90.0 if age <= 45 else \
        75.0 if age <= 90 else 50.0 if age <= 120 else 0.0
    status = "UNVERIFIED" if age is None else "FRESH" if age <= 45 else \
        "CURRENT" if age <= 120 else "STALE"
    response = number(quote.get("return_20d_pct"))
    quote_at = parse_time(quote.get("market_as_of") or quote.get("as_of"))
    quote_age_hours = max((now - quote_at).total_seconds() / 3600, 0.0) if quote_at else None
    quote_status = (
        "UNVERIFIED" if number(quote.get("price")) is None or quote_at is None else
        "CURRENT" if quote_age_hours <= 96 else "STALE"
    )
    return {
        "score": score, "status": status,
        "newest_financial_source_at": newest_financial.isoformat(timespec="seconds")
        if newest_financial else None,
        "newest_material_source_at": newest_material.isoformat(timespec="seconds")
        if newest_material else None,
        "age_days": round(age, 1) if age is not None else None,
        "supersession_check": (
            "REGISTRY_CHECKED_WEB_CONFIRMATION_REQUIRED" if newest_material else "UNVERIFIED"
        ),
        "market_reset_status": "WATCH_FOR_RESET" if response is not None and response > 35 else "NONE",
        "price_response_20d_pct": response,
        "quote_status": quote_status,
        "quote_age_hours": round(quote_age_hours, 1) if quote_age_hours is not None else None,
        "quote_source": quote.get("source"),
        "quote_timestamp": quote_at.isoformat(timespec="seconds") if quote_at else None,
        "rule": "Source freshness is mechanical; price action is a separate timing field.",
    }


def _annualized_observation_value(observation: dict[str, Any] | None) -> tuple[float | None, str]:
    if not observation:
        return None, "UNAVAILABLE"
    value = number(observation.get("value"))
    if value is None:
        return None, "UNAVAILABLE"
    kind = str(observation.get("period_kind") or "UNSPECIFIED").upper()
    factor = {
        "QUARTER": 4.0, "YTD_6M": 2.0, "YTD_9M": 4.0 / 3.0,
        "ANNUAL": 1.0, "TTM": 1.0,
    }.get(kind)
    if factor is None:
        return None, f"{kind}_NOT_ANNUALIZABLE"
    return float(value) * factor, f"{kind}_ANNUALIZED_X{factor:.3f}"


def _core_product_revenue_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    accepted = []
    excluded_ids = []
    non_core_markers = (
        "non-core revenue", "ancillary revenue", "airport operations",
        "not aircraft revenue", "pre-commercial product",
    )
    for row in available(rows, "revenue"):
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        attribution = str(metadata.get("revenue_attribution") or "").upper()
        span = str(row.get("source_span") or "").casefold()
        non_core = attribution in {"NON_CORE", "ANCILLARY", "ACQUIRED_NON_CORE"} or any(
            marker in span for marker in non_core_markers
        )
        if non_core:
            if row.get("evidence_id"):
                excluded_ids.append(str(row["evidence_id"]))
            continue
        accepted.append(row)
    return accepted, excluded_ids


def business_maturity(rows: list[dict[str, Any]], change: dict[str, Any]) -> dict[str, Any]:
    core_rows, excluded_ids = _core_product_revenue_rows(rows)
    revenues = typed_series(core_rows, "revenue")
    latest = revenues[-1]["value"] if revenues else None
    annualized_revenue, annualized_basis = _annualized_observation_value(
        revenues[-1] if revenues else None
    )
    primary_growth = ((change.get("features") or {}).get("revenue") or {}).get("primary") or {}
    growth = number(primary_growth.get("growth_pct"))
    if latest is None:
        label = "PRE_REVENUE_CORE_PRODUCT" if excluded_ids else "PRE_REVENUE"
    elif len(revenues) < 3:
        label = "EARLY_COMMERCIAL"
    elif growth is not None and growth > 0 and any(
            number(record.get("growth_pct")) is not None and float(record["growth_pct"]) < 0
            and record.get("comparison_basis") == primary_growth.get("comparison_basis")
            for record in (((change.get("features") or {}).get("revenue") or {}).get("growth_records") or [])[:-1]):
        label = "TURNAROUND"
    elif annualized_revenue is not None and annualized_revenue < 100_000_000 \
            and growth is not None and growth >= 20:
        label = "SCALING"
    else:
        label = "ESTABLISHED"
    return {"label": label, "latest_revenue": latest,
            "annualized_revenue": annualized_revenue,
            "annualized_revenue_basis": annualized_basis,
            "non_core_revenue_evidence_ids": excluded_ids,
            "evidence_ids": [row.get("evidence_id") for row in revenues[-3:] if row.get("evidence_id")]}


def _status_block(rows: list[dict[str, Any]], fields: dict[str, set[str]]) -> dict[str, Any]:
    values = {name: _fact(_latest(rows, metrics)) for name, metrics in fields.items()}
    missing = [name for name, value in values.items() if value is None]
    return {"status": "AVAILABLE" if not missing else "PARTIAL" if len(missing) < len(fields)
            else "UNVERIFIED", "values": values, "missing": missing}


def capital_structure(rows: list[dict[str, Any]], *,
                      business_model_name: str | None = None) -> dict[str, Any]:
    block = _status_block(rows, {
        "gross_debt": {"debt"}, "cash": {"cash"}, "ebitda": {"ebitda"},
        "debt_to_ebitda": {"debt_to_ebitda"}, "maturities": {"debt_maturities"},
        "interest_rate": {"interest_rate", "interest_expense"},
        "revolver": {"revolver_availability", "revolver_undrawn_commitment"},
        "broker_dealer_funding": {"broker_dealer_funding"},
        "pershing_clearing_funding": {"pershing_clearing_funding"},
        "cibc_convertible_funding": {"cibc_convertible_funding"},
        "regulatory_net_capital": {"regulatory_net_capital", "regulatory_capital"},
        "covenants": {"debt_covenants"},
        "convertibles": {"convertible_securities"}, "share_dilution": {"share_count"},
        "stock_compensation": {"stock_based_compensation"},
        "recent_equity_issuance": {"equity_issuance", "atm_remaining"},
        "acquisition_financing": {"acquisition_financing"},
    })
    cash = number((block["values"].get("cash") or {}).get("value"))
    debt = number((block["values"].get("gross_debt") or {}).get("value"))
    fcf = _fact(_latest(rows, {"free_cash_flow"}))
    if business_model_name == "FINANCIAL_INSTITUTION":
        block["net_debt"] = None
        block["net_debt_status"] = "NOT_APPLICABLE_TO_BROKER_DEALER_FUNDING_MODEL"
        block["liquidity_conclusion"] = "REVIEW_REPORTED_FUNDING_AND_REGULATORY_CAPITAL"
        block["rule"] = (
            "Do not infer industrial net debt by subtracting cash from only the "
            "short-term-financing balance; assess broker/clearing funding separately."
        )
    else:
        immediate = cash is not None and debt is not None and fcf is not None
        block["net_debt"] = round(debt - cash, 2) if debt is not None and cash is not None else None
        block["liquidity_conclusion"] = (
            "NO_IMMEDIATE_LIQUIDITY_STRESS_DETECTED" if immediate else "UNVERIFIED"
        )
    block["full_review_complete"] = not block["missing"]
    return block


def financial_institution_profile(rows: list[dict[str, Any]],
                                  classification: dict[str, Any]) -> dict[str, Any]:
    theme = str(classification.get("primary_theme") or "")
    common = {
        "revenue": {"revenue", "net_revenue"},
        "net_income": {"net_income"},
        "equity": {"equity", "shareholders_equity", "stockholders_equity"},
        "share_count": {"share_count"},
    }
    specialized = ({
        "client_assets": {"client_assets"},
        "funded_accounts": {"funded_accounts"},
        "net_new_assets": {"net_new_assets"},
        "regulatory_capital": {"regulatory_capital", "net_capital"},
    } if theme == "digital_brokerage" else {
        "advisory_revenue": {"advisory_revenue"},
        "underwriting_revenue": {"underwriting_revenue"},
        "compensation_ratio": {"compensation_ratio"},
        "regulatory_capital": {"regulatory_capital", "net_capital"},
    })
    block = _status_block(rows, {**common, **specialized})
    essential = ["revenue", "net_income", "equity"]
    block["essential_complete"] = all(block["values"].get(name) is not None for name in essential)
    block["profile"] = theme or "financial_institution"
    block["rule"] = "Financial firms are evaluated on earnings, equity/capital and client or franchise metrics, not industrial FCF."
    block["funding_exposure"] = _status_block(rows, {
        "reported_short_term_financing": {"short_term_financing", "debt"},
        "broker_dealer_funding": {"broker_dealer_funding"},
        "pershing_clearing_funding": {"pershing_clearing_funding"},
        "cibc_convertible_funding": {"cibc_convertible_funding"},
        "regulatory_net_capital": {"regulatory_net_capital", "regulatory_capital", "net_capital"},
        "undrawn_credit_commitment": {"revolver_undrawn_commitment", "revolver_availability"},
    })
    return block


def demand_and_backlog(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ratios = []
    for row in available(rows, "book_to_bill"):
        span = str(row.get("source_span") or "")
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        basis = str(metadata.get("comparison_basis") or metadata.get("period_kind") or "").upper()
        if not basis:
            basis = "TTM" if re.search(r"\b(?:ttm|trailing twelve|last twelve)\b", span, re.I) else \
                "QUARTERLY" if re.search(r"\b(?:quarter|q[1-4])\b", span, re.I) else "UNSPECIFIED"
        ratios.append({**(_fact(row) or {}), "basis": basis})
    backlog_growth = growth_analysis(rows, "backlog_current")
    backlog = _fact(_latest(rows, {"backlog_current"}))
    conversion_amount = _fact(_latest(rows, {"backlog_conversion_12m_amount"}))
    conversion_pct = _fact(_latest(rows, {"backlog_conversion_12m_pct", "orders_conversion_12m_pct"}))
    quality = _status_block(rows, {
        "cancellation_rights": {"backlog_cancellation_rights"},
        "pricing_type": {"backlog_pricing_type"}, "delivery_period": {"backlog_delivery_period"},
        "customer_advances": {"customer_prepayments"},
        "concentration": {"backlog_concentration"}, "order_character": {"backlog_order_type"},
    })
    return {
        "status": "AVAILABLE" if backlog or ratios else "UNVERIFIED",
        "book_to_bill_quarterly": next((row for row in reversed(ratios) if row["basis"] == "QUARTERLY"), None),
        "book_to_bill_ttm": next((row for row in reversed(ratios) if row["basis"] == "TTM"), None),
        "book_to_bill_unlabeled": [row for row in ratios if row["basis"] == "UNSPECIFIED"][-3:],
        "backlog": backlog, "backlog_growth": backlog_growth,
        "backlog_to_revenue": _fact(_latest(rows, {"backlog_revenue_ratio"})),
        "conversion_within_12m_amount": conversion_amount,
        "conversion_within_12m_pct": conversion_pct,
        "bookings_trend": growth_analysis(rows, "orders_current"),
        "backlog_quality": quality,
    }


def segment_mix(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mix = []
    for row in available(rows):
        if str(row.get("scope")) not in {"segment", "end_market", "customer_group", "product"}:
            continue
        if str(row.get("metric")) not in {"revenue", "revenue_share", "customer_mix", "end_market"}:
            continue
        share = number(row.get("value")) if str(row.get("metric")) == "revenue_share" else \
            number((row.get("value") or {}).get("share_pct")) if isinstance(row.get("value"), dict) else None
        mix.append({"driver": row.get("entity") or row.get("value"), "share_pct": share,
                    "scope": row.get("scope"), "evidence_id": row.get("evidence_id"),
                    "source": row.get("source_document"), "period": row.get("period")})
    weighted = sorted((row for row in mix if row.get("share_pct") is not None),
                      key=lambda row: float(row["share_pct"]), reverse=True)
    return {
        "status": "AVAILABLE" if weighted else "UNVERIFIED",
        "revenue_mix": mix,
        "primary_driver": weighted[0] if weighted else None,
        "secondary_driver": weighted[1] if len(weighted) > 1 else None,
        "emerging_driver": weighted[-1] if len(weighted) > 2 else None,
        "rule": "Drivers require revenue/exposure weights; description keywords are insufficient.",
    }


def growth_bridge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _status_block(rows, {
        "organic_growth": {"organic_revenue_growth"},
        "acquisition_contribution": {"acquisition_revenue_contribution"},
        "volume": {"volume_growth", "volume_contribution"},
        "price_mix": {"price_mix", "pricing_contribution"},
        "current_one_offs": {"one_off_benefit", "tariff_refund"},
        "prior_period_one_offs": {"prior_period_charge", "restructuring_charge", "litigation_charge"},
    })


def business_model(classification: dict[str, Any]) -> str:
    text = " ".join(str(classification.get(key) or "") for key in (
        "industry", "primary_theme", "sector",
    )).casefold()
    if any(term in text for term in (
        "banking", "brokerage", "capital markets", "investment banking",
        "financials", "wealth platform",
    )):
        return "FINANCIAL_INSTITUTION"
    if any(term in text for term in (
        "advanced air mobility", "pre-commercial", "clinical biotechnology",
    )):
        return "PRECOMMERCIAL"
    return "OPERATING_COMPANY"


def cash_flow(rows: list[dict[str, Any]], *, business_model_name: str = "OPERATING_COMPANY"
              ) -> dict[str, Any]:
    if business_model_name == "FINANCIAL_INSTITUTION":
        return {
            "status": "NOT_APPLICABLE", "periods": {}, "working_capital": None,
            "earnings_conversion": "NOT_APPLICABLE",
            "reason": "CFO-minus-capex free cash flow is not a comparable primary metric for financial institutions.",
            "use_instead": ["net_income", "equity", "regulatory_capital", "client_assets"],
        }
    periods = {}
    for label, kind in (("quarter", "QUARTER"), ("ytd", "YTD_6M"), ("ttm", "ANNUAL")):
        cfo = [row for row in typed_series(rows, "operating_cash_flow") if row.get("period_kind") == kind]
        capex = [row for row in typed_series(rows, "capital_expenditures") if row.get("period_kind") == kind]
        fcf = [row for row in typed_series(rows, "free_cash_flow") if row.get("period_kind") == kind]
        common = set((row.get("period_start"), row.get("period_end")) for row in cfo)
        common &= set((row.get("period_start"), row.get("period_end")) for row in capex)
        common &= set((row.get("period_start"), row.get("period_end")) for row in fcf)
        common.discard((None, None))
        matched = max(common, key=lambda pair: str(pair[1] or "")) if common else None
        selected = [next((row for row in reversed(series)
                          if matched and (row.get("period_start"), row.get("period_end")) == matched),
                         None) for series in (cfo, capex, fcf)]
        aligned = all(selected)
        formula_verified = bool(aligned and abs(
            float(selected[0]["value"]) - abs(float(selected[1]["value"]))
            - float(selected[2]["value"])
        ) <= max(1_000_000.0, abs(float(selected[2]["value"])) * 0.01))
        periods[label] = {
            "cfo": selected[0] if aligned else cfo[-1] if cfo else None,
            "capex": selected[1] if aligned else capex[-1] if capex else None,
            "fcf": selected[2] if aligned else fcf[-1] if fcf else None,
            "formula_verified": formula_verified,
            "reconciliation_status": "DERIVED_VERIFIED" if formula_verified else
                                     "SOURCE_CONFLICT" if aligned else "PERIOD_MISMATCH",
        }
    working = _fact(_latest(rows, {"working_capital", "working_capital_change"}))
    status = "AVAILABLE" if any(value.get("formula_verified") for value in periods.values()) else "UNVERIFIED"
    return {"status": status, "periods": periods, "working_capital": working,
            "earnings_conversion": "UNVERIFIED" if not working else "REQUIRES_INTERPRETATION"}


def concentration(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _status_block(rows, {
        "largest_customers": {"customer_concentration", "largest_customer"},
        "platform_exposure": {"platform_concentration", "aircraft_platform"},
        "sole_source_status": {"sole_source_status"},
        "switching_cost": {"switching_cost"},
    })


def accounting_quality(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return _status_block(rows, {
        "tax_rate": {"effective_tax_rate"}, "gaap_vs_adjusted": {"adjusted_gaap_bridge"},
        "restructuring": {"restructuring_charge"},
        "acquisition_accounting": {"acquisition_accounting"},
        "capitalized_costs": {"capitalized_costs"}, "stock_compensation": {"stock_based_compensation"},
        "working_capital": {"working_capital", "working_capital_change"},
        "goodwill_intangibles": {"goodwill", "intangible_assets"},
        "impairments": {"impairment"},
    })


def valuation(rows: list[dict[str, Any]], quote: dict[str, Any] | None = None) -> dict[str, Any]:
    verified_rows = []
    for row in rows:
        metric = str(row.get("metric") or "")
        source = str(row.get("source_document") or "")
        metadata = row.get("metadata") or {}
        if metric == "enterprise_value" and source.startswith("derived:"):
            continue
        if metric == "fcf_yield" and not (
                str(metadata.get("comparison_basis") or metadata.get("period_kind") or "").upper()
                in {"TTM", "ANNUAL", "FY"}):
            continue
        verified_rows.append(row)
    block = _status_block(verified_rows, {
        "enterprise_value": {"enterprise_value"}, "ev_sales": {"ev_to_revenue", "price_to_sales"},
        "ev_ebitda_ttm": {"ev_to_ebitda"}, "forward_ev_ebitda": {"forward_ev_to_ebitda"},
        "fcf_yield": {"fcf_yield"}, "pe": {"price_to_earnings", "forward_pe"},
        "own_5y_range": {"historical_valuation_range"}, "peer_multiples": {"peer_valuation"},
    })
    quote = quote or {}
    revenue = typed_series(rows, "revenue")
    latest_revenue_end = revenue[-1]["period_end"] if revenue else None
    balance_dates = []
    for metric in ("cash", "debt"):
        dated = [str(row.get("period") or "") for row in available(rows, metric)
                 if (row.get("metadata") or {}).get("reconciliation_status") == "VERIFIED"]
        if dated:
            balance_dates.append(max(dated))
    latest_balance_end = min(balance_dates) if len(balance_dates) == 2 else latest_revenue_end
    post_period_capital_events = [row for row in available(rows, "post_period_capital_event")
                                  if (row.get("metadata") or {}).get(
                                      "reconciliation_status") == "VERIFIED"
                                  and latest_balance_end
                                  and str(row.get("period") or "") > latest_balance_end]
    capital_structure_stale = bool(post_period_capital_events)
    if capital_structure_stale:
        block["values"]["enterprise_value"] = None
    if block["values"].get("enterprise_value") is None:
        cash = [row for row in available(rows, "cash") if
                (row.get("metadata") or {}).get("reconciliation_status") == "VERIFIED"]
        debt = [row for row in available(rows, "debt") if
                (row.get("metadata") or {}).get("reconciliation_status") == "VERIFIED"]
        cash_row = _latest(cash, {"cash"})
        debt_row = _latest(debt, {"debt"})
        cash_end = str((cash_row or {}).get("period") or "")
        debt_end = str((debt_row or {}).get("period") or "")
        market_cap = number(quote.get("market_cap"))
        if (not capital_structure_stale and market_cap is not None and
                market_cap > 0 and cash_end and
                cash_end == debt_end and
                (not latest_revenue_end or cash_end >= latest_revenue_end)):
            cash_value = normalized_numeric(cash_row)
            debt_value = normalized_numeric(debt_row)
            if cash_value is not None and debt_value is not None:
                block["values"]["enterprise_value"] = {
                    "metric": "enterprise_value",
                    "value": market_cap + debt_value - cash_value,
                    "unit": "currency", "period": quote.get("market_as_of") or quote.get("as_of"),
                    "comparison_basis": "MARKET_CAP_PLUS_VERIFIED_NET_DEBT",
                    "source": "derived:verified_balance_sheet+market_cap",
                    "source_field": "market_cap+debt-cash",
                    "evidence_ids": [cash_row.get("evidence_id"), debt_row.get("evidence_id")],
                    "balance_sheet_period": cash_end,
                }
    if (not capital_structure_stale and block["values"].get("enterprise_value") is None
            and number(quote.get("enterprise_value")) is not None):
        block["values"]["enterprise_value"] = {
            "metric": "enterprise_value", "value": number(quote.get("enterprise_value")),
            "unit": "currency", "period": quote.get("market_as_of") or quote.get("as_of"),
            "comparison_basis": None, "source": quote.get("source") or "quote_provider",
            "source_field": "enterprise_value", "evidence_id": None,
        }
    if block["values"].get("pe") is None and number(quote.get("forward_pe")) is not None:
        block["values"]["pe"] = {
            "metric": "forward_pe", "value": number(quote.get("forward_pe")),
            "unit": "multiple", "period": quote.get("market_as_of") or quote.get("as_of"),
            "comparison_basis": "FORWARD", "source": quote.get("source") or "quote_provider",
            "source_field": "forward_pe", "evidence_id": None,
        }
    block["missing"] = [key for key, value in block["values"].items() if value is None]
    block["capital_structure_current_status"] = (
        "POST_PERIOD_EVENT_UNRECONCILED" if capital_structure_stale else "NO_KNOWN_LATER_EVENT"
    )
    block["post_period_capital_event_ids"] = [row.get("evidence_id")
                                               for row in post_period_capital_events]
    block["status"] = "AVAILABLE" if not block["missing"] else "PARTIAL" if any(
        value is not None for value in block["values"].values()) else "UNVERIFIED"
    block["upside_mechanism"] = "UNVERIFIED"
    block["minimum_for_deep_research"] = bool(
        block["values"].get("enterprise_value") and
        (block["values"].get("ev_ebitda_ttm") or block["values"].get("ev_sales"))
    )
    return block


def operating_leverage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    block = _status_block(rows, {
        "incremental_gross_margin": {"incremental_gross_margin"},
        "incremental_operating_margin": {"incremental_operating_margin"},
        "fixed_cost_leverage": {"fixed_cost_leverage"},
        "normalized_margin": {"normalized_margin"},
    })
    revenue_growth = growth_analysis(rows, "revenue").get("primary") or {}
    current_period = str(revenue_growth.get("period") or "")
    comparison_period = str(revenue_growth.get("comparison_period") or "")
    revenue_delta = None
    if (revenue_growth.get("current_value") is not None
            and revenue_growth.get("comparison_value") is not None):
        revenue_delta = float(revenue_growth["current_value"]) - float(
            revenue_growth["comparison_value"])

    def derived_incremental(metric: str, output_metric: str) -> dict[str, Any] | None:
        if not current_period or not comparison_period or revenue_delta in {None, 0}:
            return None
        observations = typed_series(rows, metric)
        current = next((row for row in reversed(observations)
                        if str(row.get("period_end") or "") == current_period), None)
        comparison = next((row for row in reversed(observations)
                           if str(row.get("period_end") or "") == comparison_period), None)
        if not current or not comparison or not _comparable(current, comparison):
            return None
        delta = float(current["value"]) - float(comparison["value"])
        return {
            "metric": output_metric,
            "value": round(delta / float(revenue_delta) * 100.0, 2),
            "unit": "percent",
            "period": current_period,
            "comparison_period": comparison_period,
            "comparison_basis": revenue_growth.get("comparison_basis"),
            "numerator_metric": metric,
            "current_value": current["value"],
            "comparison_value": comparison["value"],
            "revenue_current_value": revenue_growth.get("current_value"),
            "revenue_comparison_value": revenue_growth.get("comparison_value"),
            "source": current.get("source"),
            "comparison_source": comparison.get("source"),
            "evidence_ids": [value for value in (
                current.get("evidence_id"), comparison.get("evidence_id"),
                *(revenue_growth.get("evidence_ids") or []),
            ) if value],
            "derivation": f"delta_{metric}/delta_revenue",
        }

    if block["values"]["incremental_gross_margin"] is None:
        block["values"]["incremental_gross_margin"] = derived_incremental(
            "gross_profit", "incremental_gross_margin"
        )
    if block["values"]["incremental_operating_margin"] is None:
        block["values"]["incremental_operating_margin"] = derived_incremental(
            "operating_income", "incremental_operating_margin"
        )
    if block["values"]["fixed_cost_leverage"] is None:
        incremental_opex = derived_incremental("operating_expenses", "incremental_opex_ratio")
        if incremental_opex:
            comparison_revenue = number(incremental_opex.get("revenue_comparison_value"))
            comparison_opex = number(incremental_opex.get("comparison_value"))
            baseline_opex_margin = (
                round(comparison_opex / comparison_revenue * 100.0, 2)
                if comparison_revenue not in {None, 0} and comparison_opex is not None else None
            )
            block["values"]["fixed_cost_leverage"] = {
                **incremental_opex,
                "metric": "fixed_cost_leverage",
                "baseline_opex_margin_pct": baseline_opex_margin,
                "interpretation": (
                    "POSITIVE" if baseline_opex_margin is not None
                    and float(incremental_opex["value"]) < baseline_opex_margin
                    else "NEGATIVE" if baseline_opex_margin is not None else "UNVERIFIED"
                ),
            }

    if block["values"]["normalized_margin"] is None:
        margins = [row for row in typed_series(rows, "operating_margin")
                   if row.get("period_kind") in {"QUARTER", "ANNUAL"}]
        latest_kind = margins[-1].get("period_kind") if margins else None
        comparable = [row for row in margins if row.get("period_kind") == latest_kind][-4:]
        if len(comparable) >= 3:
            ordered = sorted(float(row["value"]) for row in comparable)
            count = len(ordered)
            median = ordered[count // 2] if count % 2 else (
                ordered[count // 2 - 1] + ordered[count // 2]
            ) / 2
            block["values"]["normalized_margin"] = {
                "metric": "normalized_operating_margin",
                "value": round(median, 2), "unit": comparable[-1].get("unit"),
                "period": comparable[-1].get("period_end"),
                "comparison_basis": f"MEDIAN_LAST_{count}_COMPARABLE_PERIODS",
                "source": comparable[-1].get("source"),
                "evidence_ids": [row.get("evidence_id") for row in comparable
                                 if row.get("evidence_id")],
                "derivation": "median_reported_operating_margin",
            }
    block["missing"] = [key for key, value in block["values"].items() if value is None]
    block["status"] = "AVAILABLE" if not block["missing"] else "PARTIAL" if any(
        value is not None for value in block["values"].values()
    ) else "UNVERIFIED"
    block["rule"] = "Only period-comparable revenue and profit observations may be combined."
    return block


def causal_chain(rows: list[dict[str, Any]], *,
                 business_model_name: str = "OPERATING_COMPANY") -> dict[str, Any]:
    steps = ([
        ("activity_to_client_assets", {"client_assets", "funded_accounts", "net_new_assets"}),
        ("client_activity_to_revenue", {"revenue", "net_revenue", "commission_income",
                                        "interest_income", "advisory_revenue", "underwriting_revenue"}),
        ("revenue_to_earnings", {"net_income", "compensation_ratio", "operating_margin"}),
        ("earnings_to_capital", {"equity", "shareholders_equity", "regulatory_capital", "net_capital"}),
    ] if business_model_name == "FINANCIAL_INSTITUTION" else [
        ("macro_theme_to_customer_budget", {"customer_budget", "industry_demand"}),
        ("customer_budget_to_product", {"customer_validation", "platform_exposure", "end_market"}),
        ("product_to_orders", {"orders_current", "orders_growth", "contract"}),
        ("orders_to_backlog", {"backlog_current", "book_to_bill"}),
        ("backlog_to_revenue", {"backlog_conversion_12m_amount", "backlog_conversion_12m_pct"}),
        ("revenue_to_gross_margin", {"gross_margin", "margin"}),
        ("gross_margin_to_ebitda", {"ebitda", "operating_margin"}),
        ("ebitda_to_fcf", {"free_cash_flow", "operating_cash_flow", "capital_expenditures"}),
    ])
    links = []
    for name, metrics in steps:
        matches = [row for row in available(rows) if str(row.get("metric")) in metrics]
        primary = [row for row in matches if str(row.get("source_tier")) in PRIMARY_TIERS]
        status = "VERIFIED" if primary else "PLAUSIBLE" if matches else "UNVERIFIED"
        links.append({"link": name, "status": status,
                      "evidence_ids": [row.get("evidence_id") for row in primary[:4]
                                       if row.get("evidence_id")]})
    unverified = sum(row["status"] == "UNVERIFIED" for row in links)
    return {"links": links, "confidence": "LOW" if unverified >= 4 else
            "MEDIUM" if unverified else "HIGH", "unverified_links": unverified}


def what_changed(rows: list[dict[str, Any]], *, now: datetime) -> dict[str, Any]:
    cutoff = now.timestamp() - 730 * 86400
    metrics = {"new_product", "new_program", "new_customer", "contract", "capacity",
               "acquisition", "margin", "gross_margin", "operating_margin",
               "regulatory_change", "competitor_exit", "backlog_growth", "orders_growth"}
    changes = []
    for row in available(rows):
        stamp = parse_time(row.get("source_timestamp"))
        if str(row.get("metric")) not in metrics or not stamp or stamp.timestamp() < cutoff:
            continue
        changes.append({**(_fact(row) or {}), "kind": row.get("metric"),
                        "materiality_vs_revenue": (row.get("metadata") or {}).get(
                            "materiality_vs_revenue") if isinstance(row.get("metadata"), dict) else None})
    return {"status": "AVAILABLE" if changes else "UNVERIFIED", "changes": changes[:20],
            "lookback_months": 24}


def catalyst_calendar(rows: list[dict[str, Any]]) -> dict[str, Any]:
    catalysts = []
    for row in available(rows):
        if str(row.get("metric")) not in {
            "next_earnings", "guidance", "contract_decision", "production_ramp",
            "investor_conference", "debt_refinancing", "regulatory_milestone", "capacity",
        }:
            continue
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        catalysts.append({
            "catalyst": row.get("metric"), "expected_date": metadata.get("expected_date") or row.get("period"),
            "metric_to_watch": metadata.get("metric_to_watch"),
            "bullish_confirmation": metadata.get("bullish_confirmation"),
            "thesis_warning": metadata.get("thesis_warning"),
            "evidence_id": row.get("evidence_id"),
        })
    complete = [row for row in catalysts if all(row.get(key) for key in (
        "expected_date", "metric_to_watch", "bullish_confirmation", "thesis_warning"
    ))]
    return {"status": "AVAILABLE" if complete else "INCOMPLETE", "items": catalysts[:12],
            "complete_items": len(complete)}


def falsification_conditions(demand: dict[str, Any], cash: dict[str, Any],
                             bridge: dict[str, Any], *,
                             business_model_name: str = "OPERATING_COMPANY"
                             ) -> list[dict[str, Any]]:
    if business_model_name == "FINANCIAL_INSTITUTION":
        return [
            {"condition": "client or transaction growth reverses",
             "observable": "funded accounts, client assets, net new assets and activity"},
            {"condition": "revenue growth does not translate into earnings",
             "observable": "net revenue, compensation ratio and net income"},
            {"condition": "capital position weakens",
             "observable": "equity, regulatory capital and share-count growth"},
        ]
    if business_model_name == "PRECOMMERCIAL":
        return [
            {"condition": "the next technical or regulatory milestone is missed",
             "observable": "dated milestone status and revised timeline"},
            {"condition": "funding runway no longer reaches the next milestone",
             "observable": "cash, annualized burn, committed capex and financing sources"},
            {"condition": "dilution exceeds the validated commercialization progress",
             "observable": "share-count growth, ATM usage and funded customer commitments"},
        ]
    output = []
    if demand.get("book_to_bill_quarterly") or demand.get("book_to_bill_ttm"):
        output.append({"condition": "book-to-bill persistently below 1.0",
                       "observable": "quarterly and TTM book-to-bill"})
    if demand.get("backlog"):
        output.append({"condition": "backlog contracts materially",
                       "observable": "reported backlog YoY/QoQ"})
    output.append({"condition": "organic growth stalls or reverses",
                   "observable": "reported organic revenue growth"})
    output.append({"condition": "normalized margins reverse",
                   "observable": "gross and operating margin excluding one-offs"})
    output.append({"condition": "free cash flow fails to follow earnings",
                   "observable": "CFO minus capex for YTD and TTM"})
    return output[:5]


def scenarios(rows: list[dict[str, Any]], *, business_model_name: str = "OPERATING_COMPANY"
              ) -> dict[str, Any]:
    required = (
        {"revenue", "net_income", "equity", "share_count"}
        if business_model_name == "FINANCIAL_INSTITUTION" else
        {"cash", "share_count", "capital_expenditures", "commercialization_stage"}
        if business_model_name == "PRECOMMERCIAL" else
        {"revenue", "gross_margin", "operating_margin", "ebitda", "free_cash_flow"}
    )
    present = {str(row.get("metric")) for row in available(rows)}
    if "net_revenue" in present:
        present.add("revenue")
    if "shareholders_equity" in present:
        present.add("equity")
    missing = sorted(required - present)
    return {
        "status": "READY_FOR_AGENT" if not missing else "INSUFFICIENT_DATA",
        "required_metrics": sorted(required), "missing": missing,
        "bull": None, "base": None, "bear": None,
        "rule": "Scenarios require operating assumptions; price targets are not invented here.",
    }


def build_dossier(conn: Any, ticker: str, rows: list[dict[str, Any]], quote: dict[str, Any],
                   classification: dict[str, Any], universe: dict[str, Any], *, now: datetime,
                  change: dict[str, Any], financing: dict[str, Any],
                  playbook_name: str | None = None) -> dict[str, Any]:
    expectation_base = expectations_packet(conn, ticker, rows, quote, as_of=now)
    expectations = score_expectations_gap(expectation_base, float(change.get("score") or 0))
    model = business_model(classification)
    financial_profile = financial_institution_profile(rows, classification) \
        if model == "FINANCIAL_INSTITUTION" else None
    demand = demand_and_backlog(rows)
    bridge = growth_bridge(rows)
    cash = cash_flow(rows, business_model_name=model)
    chain = causal_chain(rows, business_model_name=model)
    quality = evidence_quality(rows, causal_chain=chain, expectations=expectations)
    valuation_block = valuation(rows, quote)
    catalysts = catalyst_calendar(rows)
    mix = segment_mix(rows)
    invalidation = falsification_conditions(
        demand, cash, bridge, business_model_name=model
    )
    sections = {
        "business_description": {
            "status": "AVAILABLE" if universe.get("company_name") else "UNVERIFIED",
            "company": universe.get("company_name"),
            "industry": classification.get("industry"),
        },
        "business_model": model,
        "financial_institution_profile": financial_profile,
        "revenue_mix": mix,
        "what_changed": what_changed(rows, now=now),
        "growth": {
            "revenue": (change.get("features") or {}).get("revenue") or
                       growth_analysis(rows, "revenue"),
            "organic_vs_acquired": bridge,
        },
        "margin_trend": _status_block(rows, {
            "gross_margin": {"gross_margin"}, "operating_margin": {"operating_margin"},
            "ebitda_margin": {"ebitda_margin"},
        }),
        "demand_and_backlog": demand,
        "cash_flow": cash,
        "capital_structure": capital_structure(rows, business_model_name=model),
        "customer_platform_concentration": concentration(rows),
        "competitive_advantage": _status_block(rows, {
            "switching_cost": {"switching_cost"}, "sole_source": {"sole_source_status"},
            "competitive_advantage": {"competitive_advantage"},
        }),
        "tam": _fact(_latest(rows, {"tam_accessible", "tam"})),
        "causal_thesis": chain,
        "current_expectations": expectations,
        "valuation_and_peers": valuation_block,
        "priced_in": {"status": "UNRATED" if expectations.get("score") is None else "RATED",
                      "expectations_gap_score": expectations.get("score")},
        "catalysts": catalysts,
        "thesis_invalidation": invalidation,
        "operating_scenarios": scenarios(rows, business_model_name=model),
        "next_research_milestone": None,
        "accounting_quality": accounting_quality(rows),
        "operating_leverage": operating_leverage(rows),
        "business_maturity": business_maturity(rows, change),
        "evidence_quality": quality,
        "financing_snapshot": financing,
    }
    required_gaps: list[dict[str, Any]] = []
    playbook = str(playbook_name or "GENERAL_OPERATING_COMPANY")
    metrics_present = {str(row.get("metric")) for row in available(rows)}
    backlog_playbooks = {
        "ENVIRONMENTAL_INDUSTRIAL", "SOLAR_EQUIPMENT", "INDUSTRIAL", "DEFENSE",
        "SPACE", "COMMERCIAL_AEROSPACE", "SEMICONDUCTOR",
    }
    concentration_playbooks = {
        "COMMERCIAL_AEROSPACE", "DEFENSE", "SPACE", "SEMICONDUCTOR", "SAAS_SECURITY",
    }
    mix_playbooks = {
        "DIGITAL_BROKERAGE", "CAPITAL_MARKETS", "COMMERCIAL_AEROSPACE", "DEFENSE",
        "SPECIALTY_CHEMICALS", "ENVIRONMENTAL_INDUSTRIAL",
    }
    bridge_required = model == "OPERATING_COMPANY" and (
        playbook in {"SPECIALTY_CHEMICALS", "ENVIRONMENTAL_INDUSTRIAL"}
        or "acquisition" in metrics_present
        or "acquisition_revenue_contribution" in metrics_present
    )
    if financial_profile is not None:
        capital_complete = financial_profile.get("essential_complete")
    elif model == "PRECOMMERCIAL":
        latest_financing = financing.get("latest") or {}
        capital_complete = latest_financing.get("cash") is not None \
            and latest_financing.get("share_count") is not None
    else:
        capital_complete = (sections["capital_structure"]).get("full_review_complete")
    field_map = {
        "revenue_mix": (playbook in mix_playbooks, mix.get("status") == "AVAILABLE"),
        "organic_acquisition_bridge": (bridge_required, bridge.get("status") == "AVAILABLE"),
        "backlog_quality": (
            playbook in backlog_playbooks,
            (demand.get("backlog_quality") or {}).get("status") == "AVAILABLE",
        ),
        "cash_flow_periods": (
            model == "OPERATING_COMPANY",
            cash.get("status") in {"AVAILABLE", "NOT_APPLICABLE"},
        ),
        "capital_structure_review": (True, bool(capital_complete)),
        "customer_platform_concentration": (
            playbook in concentration_playbooks,
            sections["customer_platform_concentration"].get("status") == "AVAILABLE",
        ),
        "valuation": (True, bool(valuation_block.get("minimum_for_deep_research"))),
        "expectations_evidence": (True, expectations.get("status") == "AVAILABLE"),
        "catalyst_calendar": (True, catalysts.get("status") == "AVAILABLE"),
        "operating_scenarios": (
            True, sections["operating_scenarios"].get("status") == "READY_FOR_AGENT"
        ),
    }
    not_applicable = []
    for field, (applicable, complete) in field_map.items():
        if not applicable:
            not_applicable.append(field)
        elif not complete:
            required_gaps.append({
                "field": field, "gap_class": "WEB_RESEARCH_REQUIRED",
                "required_for_capital": False,
                "required_for_deep_research_signal": True,
                "reason": f"Emerging research dossier section {field} is incomplete",
            })
    sections["required_output_contract"] = {
        "version": "2.1", "sections": 20,
        "status": "COMPLETE" if not required_gaps else "INCOMPLETE",
        "missing": [row["field"] for row in required_gaps],
        "not_applicable": not_applicable,
        "material_number_contract": "period + units + comparison basis + source",
    }
    sections["next_research_milestone"] = (
        {
            "field": required_gaps[0]["field"],
            "action": required_gaps[0]["reason"],
            "completion_test": "verified primary-source evidence closes this dossier field",
        } if required_gaps else {
            "field": "semantic_validation",
            "action": "agent reviews causal thesis, scenarios and falsification criteria",
            "completion_test": "grounded analyst output passes the promotion clamp",
        }
    )
    sections["promotion_ready"] = not required_gaps and len(invalidation) >= 3
    sections["gap_audit"] = required_gaps
    return sections
