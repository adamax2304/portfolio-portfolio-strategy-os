"""Opportunity engine (ТЗ §7.2, §18 opportunity_score).

Mid-term ideas (1-6 months) in the SAME capital as core (different time horizon,
§2). Combines technicals (dip / overreaction / support) with the free whale layer
(13F + Form 4 institutional_accumulation, §12) and sector-weight context.

Pure functions over already-fetched quotes + whale signals — no network here.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any

from services import scoring


_POSITIVE_OWNERSHIP_DIRECTIONS = {"new_position", "increased", "buy"}
_NEGATIVE_OWNERSHIP_DIRECTIONS = {"reduced", "exited", "sell"}
_NEGATIVE_EVENT_TYPES = {
    "dilution", "lawsuit", "downgrade", "bankruptcy", "recall",
    "clinical_trial_setback", "insider_sell", "investigation",
}


def _news_catalyst(cfg, reviews: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, bool]:
    """Pick one material reviewed catalyst; return (review, is_positive)."""
    settings = getattr(cfg, "strategy", {}).get(
        "strategic_universe", {}
    ).get("news_catalyst", {})
    if not settings.get("enabled", True):
        return None, False
    allowed_tiers = {str(value) for value in settings.get(
        "allowed_source_tiers", ["official", "trusted"]
    )}
    strengths = {str(value) for value in settings.get(
        "allowed_event_strengths", ["medium", "high"]
    )}
    qualities = {str(value) for value in settings.get(
        "allowed_catalyst_qualities", ["medium", "strong"]
    )}
    priced_in = {str(value) for value in settings.get(
        "reject_if_already_priced_in", ["likely"]
    )}
    material: list[tuple[int, dict[str, Any], bool]] = []
    for review in reviews:
        sentiment = str(review.get("sentiment") or "unknown").lower()
        event_type = str(review.get("event_type") or "unknown").lower()
        negative = sentiment == "negative" or event_type in _NEGATIVE_EVENT_TYPES
        if negative:
            material.append((100, review, False))
            continue
        positive = (
            str(review.get("source_tier") or "") in allowed_tiers
            and str(review.get("event_strength") or "") in strengths
            and str(review.get("catalyst_quality") or "") in qualities
            and str(review.get("already_priced_in") or "unknown") not in priced_in
            and (sentiment == "positive"
                 if settings.get("require_positive_sentiment", True)
                 else sentiment in {"positive", "mixed", "neutral"})
        )
        if positive:
            priority = (20 if review.get("event_strength") == "high" else 10)
            priority += 5 if review.get("catalyst_quality") == "strong" else 0
            material.append((priority, review, True))
    if not material:
        return None, False
    _, best, positive = max(material, key=lambda item: item[0])
    return best, positive


def _event_dict(event: Any) -> dict[str, Any]:
    if isinstance(event, dict):
        return dict(event)
    if hasattr(event, "as_dict"):
        return dict(event.as_dict())
    return {
        "actor": getattr(event, "actor", None),
        "direction": getattr(event, "direction", None),
        "filed_at": getattr(event, "filed_at", None),
        "accession": getattr(event, "accession", None),
        "delta_pct": getattr(event, "delta_pct", None),
        "source": getattr(event, "source", None),
    }


def _sec_archive_url(accession: Any) -> str | None:
    value = str(accession or "").strip()
    digits = value.replace("-", "")
    if len(digits) < 18 or not digits.isdigit():
        return None
    return f"https://www.sec.gov/Archives/edgar/data/{int(digits[:10])}/{digits}/"


def _ownership_evidence(event: Any) -> dict[str, Any]:
    row = _event_dict(event)
    source = str(row.get("source") or "sec_13f").lower()
    return {
        "source": "SEC Form 4" if source == "sec_form4" else "SEC 13F",
        "actor": row.get("actor") or "Unknown filer",
        "direction": str(row.get("direction") or "unknown"),
        "filed_at": row.get("filed_at"),
        "delta_pct": row.get("delta_pct"),
        "url": _sec_archive_url(row.get("accession")),
    }


def _ownership_timing_signal(event: Any, *, today: date | None = None) -> bool:
    """Only timely Form 4 activity may help entry timing.

    A 13F is reported with a long disclosure delay.  It remains useful
    ownership context, but cannot turn an August price into a May catalyst.
    """
    row = _event_dict(event)
    source = str(row.get("source") or "").lower()
    if source != "sec_form4":
        return False
    if row.get("timing_signal_eligible") is not True:
        return False
    if str(row.get("transaction_context") or "").upper() != "OPEN_MARKET":
        return False
    raw = row.get("filed_at")
    try:
        filed = datetime.fromisoformat(str(raw).replace("Z", "+00:00")).date()
    except (TypeError, ValueError):
        return False
    return 0 <= ((today or date.today()) - filed).days <= 45


def build_opportunity_features(
    quote: Any,
    sector_status: str,
    institutional: bool,
    thresholds: dict[str, Any],
    *,
    thesis_sector: bool = True,
    news_catalyst: dict[str, Any] | None = None,
    news_positive: bool = False,
) -> dict[str, bool]:
    rsi = _get(quote, "rsi")
    dd = _get(quote, "drawdown_pct")
    price = _get(quote, "price")
    ma200 = _get(quote, "ma200")
    rsi_os = float(thresholds.get("rsi_oversold", 30))
    near_high = float(thresholds.get("near_high_pct", -5))

    quality_dip = dd is not None and -25.0 <= dd <= -7.0 and rsi is not None and 30 <= rsi <= 55
    overreaction = dd is not None and dd <= -15.0 and rsi is not None and rsi <= rsi_os
    support = price is not None and ma200 is not None and price >= ma200
    crowded = sector_status == "overweight"
    val_extreme = (rsi is not None and rsi > 75) or (dd is not None and dd >= near_high)

    return {
        "quality_dip": bool(quality_dip),
        "post_earnings_overreaction": bool(overreaction),
        "institutional_accumulation": bool(institutional),
        "positive_news_catalyst": bool(news_catalyst and news_positive),
        "negative_news_catalyst": bool(news_catalyst and not news_positive),
        "strong_sector_thesis": bool(thesis_sector),
        "technical_support": bool(support),
        "sector_crowded": bool(crowded),
        "valuation_extreme": bool(val_extreme),
    }


def find_opportunities(
    cfg,
    sector_status_by_sector: dict[str, str],
    quotes: dict[str, Any],
    whale_by_ticker: dict[str, list] | None = None,
    insider_by_ticker: dict[str, list] | None = None,
    news_reviews: list[dict[str, Any]] | None = None,
    allowed_tickers: set[str] | None = None,
    sector_by_ticker: dict[str, str] | None = None,
    expectation_by_ticker: dict[str, dict[str, Any]] | None = None,
    narrative_by_ticker: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    whale_by_ticker = whale_by_ticker or {}
    insider_by_ticker = insider_by_ticker or {}
    sector_by_ticker = sector_by_ticker or {}
    expectation_by_ticker = expectation_by_ticker or {}
    narrative_by_ticker = narrative_by_ticker or {}
    v2_settings = getattr(cfg, "opportunity_v2_cfg", None)
    if not isinstance(v2_settings, dict):
        v2_settings = getattr(cfg, "strategy", {}).get("opportunity_v2")
    v2_enabled = bool(isinstance(v2_settings, dict) and v2_settings.get("enabled", False))
    allowed = {str(value).upper() for value in allowed_tickers} if allowed_tickers is not None else None
    news_by_ticker: dict[str, list[dict[str, Any]]] = {}
    for review in news_reviews or []:
        news_by_ticker.setdefault(str(review.get("ticker") or "").upper(), []).append(review)
    opp_cfg = cfg.scoring.get("opportunity_score", {})
    weights = opp_cfg.get("weights", {})
    threshold = float(opp_cfg.get("include_in_report_if", 4))
    targets = cfg.target_allocations

    out: list[dict[str, Any]] = []
    for ticker, q in quotes.items():
        ticker = str(ticker).upper()
        if allowed is not None and ticker not in allowed:
            continue
        if q is None or not getattr(q, "ok", False):
            continue
        sector = sector_by_ticker.get(ticker) or cfg.sector_of(ticker)
        if sector == "quantum_speculative":       # spec sleeve, not opportunity
            continue
        status = sector_status_by_sector.get(sector or "", "underweight")
        whale_events = whale_by_ticker.get(ticker, [])
        insider_events = insider_by_ticker.get(ticker, [])
        positive_whales = [event for event in whale_events
                           if str(_event_dict(event).get("direction") or "").lower()
                           in _POSITIVE_OWNERSHIP_DIRECTIONS]
        positive_insiders = [event for event in insider_events
                             if str(_event_dict(event).get("direction") or "").lower()
                             in _POSITIVE_OWNERSHIP_DIRECTIONS]
        negative_ownership = [event for event in [*whale_events, *insider_events]
                              if str(_event_dict(event).get("direction") or "").lower()
                              in _NEGATIVE_OWNERSHIP_DIRECTIONS]
        # Timely Form 4 can support a near-term thesis. Delayed 13F is shown
        # as ownership context only and has zero timing weight.
        institutional = any(
            _ownership_timing_signal(event) for event in [*positive_whales, *positive_insiders]
        ) and _get(q, "rsi") is not None and _get(q, "ma20") is not None
        ownership_context = bool(positive_whales or positive_insiders)
        catalyst, catalyst_positive = _news_catalyst(cfg, news_by_ticker.get(ticker, []))
        feats = build_opportunity_features(
            q, status, institutional, cfg.technical_thresholds,
            thesis_sector=(sector in targets),
            news_catalyst=catalyst, news_positive=catalyst_positive,
        )
        total = scoring.score(feats, weights)
        expectation = expectation_by_ticker.get(ticker) or {}
        narrative_context = narrative_by_ticker.get(ticker) or {}
        narrative_candidate = bool(narrative_context)
        expectation_decision = str(expectation.get("decision") or "IGNORE")
        expectation_candidate = expectation_decision in {
            "RESEARCH_NOW", "WATCH", "RISK_REVIEW",
        }
        if (not scoring.include_in_report(total, threshold)
                and not expectation_candidate and not narrative_candidate):
            continue
        opportunity_quality = expectation.get("opportunity_quality") if v2_enabled else None
        if opportunity_quality is None and v2_enabled:
            # A legacy quality dip can still enter the research funnel, but
            # missing revision data must not be relabelled as expectation alpha.
            opportunity_quality = min(69.0, max(35.0, total * 10.0))
        legacy_type = _classify(feats)
        subtype = str(expectation.get("subtype") or legacy_type).upper()
        narrative_only = bool(
            narrative_candidate and not expectation_candidate
            and not scoring.include_in_report(total, threshold)
        )
        if narrative_only:
            # A narrative is a high-recall research lead, not confirmation of
            # a catalyst or company quality. Existing evidence/capital gates
            # still keep this research-only.
            subtype = "SPECIAL_SITUATION"
        if v2_enabled:
            if subtype == "POST_EARNINGS_OVERREACTION":
                subtype = "POST_EVENT"
            elif subtype == "NEWS_CATALYST":
                subtype = "CATALYST"
            elif subtype not in {
                "RERATING", "QUALITY_DIP", "TURNAROUND", "CATALYST",
                "SPECIAL_SITUATION", "POST_EVENT",
            }:
                subtype = "QUALITY_DIP"
        out.append({
            "ticker": ticker,
            "sector": sector,
            "score": float(opportunity_quality if v2_enabled else total),
            "legacy_score": total,
            "type": subtype.lower() if v2_enabled else legacy_type,
            "subtype": subtype,
            "opportunity_quality": (
                float(opportunity_quality) if opportunity_quality is not None else None
            ),
            "current_entry_timing": expectation.get("current_entry_timing"),
            "timing_decision": expectation.get("timing_decision"),
            "timing_confidence": expectation.get("timing_confidence"),
            "expectation_change": expectation,
            "business_change": expectation.get("business_change") or {},
            "discovery_priority": expectation.get("discovery_priority"),
            "discovery_stage": expectation.get("discovery_stage"),
            "expectation_decision": expectation_decision,
            "expectation_fingerprint": expectation.get("fingerprint"),
            "expectation_feed_status": (
                expectation.get("data_quality", {}).get("analyst_revision_feed")
                if expectation else "UNAVAILABLE"
            ),
            "discovery_source": (
                expectation.get("discovery_source") or
                ("NARRATIVE_ACCELERATION" if narrative_candidate else None)
            ),
            "narrative_context": narrative_context,
            "narrative_only_research_hint": narrative_only,
            "price": _get(q, "price"),
            "drawdown_pct": _get(q, "drawdown_pct"),
            "rsi": _get(q, "rsi"),
            "institutional": institutional,
            "ownership_context": ownership_context,
            "timing_ownership_confirmation": institutional,
            "ma20": _get(q, "ma20"),
            "ma50": _get(q, "ma50"),
            "ma200": _get(q, "ma200"),
            "valuation": _get(q, "valuation"),
            "forward_pe": _get(q, "forward_pe"),
            "technical_support": feats["technical_support"],
            "news_triggered": feats["positive_news_catalyst"],
            "news_reviewed": catalyst is not None,
            "news_review_approved": catalyst_positive,
            "news_catalyst": ({
                key: catalyst.get(key) for key in (
                    "headline", "source", "source_tier", "url", "published_at",
                    "event_type", "event_strength", "catalyst_quality",
                    "already_priced_in", "summary", "red_flags",
                ) if catalyst.get(key) is not None
            } if catalyst else None),
            "whale_actors": [str(_event_dict(event).get("actor") or "")
                             for event in positive_whales],
            "insider_buys": len(positive_insiders),
            "institutional_evidence": [_ownership_evidence(event)
                                         for event in [*positive_whales, *positive_insiders]],
            "ownership_red_flags": [_ownership_evidence(event)
                                      for event in negative_ownership],
            "reason": (
                ", ".join(expectation.get("reasons") or [])
                or ("Narrative acceleration research hint; fundamental validation required"
                    if narrative_candidate else _reason(feats, q))
            ),
        })
    out.sort(key=lambda c: -c["score"])
    limit = max(int(getattr(cfg, "strategy", {}).get("strategic_universe", {}).get(
        "opportunity_deep_review_limit", 18
    )), 1)
    return out[:limit]


def _classify(feats: dict[str, bool]) -> str:
    if feats["post_earnings_overreaction"]:
        return "post_earnings_overreaction"
    if feats["quality_dip"]:
        return "quality_dip"
    if feats["positive_news_catalyst"]:
        return "news_catalyst"
    if feats["institutional_accumulation"]:
        return "institutional_accumulation"
    return "macro_theme_strengthening"


def _reason(feats: dict[str, bool], q: Any) -> str:
    bits = [k for k, v in feats.items() if v and k not in ("strong_sector_thesis",)]
    dd = _get(q, "drawdown_pct")
    rsi = _get(q, "rsi")
    ctx = []
    if dd is not None:
        ctx.append(f"{dd:.1f}% off high")
    if rsi is not None:
        ctx.append(f"RSI {rsi:.0f}")
    return ", ".join(bits) + (f" ({'; '.join(ctx)})" if ctx else "")


def _get(quote: Any, attr: str) -> Any:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get(attr)
    return getattr(quote, attr, None)
