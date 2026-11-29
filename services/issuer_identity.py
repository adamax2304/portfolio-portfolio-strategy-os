"""Canonical issuer/security identity and cross-listing resolution.

Business facts belong to an issuer.  Quotes, timing and execution symbols
belong to a security.  This module contains no investment scoring or trade
execution behavior.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import yaml

from app.config import DATA_DIR
from services import db


REGISTRY_PATH = DATA_DIR / "issuer_identity_registry.yaml"
US_EXCHANGES = {"NYSE", "NASDAQ", "NYSE_AMERICAN", "NYSE_ARCA", "OTC"}
IDENTITY_VERSION = "issuer_identity_v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _security_id(issuer_id: str, exchange: str, ticker: str) -> str:
    return f"SECURITY:{issuer_id}:{exchange}:{ticker.upper()}"


def _listing_type(row: dict[str, Any]) -> str:
    security_type = str(row.get("security_type") or "equity").upper()
    if security_type in {"ETF", "FUND"}:
        return "FUND"
    metadata = row.get("metadata") or {}
    name = str(row.get("company_name") or "").casefold()
    if metadata.get("is_adr_possible") or "depositary" in name or " ads" in name:
        return "ADR_UNVERIFIED"
    return "ORDINARY"


def _load_registry(path: Path = REGISTRY_PATH) -> dict[str, Any]:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError:
        return {"version": None, "issuers": []}
    return payload if isinstance(payload, dict) else {"version": None, "issuers": []}


def _sync_global_universe(conn: Any) -> int:
    count = 0
    pending = []
    for raw in conn.execute(
        """SELECT g.* FROM global_discovery_universe g
           LEFT JOIN security_master s
             ON s.ticker=g.ticker AND s.exchange=COALESCE(g.exchange,'UNKNOWN')
           WHERE g.issuer_id IS NOT NULL AND g.issuer_id!=''
             AND (s.security_id IS NULL OR s.issuer_id!=g.issuer_id)
           ORDER BY g.ticker,g.exchange"""
    ).fetchall():
        row = dict(raw)
        try:
            row["metadata"] = json.loads(row.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            row["metadata"] = {}
        pending.append(row)
    for row in pending:
        issuer_id = str(row.get("issuer_id") or "").strip()
        if not issuer_id:
            continue
        metadata = row.get("metadata") or {}
        security_type = str(row.get("security_type") or "equity").casefold()
        verified = bool(str(row.get("cik") or "").strip()) or (
            security_type in {"etf", "fund"}
            and bool(str(row.get("company_name") or "").strip())
            and bool(str(row.get("exchange") or "").strip())
        )
        db.upsert_issuer(conn, {
            "issuer_id": issuer_id,
            "legal_name": str(row.get("company_name") or issuer_id),
            "common_name": str(row.get("company_name") or issuer_id),
            "country": row.get("country"), "domicile": row.get("country"),
            "cik": row.get("cik"), "identity_confidence": "MEDIUM" if verified else "LOW",
            "status": "VERIFIED" if verified else "UNRESOLVED",
            "source_url": None, "source_tier": "TIER_2",
            "metadata": {"source": row.get("source"), "legacy_universe": True},
        })
        exchange = str(row.get("exchange") or "UNKNOWN")
        ticker = str(row.get("ticker") or "").upper()
        db.upsert_security(conn, {
            "security_id": _security_id(issuer_id, exchange, ticker),
            "ticker": ticker, "exchange": exchange, "country": row.get("country"),
            "currency": "USD" if exchange in US_EXCHANGES else None,
            "security_type": row.get("security_type") or "equity",
            "listing_type": _listing_type(row), "issuer_id": issuer_id,
            "primary_listing": exchange not in {"OTC"},
            "user_accessible": exchange in US_EXCHANGES,
            "data_quality_score": 70 if exchange in US_EXCHANGES else 40,
            "identity_confidence": "MEDIUM" if verified else "LOW",
            "status": "VERIFIED" if verified else "UNRESOLVED",
            "source_tier": "TIER_2", "metadata": metadata,
        })
        count += 1
    return count


def _apply_registry(conn: Any, payload: dict[str, Any]) -> int:
    from services import opportunity_evidence

    now = _now()
    count = 0
    version = str(payload.get("version") or "unknown")
    for issuer in payload.get("issuers") or []:
        if not isinstance(issuer, dict) or not issuer.get("issuer_id"):
            continue
        issuer_id = str(issuer["issuer_id"])
        source_url = issuer.get("classification_source_url")
        db.upsert_issuer(conn, {
            **issuer, "issuer_id": issuer_id,
            "identity_confidence": issuer.get("identity_confidence", "HIGH"),
            "status": "VERIFIED", "source_url": source_url,
            "source_tier": "TIER_1",
            "metadata": {
                "registry_version": version,
                "business_description": issuer.get("business_description"),
                "classification_source_url": source_url,
            },
            "updated_at": now,
        })
        if issuer.get("official_ir_domain"):
            db.upsert_opportunity_issuer_source(conn, {
                "issuer_id": issuer_id, "company_name": issuer["legal_name"],
                "official_ir_domain": issuer.get("official_ir_domain"),
                "official_ir_url": (
                    f"https://{issuer['official_ir_domain']}/"
                    if not str(issuer.get("official_ir_domain")).startswith("http")
                    else issuer.get("official_ir_domain")
                ),
                "source_confidence": "HIGH", "last_verified": now,
                "status": "VERIFIED",
                "metadata": {"source": "issuer_identity_registry", "version": version},
            })
        evidence_ticker = None
        securities = list(issuer.get("securities") or [])
        for security in securities:
            ticker = str(security.get("ticker") or "").upper()
            exchange = str(security.get("exchange") or "UNKNOWN")
            if not ticker:
                continue
            item = {
                **security, "issuer_id": issuer_id,
                "security_id": _security_id(issuer_id, exchange, ticker),
                "identity_confidence": issuer.get("identity_confidence", "HIGH"),
                "status": "VERIFIED", "data_quality_score": (
                    95 if security.get("user_accessible") and exchange not in {"OTC"}
                    else 80 if security.get("user_accessible") else 65
                ),
                "metadata": {"registry_version": version}, "updated_at": now,
            }
            db.upsert_security(conn, item)
            existing = db.global_discovery_security(conn, ticker)
            global_item = {
                "canonical_id": item["security_id"], "ticker": ticker,
                "company_name": issuer["legal_name"], "exchange": exchange,
                "country": security.get("country") or issuer.get("country"),
                "security_type": security.get("security_type", "equity"),
                "issuer_id": issuer_id, "cik": issuer.get("cik"),
                "market_cap": (existing or {}).get("market_cap"),
                "avg_dollar_volume": (existing or {}).get("avg_dollar_volume"),
                "source": "VERIFIED_ISSUER_REGISTRY", "last_verified": now,
                "eligibility_status": (
                    "PENDING_MARKET_DATA" if security.get("user_accessible")
                    else "REFERENCE_ONLY"
                ),
                "eligibility_reason": (
                    "source-verified tradable listing; market-data floor pending"
                    if security.get("user_accessible") else "issuer reference listing"
                ),
                "metadata": {
                    "listing_type": security.get("listing_type", "ORDINARY"),
                    "primary_listing": bool(security.get("primary_listing")),
                    "user_accessible": bool(security.get("user_accessible")),
                    "source_url": security.get("source_url"),
                },
            }
            db.upsert_global_discovery_security(conn, global_item)
            if evidence_ticker is None or security.get("user_accessible"):
                evidence_ticker = ticker
            count += 1
        if evidence_ticker and source_url:
            identity_value = {
                "issuer_id": issuer_id, "legal_name": issuer.get("legal_name"),
                "country": issuer.get("country"), "cik": issuer.get("cik"),
                "isin_family": issuer.get("isin_family") or [],
            }
            identity_fact = opportunity_evidence.make_evidence(
                ticker=evidence_ticker, issuer_id=issuer_id,
                metric="issuer_identity", scope="company", value=identity_value,
                source_document=source_url, source_timestamp=now,
                source_type="company_ir", source_section="issuer identity",
                source_span=(
                    f"{issuer.get('legal_name')} official issuer and listing identity; "
                    f"country={issuer.get('country')}; CIK={issuer.get('cik') or 'not applicable'}"
                ), confidence="HIGH", extraction_method="verified_issuer_registry",
                now=datetime.now(timezone.utc),
            )
            identity_fact.update(source_tier="TIER_1", evidence_kind="FACT")
            db.save_opportunity_evidence(conn, identity_fact)
            description = str(issuer.get("business_description") or "").strip()
            if description:
                business_fact = opportunity_evidence.make_evidence(
                    ticker=evidence_ticker, issuer_id=issuer_id,
                    metric="issuer_business_description", scope="company",
                    value=description, source_document=source_url,
                    source_timestamp=now, source_type="company_ir",
                    source_section="official business description",
                    source_span=description, confidence="HIGH",
                    extraction_method="verified_issuer_registry",
                    now=datetime.now(timezone.utc),
                )
                business_fact.update(source_tier="TIER_1", evidence_kind="FACT")
                db.save_opportunity_evidence(conn, business_fact)
    return count


def bootstrap(conn: Any, *, registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    """Idempotently populate canonical identity from legacy universe + sources."""
    synced = _sync_global_universe(conn)
    payload = _load_registry(registry_path)
    verified = _apply_registry(conn, payload)
    conn.commit()
    return {"legacy_securities_synced": synced, "verified_securities": verified,
            "registry_version": payload.get("version")}


def resolve(conn: Any, requested_symbol: str, *, prefer_held: bool = True,
            prefer_user_accessible: bool = True, cfg: Any | None = None) -> dict[str, Any]:
    requested = str(requested_symbol).upper()
    requested_security = db.security(conn, requested)
    if not requested_security:
        universe = db.global_discovery_security(conn, requested)
        if universe and universe.get("issuer_id"):
            _sync_global_universe(conn)
            requested_security = db.security(conn, requested)
    if not requested_security:
        return {
            "status": "UNRESOLVED", "identity_valid": False,
            "requested_symbol": requested, "resolved_symbol": requested,
            "issuer": None, "requested_security": None, "resolved_security": None,
            "resolution_reason": "security is absent from canonical security master",
        }
    issuer_row = db.issuer(conn, str(requested_security["issuer_id"]))
    securities = db.securities_for_issuer(conn, str(requested_security["issuer_id"]))
    if prefer_held and cfg is not None:
        from services import core_ig_qs
        held_rows = core_ig_qs.active_portfolio_holdings(cfg, conn)
    elif prefer_held:
        held_rows = db.get_holdings(conn, include_zero=False)
    else:
        held_rows = []
    held = {
        str(row["ticker"]).upper() for row in held_rows
        if float(row["quantity"] or 0) > 0
    }
    selected = requested_security
    reason = "requested security is supported"
    held_matches = [row for row in securities if row["ticker"] in held]
    if held_matches:
        selected = held_matches[0]
        reason = "existing held security preferred for issuer-level exposure"
    elif prefer_user_accessible and not bool(requested_security.get("user_accessible")):
        accessible = [row for row in securities if bool(row.get("user_accessible"))
                      and row.get("status") == "VERIFIED"]
        if accessible:
            selected = accessible[0]
            reason = "requested listing resolved to verified user-accessible security"
    listing_type = str(selected.get("listing_type") or "ORDINARY")
    ratio_ok = listing_type not in {"ADR", "ADR_UNVERIFIED"} or (
        selected.get("ordinary_shares_per_adr") is not None
        and str(selected.get("ratio_confidence") or "").upper() in {"HIGH", "MEDIUM"}
    )
    identity_valid = bool(
        issuer_row and issuer_row.get("status") == "VERIFIED"
        and selected.get("status") == "VERIFIED" and ratio_ok
    )
    return {
        "status": "VERIFIED" if identity_valid else "UNRESOLVED",
        "identity_valid": identity_valid, "requested_symbol": requested,
        "resolved_symbol": selected["ticker"], "issuer_id": selected["issuer_id"],
        "issuer": issuer_row, "requested_security": requested_security,
        "resolved_security": selected, "all_securities": securities,
        "resolution_reason": reason,
        "substituted": selected["ticker"] != requested,
    }


def identity_block(resolution: dict[str, Any], classification: dict[str, Any] | None = None
                   ) -> dict[str, Any]:
    issuer_row = resolution.get("issuer") or {}
    security_row = resolution.get("resolved_security") or {}
    classification = classification or {}
    return {
        "status": resolution.get("status"),
        "issuer_id": issuer_row.get("issuer_id"),
        "issuer": issuer_row.get("legal_name"),
        "requested_symbol": resolution.get("requested_symbol"),
        "resolved_security": resolution.get("resolved_symbol"),
        "resolution_reason": resolution.get("resolution_reason"),
        "primary_listing": next((row.get("ticker") for row in resolution.get("all_securities") or []
                                  if row.get("primary_listing")), None),
        "security_type": security_row.get("security_type"),
        "listing_type": security_row.get("listing_type"),
        "exchange": security_row.get("exchange"), "currency": security_row.get("currency"),
        "adr_ratio_ordinary_shares_per_adr": security_row.get("ordinary_shares_per_adr"),
        "adr_ratio_notation": security_row.get("ratio_notation"),
        "underlying_listing": security_row.get("underlying_ticker"),
        "sector": classification.get("sector"),
        "industry": classification.get("industry"),
        "primary_theme": classification.get("primary_theme"),
        "economic_clusters": classification.get("economic_clusters") or [],
        "classification_confidence": classification.get("confidence"),
        "classification_status": classification.get("status"),
        "classification_version": classification.get("classification_version"),
    }


def dedupe_tickers(conn: Any, tickers: Iterable[str]) -> list[str]:
    """Return one preferred research security per issuer, preserving order."""
    output: list[str] = []
    seen_issuers: set[str] = set()
    seen_symbols: set[str] = set()
    for value in tickers:
        resolution = resolve(conn, str(value))
        issuer_id = str(resolution.get("issuer_id") or "")
        symbol = str(resolution.get("resolved_symbol") or value).upper()
        if issuer_id:
            if issuer_id in seen_issuers:
                continue
            seen_issuers.add(issuer_id)
        elif symbol in seen_symbols:
            continue
        seen_symbols.add(symbol)
        output.append(symbol)
    return output


def ordinary_value_per_adr(value_per_ordinary: float, security_row: dict[str, Any]) -> float:
    ratio = security_row.get("ordinary_shares_per_adr")
    if ratio is None or float(ratio) <= 0:
        raise ValueError("verified ADR ratio is required for per-share normalization")
    return float(value_per_ordinary) * float(ratio)


def valuation_normalization(resolution: dict[str, Any], valuation: dict[str, Any]) -> dict[str, Any]:
    security_row = resolution.get("resolved_security") or {}
    listing_type = str(security_row.get("listing_type") or "ORDINARY")
    ratio = security_row.get("ordinary_shares_per_adr")
    ratio_confidence = str(security_row.get("ratio_confidence") or "")
    provider_security_level = bool((valuation.get("company_metadata") or {}) or
                                   valuation.get("valuation_source"))
    if listing_type == "ADR" and (ratio is None or ratio_confidence not in {"HIGH", "MEDIUM"}):
        status = "BLOCKED_ADR_RATIO_UNVERIFIED"
    elif listing_type == "ADR" and provider_security_level:
        status = "PROVIDER_SECURITY_NORMALIZED"
    else:
        status = "NOT_REQUIRED" if listing_type != "ADR" else "RATIO_AVAILABLE"
    return {
        "status": status, "listing_type": listing_type,
        "security_currency": security_row.get("currency"),
        "ordinary_shares_per_adr": ratio, "ratio_confidence": ratio_confidence or None,
        "underlying_ticker": security_row.get("underlying_ticker"),
        "underlying_isin": security_row.get("underlying_isin"),
        "per_share_cross_listing_reuse_allowed": False,
        "issuer_total_metrics_reuse_allowed": True,
    }


def issuer_position_symbols(conn: Any, issuer_id: str) -> set[str]:
    return {str(row["ticker"]).upper() for row in db.securities_for_issuer(conn, issuer_id)}


def issuer_evidence(conn: Any, issuer_id: str, *, as_of: str | None = None,
                    limit_per_security: int = 250) -> list[dict[str, Any]]:
    """Read immutable business evidence across listings of one issuer."""
    combined: dict[str, dict[str, Any]] = {}
    for symbol in issuer_position_symbols(conn, issuer_id):
        for row in db.opportunity_evidence(
                conn, symbol, as_of=as_of, limit=limit_per_security):
            key = str(row.get("evidence_id") or row.get("fingerprint") or "")
            if key:
                combined[key] = row
    return list(combined.values())


def registry_fingerprint() -> str:
    try:
        return hashlib.sha256(REGISTRY_PATH.read_bytes()).hexdigest()
    except OSError:
        return "UNAVAILABLE"
