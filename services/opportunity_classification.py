"""Canonical, evidence-grounded issuer classification.

One issuer has one portfolio classification. Provider labels and semantic
text are inputs, never independent sources of portfolio truth. The service
maps only to configured sectors/themes/clusters and has no investment action.
"""
from __future__ import annotations

import json
from typing import Any


CLASSIFICATION_VERSION = "issuer_taxonomy_v1.9"

# Filing/news evidence often contains incidental words such as "legal",
# "regulatory", "data centre", or "software".  Those words do not describe
# an issuer's economic business and must never steer portfolio taxonomy.  Only
# a company description/profile or an explicit, verified classification fact
# is eligible input for semantic taxonomy matching.
_CLASSIFICATION_TEXT_METRICS = {
    "issuer_business_description", "business_description", "business_model",
    "company_profile", "issuer_classification",
}
_CLASSIFICATION_TEXT_SECTIONS = (
    "business description", "company overview", "about the company",
    "principal business", "business model",
)

_CYBER_PRIMARY_TERMS = (
    "endpoint security", "zero trust", "firewall", "threat intelligence",
    "threat detection", "identity security", "security platform",
    "secure access", "cybersecurity platform", "network security platform",
    "security operations", "sase", "secure service edge",
)

_DIVERSIFIED_ENTERPRISE_INFRA_TERMS = (
    "server", "servers", "storage", "hybrid cloud", "high performance computing",
    "supercomputing", "enterprise infrastructure", "edge-to-cloud", "edge to cloud",
    "networking", "data center", "data centre", "switching", "wireless lan",
    "cloud & ai", "cloud and ai", "compute",
)

# Ordered from economically specific to broad. A rule may intentionally have
# no portfolio sector when the strategy has no matching allocation bucket.
_RULES: tuple[dict[str, Any], ...] = (
    {
        "industry": "Advanced Air Mobility",
        "sector": None, "theme": "advanced_air_mobility",
        "clusters": ("NON_AI_OTHER",), "priority": 18,
        "terms": ("electric vertical takeoff", "evtol", "urban air mobility",
                  "air taxi aircraft"),
    },
    {
        "industry": "Solar Tracking & Energy Equipment",
        "sector": None, "theme": "solar_energy_equipment",
        "clusters": ("NON_AI_OTHER",), "priority": 16,
        "terms": ("solar tracker", "solar tracking", "photovoltaic tracking"),
    },
    {
        "industry": "Environmental & Emissions-Control Equipment",
        "sector": None, "theme": "environmental_industrial",
        "clusters": ("NON_AI_OTHER",), "priority": 16,
        "terms": ("emissions control", "industrial air quality",
                  "environmental technologies", "pollution control equipment"),
    },
    {
        "industry": "Specialty Chemicals & Adhesives",
        "sector": None, "theme": "specialty_chemicals_adhesives",
        "clusters": ("NON_AI_OTHER",), "priority": 16,
        "terms": ("adhesive solutions", "specialty adhesives", "industrial adhesives",
                  "adhesives and sealants"),
    },
    {
        "industry": "Digital Brokerage & Wealth Platform",
        "sector": "financials_banks", "theme": "digital_brokerage",
        "clusters": ("NON_AI_OTHER",), "priority": 15,
        "terms": ("digital brokerage", "digitalized securities brokerage",
                  "securities brokerage", "online brokerage", "retail brokerage platform",
                  "funded accounts", "wealth management platform",
                  "wealth management product distribution"),
    },
    {
        "industry": "Investment Banking & Capital Markets",
        "sector": "financials_banks", "theme": "capital_markets",
        "clusters": ("NON_AI_OTHER",), "priority": 15,
        "terms": ("investment banking", "institutional brokerage", "capital markets advisory",
                  "public finance advisory", "institutional securities"),
    },
    {
        "industry": "Nuclear Power & Fuel Cycle",
        "sector": "energy_nuclear_grid_datacenters", "theme": "energy_infrastructure",
        # Nuclear generation and fuel-cycle economics may benefit from data
        # centre demand, but they are not a pure hyperscaler-capex proxy.
        "clusters": ("NON_AI_OTHER",),
        "terms": ("nuclear power plant", "nuclear power plants", "nuclear reactor",
                  "fission power", "nuclear fuel recycling", "nuclear fuel fabrication"),
    },
    {
        "industry": "Professional Information & Analytics",
        "sector": "ai_productivity_tier_c", "theme": "professional_information_analytics",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("professional information", "information-based analytics",
                  "business information services", "information-enabled software",
                  "decision tools", "legal and regulatory", "tax and accounting"),
    },
    {
        "industry": "Enterprise Workflow Software",
        "sector": "ai_productivity_tier_c", "theme": "enterprise_workflow_software",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("digital workflow", "digital workflows", "workflow software",
                  "workflow automation", "connects people, processes, data"),
    },
    {
        "industry": "Enterprise Application Software",
        "sector": "ai_productivity_tier_c", "theme": "enterprise_application_software",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("enterprise application", "enterprise software", "business software",
                  "supply chain software", "human capital software"),
    },
    {
        "industry": "Engineering Simulation & Virtual Twins",
        "sector": "ai_productivity_tier_c", "theme": "engineering_simulation_virtual_twins",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("virtual twin", "virtual twins", "product lifecycle management",
                  "engineering simulation", "products are designed, produced"),
    },
    {
        "industry": "Technology Consulting Services",
        "sector": "ai_productivity_tier_c", "theme": "technology_consulting_services",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("technology services", "business transformation services",
                  "engineering services", "consulting services"),
    },
    {
        "industry": "Online Travel Marketplace",
        "sector": "consumer_discretionary_travel", "theme": "online_travel_marketplace",
        "clusters": ("NON_AI_OTHER",),
        "terms": ("online travel", "travel marketplace", "lodging marketplace",
                  "travel booking", "travel services"),
    },
    {
        "industry": "Online Marketplace",
        "sector": "ai_productivity_tier_c", "theme": "online_marketplace",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("online marketplace", "e-commerce marketplace", "commerce platform"),
    },
    {
        "industry": "Property & Casualty Insurance",
        "sector": "ai_productivity_tier_c", "theme": "insurance_underwriting_claims",
        "clusters": ("AI_PRODUCTIVITY_TIER_C",),
        "terms": ("property and casualty insurance", "property & casualty insurance",
                  "insurance underwriting", "insurance - property & casualty"),
    },
    {
        "industry": "Memory & Storage Semiconductors",
        "sector": "ai_semiconductors", "theme": "memory_storage",
        "clusters": ("AI_CAPEX_TIER_A_DIRECT",),
        "terms": ("semiconductor memory", "nand flash", "flash storage",
                  "memory and storage", "solid state drive"),
    },
    {
        "industry": "Semiconductors",
        "sector": "ai_semiconductors", "theme": "semiconductors",
        "clusters": ("AI_CAPEX_TIER_A_DIRECT",),
        "terms": ("semiconductor", "integrated circuit", "wafer fabrication"),
    },
    {
        "industry": "AI Datacenter Compute",
        "sector": "energy_nuclear_grid_datacenters", "theme": "ai_datacenter_compute",
        "clusters": ("AI_CAPEX_TIER_A_DIRECT",),
        "terms": ("gpu cloud", "ai cloud", "gpu infrastructure", "ai compute",
                  "accelerated computing", "compute capacity"),
    },
    {
        "industry": "AI Datacenter Physical Infrastructure",
        "sector": "energy_nuclear_grid_datacenters", "theme": "ai_datacenter_infrastructure",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        # Require both parts of the economic context before elevating a
        # diversified electrical-equipment supplier to high data-center
        # sensitivity.  A single "thermal" or "power" word is insufficient.
        "all_terms": True, "priority": 12,
        "terms": ("data center", "thermal management"),
    },
    {
        "industry": "AI Datacenter Physical Infrastructure",
        "sector": "energy_nuclear_grid_datacenters", "theme": "ai_datacenter_infrastructure",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "all_terms": True, "priority": 12,
        "terms": ("data centre", "thermal management"),
    },
    {
        "industry": "AI Datacenter Physical Infrastructure",
        "sector": "energy_nuclear_grid_datacenters", "theme": "ai_datacenter_infrastructure",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "all_terms": True, "priority": 12,
        "terms": ("critical digital infrastructure", "data center"),
    },
    {
        "industry": "AI Datacenter Physical Infrastructure",
        "sector": "energy_nuclear_grid_datacenters", "theme": "ai_datacenter_infrastructure",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "terms": ("data center cooling", "data centre cooling", "liquid cooling",
                  "thermal management", "data center infrastructure"),
    },
    {
        "industry": "Power & Grid Infrastructure",
        "sector": "energy_nuclear_grid_datacenters", "theme": "power_grid_infrastructure",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "terms": ("power grid", "data center power", "switchgear", "power management",
                  "electrical equipment"),
    },
    {
        "industry": "Cybersecurity",
        "sector": "cybersecurity", "theme": "cybersecurity",
        "clusters": ("AI_SECURITY_BENEFICIARY",),
        "terms": ("cybersecurity", "network security", "endpoint security", "zero trust"),
    },
    {
        "industry": "Space Systems & Launch Services",
        "sector": "defense_aerospace", "theme": "defense_aerospace",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "terms": ("end-to-end space", "launch services", "spacecraft design",
                  "satellite components", "space systems"),
    },
    {
        "industry": "Defense & Aerospace",
        "sector": "defense_aerospace", "theme": "defense_aerospace",
        "clusters": ("AI_CAPEX_TIER_B_INFRASTRUCTURE",),
        "terms": ("aerospace and defense", "defense contractor", "missile systems",
                  "military aircraft"),
    },
    {
        "industry": "Life Science Tools",
        "sector": "healthcare_medtech_pharma", "theme": "life_science_tools",
        "clusters": ("NON_AI_OTHER",),
        "terms": ("life sciences tools", "diagnostics", "bioprocessing",
                  "analytical instruments", "laboratory instruments"),
    },
    {
        "industry": "Healthcare",
        "sector": "healthcare_medtech_pharma", "theme": "healthcare",
        "clusters": ("NON_AI_OTHER",),
        "terms": ("biotechnology", "pharmaceutical manufacturer", "medical device"),
    },
    {
        "industry": "Banking",
        "sector": "financials_banks", "theme": "financials",
        "clusters": ("NON_AI_OTHER",),
        "terms": ("commercial bank", "bank holding company", "banking services"),
    },
)


def _taxonomy(cfg: Any) -> dict[str, set[str]]:
    configured = (getattr(cfg, "strategy", {}) or {}).get("issuer_taxonomy", {}) or {}
    return {
        "sectors": {str(key) for key in (getattr(cfg, "target_allocations", {}) or {})}
                   | {"consumer_discretionary_travel"},
        "themes": {str(value) for value in configured.get("approved_themes") or []},
        "clusters": {str(value) for value in configured.get(
            "approved_economic_clusters") or []},
    }


def _text(metadata: dict[str, Any], evidence: list[dict[str, Any]] | None = None,
          official_description: str | None = None) -> str:
    base = " ".join(str(metadata.get(key) or "") for key in (
        "industry", "industryKey", "longBusinessSummary",
    ))
    grounded_rows = []
    for row in evidence or []:
        if (str(row.get("field_state") or "AVAILABLE") != "AVAILABLE"
                or str(row.get("source_tier") or "TIER_3") not in {"TIER_1", "TIER_2"}):
            continue
        metric = str(row.get("metric") or "").casefold()
        section = str(row.get("source_section") or "").casefold()
        if metric not in _CLASSIFICATION_TEXT_METRICS and not any(
                marker in section for marker in _CLASSIFICATION_TEXT_SECTIONS):
            continue
        grounded_rows.append(" ".join(str(row.get(key) or "") for key in (
            "entity", "value", "source_span", "source_section",
        )))
    grounded = " ".join(grounded_rows)
    return f"{official_description or ''} {base} {grounded}".casefold()


def _current_official_description(conn: Any, issuer_id: str | None) -> str:
    """Return only explicitly labelled first-party business-description text.

    A full filing or press release is not a business description: even primary
    sources contain incidental terms such as ``legal`` and ``data centre``.
    Until document-section extraction is available, use only structured
    document metadata that explicitly labels a company/business description.
    """
    if conn is None or not issuer_id:
        return ""
    rows = conn.execute(
        """SELECT metadata_json,content_text FROM opportunity_documents
           WHERE issuer_id=?
             AND provider_status='AVAILABLE'
             AND extraction_status NOT LIKE 'QUARANTINED%'
             AND official_source IN ('SEC EDGAR', 'Official Company IR', 'Official Company Web')
           ORDER BY publication_timestamp DESC, retrieved_at DESC
           LIMIT 20""",
        (str(issuer_id),),
    ).fetchall()
    descriptions: list[str] = []

    def business_excerpt(content: Any) -> str:
        text = str(content or "").strip()
        if not text:
            return ""
        lowered = text.casefold()
        # Short issuer/profile-like documents can be used intact.  For an
        # annual report, use only an explicitly business-oriented excerpt; a
        # full document lets incidental legal or risk language steer taxonomy.
        direct_markers = (
            "the company develops", "the company operates", "the company provides",
            "the company manufactures", "our business", "principal business",
            "principal activities", "business overview", "what we do",
        )
        marker_index = next((lowered.find(marker) for marker in direct_markers
                             if lowered.find(marker) >= 0), -1)
        if len(text) <= 3000 and marker_index >= 0:
            return text[:3000]
        if marker_index >= 0:
            return text[max(0, marker_index - 250):marker_index + 3000]
        return ""

    for row in rows:
        try:
            metadata = json.loads(row[0] or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        for key in ("business_description", "company_description", "principal_business"):
            value = metadata.get(key)
            if isinstance(value, str) and value.strip():
                descriptions.append(value.strip()[:6000])
        excerpt = business_excerpt(row[1])
        if excerpt:
            descriptions.append(excerpt)
    return " ".join(descriptions[:2])


def _static_sector(cfg: Any, ticker: str) -> str | None:
    dynamic = {str(key).upper() for key in (getattr(cfg, "dynamic_sectors", {}) or {})}
    if ticker.upper() in dynamic:
        return None
    sector = cfg.sector_of(ticker)
    approved = {str(key) for key in (getattr(cfg, "target_allocations", {}) or {})}
    return str(sector) if sector and str(sector) in approved else None


def _fund_profile(cfg: Any, ticker: str) -> dict[str, Any]:
    """Return a configured, source-backed economic profile for one fund.

    Fund mandates and holdings are more informative than a generic provider
    sector label.  The profile remains declarative in strategy configuration,
    so no ticker-specific investment rule is embedded in classification code.
    """
    taxonomy = (getattr(cfg, "strategy", {}) or {}).get("issuer_taxonomy", {}) or {}
    profiles = taxonomy.get("fund_classifications") or {}
    profile = profiles.get(str(ticker or "").upper()) or {}
    return dict(profile) if isinstance(profile, dict) else {}


def _theme_for_sector(sector: str | None) -> str | None:
    return {
        "healthcare_medtech_pharma": "healthcare",
        "energy_nuclear_grid_datacenters": "energy_infrastructure",
        "defense_aerospace": "defense_aerospace",
        "ai_semiconductors": "semiconductors",
        "cybersecurity": "cybersecurity",
        "critical_minerals_copper_uranium": "critical_materials",
        "robotics_physical_automation": "robotics_industrial_ai",
        "emerging_markets": "emerging_markets",
        "financials_banks": "financials",
        "broad_index": "broad_index",
        "cash_gold_reserve": "cash_gold",
        "ai_productivity_tier_c": "ai_productivity",
    }.get(str(sector or ""))


def _clusters_for_sector(cfg: Any, sector: str | None) -> list[str]:
    ai_capex = set((getattr(cfg, "correlation_guardrail", {}) or {}).get(
        "ai_capex_cluster", []) or [])
    if sector == "ai_semiconductors":
        return ["AI_CAPEX_TIER_A_DIRECT"]
    if sector == "ai_productivity_tier_c":
        return ["AI_PRODUCTIVITY_TIER_C"]
    if sector == "cybersecurity":
        return ["AI_SECURITY_BENEFICIARY"]
    if sector in ai_capex:
        return ["AI_CAPEX_TIER_B_INFRASTRUCTURE"]
    return ["NON_AI_OTHER"]


def _ai_capex_sensitivity(cfg: Any, sector: str | None, theme: str | None) -> float:
    """Economic capex dependency, separate from a company benefiting from AI."""
    policy = (getattr(cfg, "core_strategy_cfg", {}) or {}).get("ai_cycle", {}) or {}
    raw = (policy.get("theme_sensitivity") or {}).get(str(theme)) if theme else None
    if raw is None:
        raw = (policy.get("sector_sensitivity") or {}).get(str(sector), 0.0)
    try:
        return round(max(0.0, min(float(raw or 0.0), 100.0)), 1)
    except (TypeError, ValueError):
        return 0.0


def _rule_result(searchable: str) -> tuple[dict[str, Any] | None, list[str], int]:
    best: tuple[int, dict[str, Any], list[str]] | None = None
    for rule in _RULES:
        matches = [term for term in rule["terms"] if term in searchable]
        if not matches:
            continue
        if rule.get("all_terms") and len(matches) != len(rule["terms"]):
            continue
        score = sum(max(len(term.split()), 1) for term in matches) + int(rule.get("priority", 0))
        if best is None or score > best[0]:
            best = (score, rule, matches)
    return (best[1], best[2], best[0]) if best else (None, [], 0)


def _cyber_match_is_incidental(searchable: str, matches: list[str]) -> bool:
    """Avoid mapping diversified infrastructure companies to Cybersecurity.

    Large enterprise hardware/networking issuers can mention cybersecurity in
    product or risk language without being economically driven by cybersecurity.
    A true cybersecurity issuer should have primary-security language such as
    endpoint, firewall, zero-trust, identity, threat or security-platform terms.
    """
    cyber_matches = {str(item).casefold() for item in matches}
    if not cyber_matches or cyber_matches - {"cybersecurity", "network security"}:
        return False
    primary_hits = [term for term in _CYBER_PRIMARY_TERMS if term in searchable]
    infra_hits = [term for term in _DIVERSIFIED_ENTERPRISE_INFRA_TERMS if term in searchable]
    return len(primary_hits) == 0 and len(infra_hits) >= 2


def _provider_conflicts(metadata: dict[str, Any], result: dict[str, Any]) -> list[dict[str, Any]]:
    raw_sector = str(metadata.get("sector") or "").strip()
    raw_industry = str(metadata.get("industry") or "").strip()
    if not raw_sector:
        return []
    theme = str(result.get("primary_theme") or "")
    incompatible = (
        raw_sector.casefold() == "healthcare" and theme in {
            "professional_information_analytics", "enterprise_workflow_software",
            "enterprise_application_software",
        }
    ) or (
        raw_sector.casefold() in {"financial services", "banks"}
        and theme in {"enterprise_workflow_software", "enterprise_application_software"}
    )
    if not incompatible:
        return []
    return [{
        "status": "CLASSIFICATION_CONFLICT", "provider_sector": raw_sector,
        "provider_industry": raw_industry, "economic_theme": theme,
        "resolution": "OFFICIAL_BUSINESS_EVIDENCE_PREFERRED",
    }]


def _validated_result(cfg: Any, result: dict[str, Any]) -> dict[str, Any]:
    approved = _taxonomy(cfg)
    sector = result.get("sector")
    theme = result.get("primary_theme")
    clusters = list(result.get("economic_clusters") or [])
    if sector and sector not in approved["sectors"]:
        result.setdefault("conflicts", []).append({
            "status": "INVALID_TAXONOMY_ID", "field": "sector", "value": sector,
        })
        sector = None
        result["status"] = "REVIEW_REQUIRED"
    if theme and approved["themes"] and theme not in approved["themes"]:
        result.setdefault("conflicts", []).append({
            "status": "INVALID_TAXONOMY_ID", "field": "primary_theme", "value": theme,
        })
        theme = None
        result["status"] = "REVIEW_REQUIRED"
    clusters = [value for value in clusters
                if not approved["clusters"] or value in approved["clusters"]]
    result.update(
        sector=sector, primary_theme=theme, economic_clusters=clusters,
        cluster=clusters[0] if clusters else None,
        ai_capex_sensitivity=_ai_capex_sensitivity(cfg, sector, theme),
        portfolio_sector_status="AVAILABLE" if sector else "UNRESOLVED",
        classification_version=CLASSIFICATION_VERSION,
    )
    return result


def _canonical_from_row(row: dict[str, Any], security_type: str) -> dict[str, Any]:
    return {
        "status": row.get("status"), "confidence": row.get("confidence"),
        "sector": row.get("sector"), "industry": row.get("industry"),
        "cluster": row.get("cluster"),
        "economic_clusters": list(row.get("economic_clusters") or []),
        "primary_theme": row.get("primary_theme"),
        "secondary_themes": list(row.get("secondary_themes") or []),
        "security_type": security_type, "method": row.get("method"),
        "source": "canonical_issuer_classification",
        "matched_terms": list((row.get("source_summary") or {}).get("matched_terms") or []),
        "evidence_ids": list(row.get("evidence_ids") or []),
        "conflicts": list(row.get("conflicts") or []),
        "classification_version": row.get("classification_version"),
        "portfolio_sector_status": "AVAILABLE" if row.get("sector") else "UNRESOLVED",
        "issuer_id": row.get("issuer_id"),
    }


def classify(cfg: Any, ticker: str, *, universe_row: dict[str, Any] | None = None,
             metadata: dict[str, Any] | None = None,
             evidence: list[dict[str, Any]] | None = None,
             conn: Any | None = None, issuer_id: str | None = None,
             persist: bool = True, force_refresh: bool = False) -> dict[str, Any]:
    """Resolve one canonical mapping into the configured portfolio taxonomy."""
    from services import db, issuer_identity

    universe = universe_row or {}
    metadata = metadata or {}
    evidence = evidence or []
    security_type = str(
        universe.get("security_type") or metadata.get("quoteType") or "unknown"
    ).casefold()
    # Strategy-approved fund symbols are structured security-master evidence.
    # They override a noisy provider quoteType, but do not alter issuer-level
    # classifications for operating companies outside that approved set.
    if callable(getattr(cfg, "etf_tickers", None)) and ticker.upper() in cfg.etf_tickers():
        security_type = "etf"
    identity = issuer_identity.resolve(conn, ticker, cfg=cfg) if conn is not None else {}
    resolved_issuer = issuer_id or identity.get("issuer_id") or universe.get("issuer_id")
    if conn is not None and resolved_issuer and not evidence:
        for symbol in issuer_identity.issuer_position_symbols(conn, str(resolved_issuer)):
            evidence.extend(db.opportunity_evidence(conn, symbol, limit=100))
    if conn is not None and resolved_issuer and not force_refresh:
        canonical = db.issuer_classification(conn, str(resolved_issuer))
        # A resolved mapping is stable; an unresolved row is a cache of a
        # failed attempt, not a source of truth.  Re-check it whenever new
        # metadata or first-party documents can be available.
        if (canonical and canonical.get("classification_version") == CLASSIFICATION_VERSION
                and str(canonical.get("status") or "").upper() == "AVAILABLE"
                and canonical.get("sector")
                and not (
                    canonical.get("sector") == "cybersecurity"
                    and canonical.get("method") == "structured_metadata_semantic_taxonomy"
                    and canonical.get("confidence") == "LOW"
                )):
            return _validated_result(cfg, _canonical_from_row(canonical, security_type))

    static_sector = _static_sector(cfg, ticker)
    if security_type in {"etf", "fund"}:
        profile = _fund_profile(cfg, ticker)
        sector = profile.get("sector") or static_sector or "broad_index"
        result = {
            "status": "AVAILABLE",
            "confidence": profile.get("confidence") or ("HIGH" if static_sector else "MEDIUM"),
            "sector": sector,
            "industry": profile.get("industry") or "Investment Fund",
            "primary_theme": profile.get("primary_theme") or _theme_for_sector(sector) or "diversified_fund",
            "secondary_themes": list(profile.get("secondary_themes") or []),
            "economic_clusters": list(profile.get("economic_clusters") or _clusters_for_sector(cfg, sector)),
            "security_type": security_type,
            "method": "configured_fund_taxonomy" if profile else "fund_taxonomy",
            "source": profile.get("source_url") or "strategy_taxonomy+security_type", "matched_terms": [],
            "evidence_ids": [], "conflicts": [], "issuer_id": resolved_issuer,
        }
        result = _validated_result(cfg, result)
        if conn is not None and resolved_issuer and persist:
            db.upsert_issuer_classification(conn, {
                "issuer_id": resolved_issuer, "sector": result.get("sector"),
                "industry": result.get("industry"),
                "primary_theme": result.get("primary_theme"),
                "secondary_themes": result.get("secondary_themes") or [],
                "economic_clusters": result.get("economic_clusters") or [],
                "confidence": result["confidence"], "status": result["status"],
                "evidence_ids": [], "classification_version": CLASSIFICATION_VERSION,
                "method": result["method"],
                "source_summary": {"source": result.get("source"), "matched_terms": []},
                "conflicts": result.get("conflicts") or [],
            }, reason="canonical fund classification refresh")
        return result

    issuer_row = db.issuer(conn, str(resolved_issuer)) if conn is not None and resolved_issuer else None
    official_description = str((issuer_row or {}).get("metadata", {}).get(
        "business_description") or "")
    if not official_description:
        official_description = _current_official_description(conn, resolved_issuer)
    searchable = _text(metadata, evidence, official_description)
    rule, matches, score = _rule_result(searchable)
    factual = next((row for row in evidence
                    if str(row.get("field_state") or "").upper() == "AVAILABLE"
                    and row.get("metric") == "issuer_classification"
                    and isinstance(row.get("value"), dict)
                    and str(row.get("evidence_kind") or "FACT").upper() == "FACT"
                    and str(row.get("source_tier") or "TIER_3") == "TIER_1"), None)
    if factual:
        value = factual["value"]
        result = {
            "status": "AVAILABLE", "confidence": str(factual.get("confidence") or "HIGH"),
            "sector": value.get("sector"), "industry": value.get("industry"),
            "primary_theme": value.get("primary_theme"),
            "secondary_themes": list(value.get("secondary_themes") or []),
            "economic_clusters": list(value.get("economic_clusters") or []),
            "security_type": security_type, "method": "verified_classification_fact",
            "source": factual.get("source_document"),
            "matched_terms": list(value.get("matched_terms") or []),
            "evidence_ids": [str(factual.get("evidence_id"))], "conflicts": [],
            "issuer_id": resolved_issuer,
        }
    elif static_sector == "cybersecurity" and rule and rule.get("sector") != "cybersecurity":
        # Security vendors can describe an automation workflow, but that does
        # not make their economics a generic workflow-software allocation.
        # The approved cybersecurity universe is more specific than one broad
        # marketing phrase; it maps to the separate AI-security beneficiary
        # overlay rather than AI-capex infrastructure or Tier C.
        result = {
            "status": "AVAILABLE", "confidence": "HIGH", "sector": static_sector,
            "industry": "Cybersecurity", "primary_theme": "cybersecurity",
            "secondary_themes": [], "economic_clusters": _clusters_for_sector(cfg, static_sector),
            "security_type": security_type, "method": "strategy_taxonomy_security_precedence",
            "source": "approved_strategy_taxonomy+business_description",
            "matched_terms": matches, "evidence_ids": [], "conflicts": [],
            "issuer_id": resolved_issuer,
        }
    elif rule and rule.get("sector") == "cybersecurity" and (
            _cyber_match_is_incidental(searchable, matches)
            or (not static_sector
                and set(matches) <= {"cybersecurity", "network security"}
                and not any(term in searchable for term in _CYBER_PRIMARY_TERMS))):
        result = {
            "status": "CONFLICT", "confidence": "LOW", "sector": None,
            "industry": "Diversified Enterprise Infrastructure / Networking",
            "primary_theme": None, "secondary_themes": [],
            "economic_clusters": ["AI_CAPEX_TIER_B_INFRASTRUCTURE"],
            "security_type": security_type,
            "method": "semantic_taxonomy_conflict_guard",
            "source": (issuer_row or {}).get("source_url") or "company_metadata",
            "matched_terms": matches,
            "evidence_ids": [str(row.get("evidence_id")) for row in evidence
                             if row.get("evidence_id")
                             and str(row.get("source_tier")) == "TIER_1"][:12],
            "conflicts": [{
                "status": "CLASSIFICATION_CONFLICT",
                "candidate_sector": "cybersecurity",
                "resolution": "REVIEW_REQUIRED",
                "reason": (
                    "generic cybersecurity language does not establish that security "
                    "is the issuer's primary economic business"
                ),
            }],
            "issuer_id": resolved_issuer, "gap_class": "ENTITY_MAPPING_MISS",
        }
    elif rule and (not static_sector or score >= 2):
        # A single generic keyword from a business excerpt is a useful hint,
        # never sufficient to displace an approved static economic mapping.
        rule_from_official = bool(official_description and score >= 2)
        # A strategy universe mapping and an unaudited provider profile cannot
        # silently contradict each other.  Preserve the discrepancy for review
        # unless an official issuer description establishes the replacement.
        static_conflict = static_sector and rule.get("sector") and (
            static_sector != rule.get("sector")
        )
        result = {
            "status": "AVAILABLE",
            "confidence": "HIGH" if rule_from_official and score >= 2
                          else "MEDIUM" if score >= 2 else "LOW",
            # Official economic evidence outranks a stale provider/static label.
            "sector": rule.get("sector") or static_sector, "industry": rule["industry"],
            "primary_theme": rule["theme"], "secondary_themes": [],
            "economic_clusters": list(rule["clusters"]), "security_type": security_type,
            "method": "official_business_semantic_taxonomy" if rule_from_official
                      else "structured_metadata_semantic_taxonomy",
            "source": (issuer_row or {}).get("source_url") or "company_metadata",
            "matched_terms": matches,
            "evidence_ids": [str(row.get("evidence_id")) for row in evidence
                             if row.get("evidence_id")
                             and str(row.get("source_tier")) == "TIER_1"][:12],
            "conflicts": ([{
                "status": "CLASSIFICATION_CONFLICT",
                "strategy_sector": static_sector,
                "candidate_sector": rule.get("sector"),
                "resolution": "OFFICIAL_BUSINESS_EVIDENCE_PREFERRED"
                if rule_from_official else "REVIEW_REQUIRED",
            }] if static_conflict else []), "issuer_id": resolved_issuer,
        }
    elif static_sector:
        result = {
            "status": "AVAILABLE", "confidence": "HIGH", "sector": static_sector,
            "industry": metadata.get("industry"),
            "primary_theme": _theme_for_sector(static_sector),
            "secondary_themes": [],
            "economic_clusters": _clusters_for_sector(cfg, static_sector),
            "security_type": security_type, "method": "strategy_taxonomy",
            "source": "static_strategy_mapping", "matched_terms": [],
            "evidence_ids": [], "conflicts": [], "issuer_id": resolved_issuer,
        }
    else:
        result = {
            "status": "UNRESOLVED", "confidence": "LOW", "sector": None,
            "industry": metadata.get("industry"), "primary_theme": None,
            "secondary_themes": [], "economic_clusters": [],
            "security_type": security_type, "method": "canonical_taxonomy",
            "source": None, "matched_terms": [], "evidence_ids": [],
            "conflicts": [], "issuer_id": resolved_issuer,
            "gap_class": "ENTITY_MAPPING_MISS" if metadata else "PROVIDER_NO_COVERAGE",
        }
    result["conflicts"].extend(_provider_conflicts(metadata, result))
    result = _validated_result(cfg, result)
    if result["conflicts"] and result["status"] == "AVAILABLE" and (
            result["confidence"] != "HIGH"
            or any(item.get("resolution") == "REVIEW_REQUIRED"
                   for item in result["conflicts"])):
        result["status"] = "CONFLICT"

    if conn is not None and resolved_issuer and persist:
        db.upsert_issuer_classification(conn, {
            "issuer_id": resolved_issuer, "sector": result.get("sector"),
            "industry": result.get("industry"), "primary_theme": result.get("primary_theme"),
            "secondary_themes": result.get("secondary_themes") or [],
            "economic_clusters": result.get("economic_clusters") or [],
            "confidence": result["confidence"], "status": result["status"],
            "evidence_ids": result.get("evidence_ids") or [],
            "classification_version": CLASSIFICATION_VERSION,
            "method": result["method"],
            "source_summary": {"source": result.get("source"),
                               "matched_terms": result.get("matched_terms") or []},
            "conflicts": result.get("conflicts") or [],
        }, reason="canonical issuer classification refresh")
    return result


def research_profile(classification: dict[str, Any], valuation_profile: str) -> str:
    """Select a capital-critical matrix without tying it to a symbol."""
    security_type = str(classification.get("security_type") or "").casefold()
    if security_type in {"etf", "fund"}:
        return "ETF"
    text = " ".join(str(classification.get(key) or "") for key in (
        "industry", "primary_theme",
    )).casefold()
    if "memory" in text or "semiconductor" in text:
        return "CYCLICAL_MEMORY"
    if "ai_datacenter_compute" in text or "gpu cloud" in text:
        return "HIGH_GROWTH_CAPITAL_INTENSIVE"
    if valuation_profile in {"TURNAROUND", "M&A_TRANSFORMATION", "COMMODITY_MINER",
                             "HIGH_GROWTH_UNPROFITABLE", "FINANCIAL"}:
        return valuation_profile
    return "OPERATING_COMPANY"
