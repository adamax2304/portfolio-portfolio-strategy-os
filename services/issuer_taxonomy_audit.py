"""Cheap issuer/taxonomy integrity audit and portfolio exposure recomputation."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from services import core_ig_qs, db, issuer_identity, opportunity_classification


ACTIVE_WATCH_STATUSES = (
    "WATCHING", "EVENT_BLOCKED", "LEVELS_STALE", "READY_FOR_RECALCULATION", "ACTIVE",
)


def _cluster_for_sector(sector: str | None) -> list[str]:
    return {
        "ai_semiconductors": ["AI_CAPEX_TIER_A_DIRECT"],
        "energy_nuclear_grid_datacenters": ["AI_CAPEX_TIER_B_INFRASTRUCTURE"],
        "defense_aerospace": ["AI_CAPEX_TIER_B_INFRASTRUCTURE"],
        "cybersecurity": ["AI_SECURITY_BENEFICIARY"],
        "critical_minerals_copper_uranium": ["AI_CAPEX_TIER_B_INFRASTRUCTURE"],
        "robotics_physical_automation": ["AI_CAPEX_TIER_B_INFRASTRUCTURE"],
        "ai_productivity_tier_c": ["AI_PRODUCTIVITY_TIER_C"],
    }.get(str(sector or ""), ["NON_AI_OTHER"])


def _classify_one(cfg: Any, conn: Any, ticker: str, *, force: bool) -> dict[str, Any]:
    resolution = issuer_identity.resolve(conn, ticker, cfg=cfg)
    universe = db.global_discovery_security(conn, resolution.get("resolved_symbol") or ticker)
    classification = opportunity_classification.classify(
        cfg, str(resolution.get("resolved_symbol") or ticker),
        universe_row=universe, conn=conn,
        issuer_id=resolution.get("issuer_id"), force_refresh=force,
    )
    if not resolution.get("identity_valid"):
        audit_status = "UNRESOLVED"
    elif classification.get("conflicts"):
        audit_status = "CONFLICT"
    elif classification.get("confidence") == "HIGH" and classification.get("sector"):
        audit_status = "HIGH_CONFIDENCE_OK"
    elif classification.get("status") in {"AVAILABLE", "CONFLICT"}:
        audit_status = "REVIEW_REQUIRED"
    else:
        audit_status = "UNRESOLVED"
    return {
        "ticker": ticker.upper(), "identity": issuer_identity.identity_block(
            resolution, classification
        ),
        "classification": classification, "audit_status": audit_status,
    }


def _holding_values(holdings: list[dict[str, Any]], provider: Any | None) -> dict[str, float]:
    tickers = [str(row["ticker"]).upper() for row in holdings]
    quotes = provider.get_quotes(tickers, use_cache=False) if provider and tickers else {}
    values: dict[str, float] = {}
    for row in holdings:
        ticker = str(row["ticker"]).upper()
        quote = quotes.get(ticker)
        price = getattr(quote, "price", None) if quote and getattr(quote, "ok", False) else None
        if price is None:
            price = float(row.get("avg_price") or row.get("average_cost") or 0.0)
        values[ticker] = max(float(row.get("quantity") or 0.0) * float(price or 0.0), 0.0)
    return values


def _exposures(rows: list[dict[str, Any]], values: dict[str, float], *,
               use_canonical: bool) -> dict[str, Any]:
    sector_values: dict[str, float] = defaultdict(float)
    cluster_values: dict[str, float] = defaultdict(float)
    issuer_values: dict[str, float] = defaultdict(float)
    core_rows = [row for row in rows if str(row.get("mode") or "core").lower() == "core"]
    total = sum(values.get(str(row["ticker"]).upper(), 0.0) for row in core_rows)
    for row in core_rows:
        ticker = str(row["ticker"]).upper()
        value = values.get(ticker, 0.0)
        classification = row.get("classification") or {}
        identity = row.get("identity") or {}
        sector = classification.get("sector") if use_canonical else row.get("stored_sector")
        if sector:
            sector_values[str(sector)] += value
        clusters = (classification.get("economic_clusters") or _cluster_for_sector(sector)) \
            if use_canonical else _cluster_for_sector(sector)
        for cluster in set(clusters):
            cluster_values[str(cluster)] += value
        issuer_values[str(identity.get("issuer_id") or ticker)] += value

    def pct_map(items: dict[str, float]) -> dict[str, float]:
        return {key: round(value / total * 100.0, 2) if total else 0.0
                for key, value in sorted(items.items())}

    return {
        "priced_value_usd": round(total, 2), "sector_pct": pct_map(sector_values),
        "economic_cluster_pct": pct_map(cluster_values),
        "issuer_pct": pct_map(issuer_values),
    }


def _target_cluster_exposure(cfg: Any) -> dict[str, float]:
    output: dict[str, float] = defaultdict(float)
    for sector, target in (getattr(cfg, "target_allocations", {}) or {}).items():
        for cluster in _cluster_for_sector(str(sector)):
            output[cluster] += float(target or 0.0)
    return {key: round(value, 2) for key, value in sorted(output.items())}


def run(cfg: Any, conn: Any, *, provider: Any | None = None,
        apply_high_confidence: bool = True, universe_limit: int = 100000) -> dict[str, Any]:
    """Audit holdings first, then active state, then the universe cheaply."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    holding_rows = (core_ig_qs.active_portfolio_holdings(cfg, conn)
                    if core_ig_qs.enabled(cfg)
                    else db.rows_to_dicts(db.get_holdings(conn, include_zero=False)))
    holding_audit: list[dict[str, Any]] = []
    corrections: list[dict[str, Any]] = []
    for holding in holding_rows:
        ticker = str(holding["ticker"]).upper()
        audited = _classify_one(cfg, conn, ticker, force=True)
        audited["stored_sector"] = holding.get("sector")
        audited["mode"] = holding.get("mode") or "core"
        corrected = (audited["classification"].get("sector")
                     if audited["classification"].get("confidence") == "HIGH" else None)
        legacy_core_row = (core_ig_qs.enabled(cfg)
                           and str(holding.get("mode") or "core").lower() == "core")
        if (apply_high_confidence and not legacy_core_row and corrected
                and corrected != holding.get("sector")):
            conn.execute("UPDATE holdings SET sector=? WHERE ticker=?", (corrected, ticker))
            item = {
                "ticker": ticker, "issuer_id": audited["identity"].get("issuer_id"),
                "old_sector": holding.get("sector"), "new_sector": corrected,
                "classification_version": audited["classification"].get(
                    "classification_version") or opportunity_classification.CLASSIFICATION_VERSION,
                "classification_confidence": "HIGH",
                "reason": "canonical high-confidence issuer taxonomy repair",
                "created_at": now,
            }
            conn.execute(
                """INSERT INTO portfolio_taxonomy_reclassifications
                   (ticker,issuer_id,old_sector,new_sector,classification_version,
                    classification_confidence,reason,created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                tuple(item[key] for key in (
                    "ticker", "issuer_id", "old_sector", "new_sector",
                    "classification_version", "classification_confidence", "reason", "created_at",
                )),
            )
            corrections.append(item)
        holding_audit.append(audited)
    conn.commit()

    placeholders = ",".join("?" for _ in ACTIVE_WATCH_STATUSES)
    active_symbols = {str(row["ticker"]).upper() for row in conn.execute(
        f"SELECT ticker FROM armed_watch WHERE status IN ({placeholders})",
        ACTIVE_WATCH_STATUSES,
    ).fetchall()}
    active_symbols.update(str(row["ticker"]).upper() for row in conn.execute(
        "SELECT ticker FROM trade_signals WHERE status='pending' AND mode IN ('core','opportunity')"
    ).fetchall())
    holding_symbols = {str(row["ticker"]).upper() for row in holding_rows}
    active_audit = [_classify_one(cfg, conn, ticker, force=True)
                    for ticker in sorted(active_symbols - holding_symbols)]

    counts = {key: 0 for key in (
        "HIGH_CONFIDENCE_OK", "REVIEW_REQUIRED", "CONFLICT", "UNRESOLVED",
    )}
    seen_issuers: set[str] = set()
    duplicate_listings = 0
    for security in db.global_discovery_securities(
            conn, eligible_only=True, limit=universe_limit):
        issuer_id = str(security.get("issuer_id") or security.get("canonical_id")
                        or security.get("ticker"))
        if issuer_id in seen_issuers:
            duplicate_listings += 1
            continue
        seen_issuers.add(issuer_id)
        canonical = db.issuer_classification(conn, issuer_id)
        if canonical and canonical.get("conflicts"):
            repaired = _classify_one(
                cfg, conn, str(security.get("ticker") or ""), force=True
            )
            canonical = repaired.get("classification") or canonical
        if canonical:
            if canonical.get("conflicts"):
                counts["CONFLICT"] += 1
            elif canonical.get("confidence") == "HIGH" and canonical.get("sector"):
                counts["HIGH_CONFIDENCE_OK"] += 1
            elif canonical.get("status") in {"AVAILABLE", "CONFLICT"}:
                counts["REVIEW_REQUIRED"] += 1
            else:
                counts["UNRESOLVED"] += 1
            continue
        sector = cfg.sector_of(str(security.get("ticker") or ""))
        if sector:
            counts["HIGH_CONFIDENCE_OK"] += 1
        else:
            counts["UNRESOLVED"] += 1

    values = _holding_values(holding_rows, provider)
    before = _exposures(holding_audit, values, use_canonical=False)
    after = _exposures(holding_audit, values, use_canonical=True)
    return {
        "status": "ok", "as_of": now,
        "holdings": holding_audit, "holding_corrections": corrections,
        "active_recommendations": active_audit,
        "universe": {"unique_issuers": len(seen_issuers),
                     "duplicate_listings_deduped": duplicate_listings, **counts},
        "portfolio_exposure_before": before,
        "portfolio_exposure_after": after,
        "target_economic_cluster_pct": _target_cluster_exposure(cfg),
        "opportunity_sleeve_excluded_usd": round(sum(
            values.get(str(row["ticker"]).upper(), 0.0)
            for row in holding_audit
            if str(row.get("mode") or "core").lower() == "opportunity"
        ), 2),
        "core_targets_changed": False, "automatic_trades": 0,
    }
