"""CORE v3.3 AI-cycle overlays and new-capital priority policy.

The overlay is informational and downgrade-only for AI-buildout purchases. It
never mutates target weights, emits a sale, or places an order.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from services import db, issuer_identity


TIER_A = "AI_CAPEX_TIER_A_DIRECT"
TIER_B = "AI_CAPEX_TIER_B_INFRASTRUCTURE"
AI_SECURITY = "AI_SECURITY_BENEFICIARY"
TIER_C = "AI_PRODUCTIVITY_TIER_C"
NON_AI = "NON_AI_OTHER"
MIGRATION_SETTING = "core_strategy_migration:3.3"


def settings(cfg: Any) -> dict[str, Any]:
    return dict((getattr(cfg, "core_strategy_cfg", {}) or {}).get("ai_cycle") or {})


def validate_targets(cfg: Any) -> float:
    total = round(sum(float(value or 0.0) for value in cfg.target_allocations.values()), 10)
    if total != 100.0:
        raise ValueError(f"CORE target allocations must equal 100, got {total:g}")
    return total


def _revalidate_migrated_queues(cfg: Any, conn: Any, migration: dict[str, Any]) -> None:
    """Invalidate stale instrument selections after a strategy migration.

    A CORE queue represents undeployed sector capital, never a standing order.
    When a migration changes its eligible instrument set, retaining the old
    ticker would be misleading.  Preserve the sector-level capital intent and
    all alert rows, but require the next portfolio-manager pass to select a
    fresh, allowed instrument from current data.
    """
    marker_key = f"{MIGRATION_SETTING}:queue_revalidated"
    migration_was_revalidated = bool(db.get_setting(conn, marker_key))
    sectors = [str(value) for value in (migration.get("queue_revalidation_sectors") or [])
               if str(value).strip()]
    if not sectors:
        db.set_setting(conn, marker_key, "not_required")
        return

    from services import core_strategy

    def preferred_universe(sector: str) -> list[str]:
        policy = core_strategy.sector_policy(cfg, sector)
        values = [
            str(value).upper()
            for key in (
                "core_default", "default_alternatives", "conviction_upgrades",
                "strategic_satellites",
            )
            for value in (policy.get(key) or [])
        ]
        return list(dict.fromkeys(values))

    def saved_universe(row: Any) -> list[str]:
        try:
            values = json.loads(row["preferred_universe_json"] or "[]")
        except (TypeError, ValueError, json.JSONDecodeError):
            values = []
        return list(dict.fromkeys(
            str(value).upper() for value in values if str(value).strip()
        ))

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    stale_tickers: set[str] = set()
    revalidated_sectors: list[str] = []
    for sector in sectors:
        queued = conn.execute(
            """SELECT ticker, preferred_universe_json
               FROM core_accumulation_queue WHERE sector=?""", (sector,)
        ).fetchone()
        expected_universe = preferred_universe(sector)
        profile_mismatch = bool(
            queued is not None
            and saved_universe(queued) != expected_universe
        )
        # Initial migration clears every inherited queue.  On later runs, only
        # clear a queue written from an old strategy profile.  This protects
        # against a long-lived worker with stale in-memory configuration
        # resurrecting a legacy instrument after the one-time migration.
        if migration_was_revalidated and not profile_mismatch:
            continue
        if queued and queued["ticker"]:
            stale_tickers.add(str(queued["ticker"]).upper())
        for position in db.get_holdings(conn, include_zero=False):
            if (str(position["sector"] or "") == sector
                    and str(position["mode"] or "core").lower() == "core"
                    and float(position["quantity"] or 0.0) > 0
                    and core_strategy.asset_role(cfg, str(position["ticker"]), sector)
                    == core_strategy.MONITORING_ONLY):
                stale_tickers.add(str(position["ticker"]).upper())
        conn.execute(
            """UPDATE core_accumulation_queue
               SET ticker=NULL, status='WAITING', recommended_now_usd=0,
                   planned_tranche_usd=0, queued_tranche_usd=0,
                   decision='REVALIDATION_REQUIRED',
                   preferred_universe_json=?,
                   previous_preferred_ticker=COALESCE(ticker, previous_preferred_ticker),
                   intent_reason=?, updated_at=?
               WHERE sector=?""",
            (json.dumps(expected_universe),
             "strategy migration requires fresh ETF selection", now, sector),
        )
        revalidated_sectors.append(sector)

    if stale_tickers:
        placeholders = ",".join("?" for _ in stale_tickers)
        params = [now, *sorted(stale_tickers)]
        conn.execute(
            f"""UPDATE alerts
                SET outcome='ignored', outcome_updated_at=?,
                    message=message || ' [superseded by current CORE strategy migration]'
                WHERE outcome='pending'
                  AND alert_type IN ('starter_buy','add_to_underweight')
                  AND ticker IN ({placeholders})""",
            params,
        )
        conn.execute(
            f"""UPDATE portfolio_alerts
                SET status='RESOLVED',
                    message=message || ' [superseded by current CORE strategy migration]'
                WHERE status='OPEN' AND category='ADD_REVIEW'
                  AND ticker IN ({placeholders})""",
            sorted(stale_tickers),
        )
    # Once every queue records the current policy fingerprint this function is
    # read-only.  Do not turn each scheduled CORE review into a database write
    # merely to refresh a migration timestamp.
    if revalidated_sectors or not migration_was_revalidated:
        conn.commit()
        db.set_setting(conn, marker_key, json.dumps({
            "revalidated_at": now, "sectors": revalidated_sectors,
            "stale_tickers": sorted(stale_tickers),
        }, sort_keys=True))


def persist_migration(cfg: Any, conn: Any) -> dict[str, Any]:
    validate_targets(cfg)
    migration = dict((getattr(cfg, "core_strategy_cfg", {}) or {}).get("migration") or {})
    payload = {
        **migration,
        "strategy_version": str((getattr(cfg, "core_strategy_cfg", {}) or {}).get("version")),
        "persisted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "automatic_sales": 0,
        "automatic_trades": 0,
    }
    existing = db.get_setting(conn, MIGRATION_SETTING)
    if existing:
        try:
            stored = json.loads(existing)
            _revalidate_migrated_queues(cfg, conn, migration)
            return stored
        except (TypeError, ValueError):
            pass
    db.set_setting(conn, MIGRATION_SETTING, json.dumps(payload, sort_keys=True))
    _revalidate_migrated_queues(cfg, conn, migration)
    return payload


def _fallback_clusters(sector: str | None) -> list[str]:
    return {
        "ai_semiconductors": [TIER_A],
        "energy_nuclear_grid_datacenters": [TIER_B],
        "defense_aerospace": [TIER_B],
        "cybersecurity": [AI_SECURITY],
        "critical_minerals_copper_uranium": [TIER_B],
        "robotics_physical_automation": [TIER_B],
        "ai_productivity_tier_c": [TIER_C],
        "technology_users_outside_software": [TIER_C],
    }.get(str(sector or ""), [NON_AI])


def _configured_fund_classification(cfg: Any, ticker: str) -> dict[str, Any] | None:
    """Use the same declarative fund profile in offline/dry-run overlays.

    Production normally reads the persisted canonical classification.  This
    fallback keeps a report or replay deterministic before a database is
    available, avoiding a return to broad sector-level assumptions.
    """
    taxonomy = (getattr(cfg, "strategy", {}) or {}).get("issuer_taxonomy", {}) or {}
    profiles = taxonomy.get("fund_classifications") or {}
    profile = profiles.get(str(ticker or "").upper())
    if not isinstance(profile, dict):
        return None
    return {
        "issuer_id": ticker,
        "sector": profile.get("sector"),
        "primary_theme": profile.get("primary_theme"),
        "economic_clusters": list(profile.get("economic_clusters") or []),
        "classification_confidence": profile.get("confidence") or "MEDIUM",
        "classification_version": "configured_fund_profile",
    }


def _classification(cfg: Any, conn: Any | None, ticker: str, sector: str | None) -> dict[str, Any]:
    if conn is not None:
        try:
            resolution = issuer_identity.resolve(conn, ticker, cfg=cfg)
            issuer_id = resolution.get("issuer_id")
            canonical = db.issuer_classification(conn, str(issuer_id)) if issuer_id else None
            if canonical:
                return {
                    "issuer_id": issuer_id,
                    "sector": canonical.get("sector") or sector,
                    "primary_theme": canonical.get("primary_theme"),
                    "economic_clusters": list(canonical.get("economic_clusters") or []),
                    "classification_confidence": canonical.get("confidence"),
                    "classification_version": canonical.get("classification_version"),
                }
        except Exception:
            pass
    configured_fund = _configured_fund_classification(cfg, ticker)
    if configured_fund is not None:
        return configured_fund
    return {
        "issuer_id": ticker, "sector": sector, "primary_theme": None,
        "economic_clusters": _fallback_clusters(sector),
        "classification_confidence": "FALLBACK",
        "classification_version": None,
    }


def sensitivity(cfg: Any, *, sector: str | None, theme: str | None = None,
                ticker: str | None = None) -> float:
    policy = settings(cfg)
    by_asset = policy.get("asset_sensitivity") or {}
    by_theme = policy.get("theme_sensitivity") or {}
    by_sector = policy.get("sector_sensitivity") or {}
    raw = by_asset.get(str(ticker or "").upper()) if ticker else None
    if raw is None:
        raw = by_theme.get(str(theme)) if theme else None
    if raw is None:
        raw = by_sector.get(str(sector), 0.0)
    return max(0.0, min(float(raw or 0.0), 100.0))


def candidate_context(cfg: Any, ticker: str, sector: str | None,
                      conn: Any | None = None) -> dict[str, Any]:
    """Return the issuer-aware AI-cycle context for one prospective addition.

    A broad sector can contain instruments with materially different economic
    dependence on hyperscaler spending.  This context deliberately keeps the
    candidate's own sensitivity separate from the portfolio's gross Tier-B
    reporting bucket, so a copper, defense, or uranium fund is never treated
    as the entire AI-capex cluster.
    """
    classification = _classification(cfg, conn, ticker, sector)
    clusters = list(classification.get("economic_clusters") or _fallback_clusters(
        classification.get("sector")
    ))
    role = TIER_A if TIER_A in clusters else TIER_C if TIER_C in clusters else \
        AI_SECURITY if AI_SECURITY in clusters else TIER_B if TIER_B in clusters else NON_AI
    pct_sensitivity = sensitivity(
        cfg, ticker=ticker, sector=classification.get("sector"),
        theme=classification.get("primary_theme")
    )
    return {
        "issuer_id": classification.get("issuer_id"),
        "sector": classification.get("sector") or sector,
        "primary_theme": classification.get("primary_theme"),
        "economic_clusters": clusters,
        "cycle_role": role,
        "ai_capex_sensitivity": round(pct_sensitivity, 1),
        "classification_confidence": classification.get("classification_confidence"),
        "classification_version": classification.get("classification_version"),
    }


def portfolio_overlay(cfg: Any, state: Any, conn: Any | None = None) -> dict[str, Any]:
    """Calculate mutually exclusive cycle roles plus effective sensitivity."""
    validate_targets(cfg)
    core_nav = max(float(getattr(state, "core_nav", 0.0) or 0.0), 0.0)
    bucket_values = {TIER_A: 0.0, TIER_B: 0.0, AI_SECURITY: 0.0, TIER_C: 0.0, NON_AI: 0.0}
    effective_value = 0.0
    positions: list[dict[str, Any]] = []
    for position in getattr(state, "positions", []) or []:
        if str(getattr(position, "mode", "core") or "core").lower() != "core":
            continue
        if not bool(getattr(position, "priced", False)):
            continue
        value = max(float(getattr(position, "market_value", 0.0) or 0.0), 0.0)
        ticker = str(getattr(position, "ticker", "") or "").upper()
        context = candidate_context(cfg, ticker, getattr(position, "sector", None), conn)
        # One accounting role per position prevents overlay double-counting.
        role = str(context["cycle_role"])
        pct_sensitivity = float(context["ai_capex_sensitivity"])
        bucket_values[role] += value
        effective_value += value * pct_sensitivity / 100.0
        positions.append({
            "ticker": ticker, "issuer_id": context.get("issuer_id"),
            "sector": context.get("sector"), "cycle_role": role,
            "market_value_usd": round(value, 2),
            "ai_capex_sensitivity": round(pct_sensitivity, 1),
            "classification_confidence": context.get("classification_confidence"),
            "classification_version": context.get("classification_version"),
        })
    cash_value = max(float(getattr(state, "core_nav", 0.0) or 0.0) - sum(
        row["market_value_usd"] for row in positions
    ), 0.0)
    bucket_values[NON_AI] += cash_value

    def pct(value: float) -> float:
        return round(value / core_nav * 100.0, 2) if core_nav else 0.0

    policy = settings(cfg)
    direct = pct(bucket_values[TIER_A])
    effective = pct(effective_value)
    direct_preferred = float(policy.get("direct_tier_a_preferred_max_pct", 20) or 20)
    direct_hard = float(policy.get("direct_tier_a_hard_review_pct", 25) or 25)
    effective_preferred = float(policy.get("effective_ai_capex_preferred_max_pct", 30) or 30)
    effective_hard = float(policy.get("effective_ai_capex_hard_review_pct", 35) or 35)
    if direct >= direct_hard or effective >= effective_hard:
        status = "HARD_REVIEW"
    elif direct >= direct_preferred or effective >= effective_preferred:
        status = "SOFT_REVIEW"
    else:
        status = "WITHIN_GUIDELINE"
    output = {
        "tier_a_direct_pct": direct,
        "tier_b_gross_pct": pct(bucket_values[TIER_B]),
        "ai_security_beneficiary_pct": pct(bucket_values[AI_SECURITY]),
        "effective_ai_capex_pct": effective,
        "tier_c_productivity_pct": pct(bucket_values[TIER_C]),
        "non_ai_pct": pct(bucket_values[NON_AI]),
        "core_denominator_usd": round(core_nav, 2),
        "opportunity_sleeve_excluded_usd": round(
            float(getattr(state, "opportunity_value", 0.0) or 0.0), 2
        ),
        "cash_in_non_ai_usd": round(cash_value, 2),
        "bucket_sum_pct": round(
            sum(bucket_values.values()) / core_nav * 100.0, 2
        ) if core_nav else 0.0,
        "status": status,
        "preferred_limits": {"tier_a_pct": direct_preferred,
                             "effective_ai_capex_pct": effective_preferred},
        "hard_review_levels": {"tier_a_pct": direct_hard,
                               "effective_ai_capex_pct": effective_hard},
        "positions": positions,
        "allocation_counted_once": True,
        "automatic_sales": 0,
        "automatic_trades": 0,
    }
    return output


def new_capital_priority(cfg: Any, sector: str | None,
                         overlay: dict[str, Any] | None,
                         *, actual_pct: float = 0.0,
                         target_pct: float = 0.0) -> dict[str, Any]:
    """Return a bounded multiplier for new capital only."""
    data = overlay or {}
    policy = settings(cfg)
    multiplier = 1.0
    action = "NORMAL_PRIORITY"
    reason = "AI-cycle exposure is within the configured new-capital policy"
    ai_buildout = set((getattr(cfg, "correlation_guardrail", {}) or {}).get(
        "ai_capex_cluster", []) or [])
    new_buy_brake_sectors = set(policy.get("new_buy_brake_sectors") or ai_buildout)
    if sector in new_buy_brake_sectors:
        near = float(policy.get("near_cap_buffer_pct", 2) or 2)
        direct = float(data.get("tier_a_direct_pct") or 0.0)
        effective = float(data.get("effective_ai_capex_pct") or 0.0)
        direct_pref = float(policy.get("direct_tier_a_preferred_max_pct", 20) or 20)
        effective_pref = float(policy.get("effective_ai_capex_preferred_max_pct", 30) or 30)
        if str(data.get("status")) == "HARD_REVIEW":
            multiplier = float(policy.get("hard_review_new_buy_multiplier", 0.5) or 0.5)
            action = "REBALANCE_REVIEW"
            reason = "effective AI-capex exposure is at a hard review level; slow new buildout buys"
        elif direct >= direct_pref - near or effective >= effective_pref - near:
            multiplier = float(policy.get("near_cap_new_buy_multiplier", 0.75) or 0.75)
            action = "SLOWER_ADD"
            reason = "AI-capex exposure is near its preferred ceiling"
    elif sector in {"ai_productivity_tier_c", "technology_users_outside_software"} \
            and actual_pct < target_pct:
        multiplier = float(policy.get("tier_c_underweight_multiplier", 1.05) or 1.05)
        action = "UNDERWEIGHT_PRIORITY"
        reason = "AI-productivity exposure is underweight and diversifies the AI economic cycle"
    return {
        "multiplier": round(max(0.0, min(multiplier, 1.10)), 2),
        "action": action, "reason": reason,
        "automatic_sale": False,
    }
