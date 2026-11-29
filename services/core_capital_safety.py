"""Capital-safety invariants for manual CORE recommendations.

This module is deliberately deterministic.  It defines the maximum risk the
portfolio manager may recommend; timing, pacing, queues and LLM reviews may
only reduce that amount.  Nothing here records or executes a trade.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from typing import Any

from services import core_strategy


THESIS_STATUSES = {"ALIVE", "WATCH", "DAMAGED", "BROKEN", "UNKNOWN"}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def canonical_thesis_status(value: Any) -> str:
    status = str(value or "UNKNOWN").strip().upper()
    aliases = {
        "RISK": "BROKEN",
        "WEAKENING": "DAMAGED",
        "NEEDS_REVIEW": "WATCH",
        "REVIEW": "WATCH",
        "HOLD": "ALIVE",
    }
    status = aliases.get(status, status)
    return status if status in THESIS_STATUSES else "UNKNOWN"


def _json(value: Any, default: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def _latest_persisted_thesis(conn, ticker: str) -> dict[str, Any] | None:
    try:
        row = conn.execute(
            "SELECT * FROM core_thesis_status WHERE ticker=? ORDER BY assessed_at DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
    except Exception:
        return None
    return dict(row) if row else None


def resolve_thesis_status(
    conn, cfg, ticker: str, *, sector: str | None = None,
    asset_kind: str | None = None, role: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return one canonical thesis status without guessing missing evidence."""
    now = now or datetime.now()
    ticker = ticker.upper()
    role = role or core_strategy.asset_role(cfg, ticker, sector, asset_kind)
    etf = str(asset_kind or "").lower() == "etf" or role in {
        core_strategy.CORE_DEFAULT, core_strategy.DEFAULT_ALTERNATIVE,
    }
    if etf:
        return {
            "ticker": ticker, "status": "ALIVE",
            "reason": "eligible diversified CORE fund; company thesis gate not required",
            "source": "core_strategy_fund_eligibility", "assessed_at": now.isoformat(),
            "freshness": "CURRENT", "material_events": [],
        }

    ttl_hours = float(
        getattr(cfg, "agent_system_cfg", {}).get("cache_ttl_hours", {}).get(
            "core_thesis_monitor", 168
        ) or 168
    )
    persisted = _latest_persisted_thesis(conn, ticker) if conn is not None else None
    if persisted:
        try:
            assessed = datetime.fromisoformat(str(persisted.get("assessed_at")))
            fresh = now - assessed <= timedelta(hours=ttl_hours)
        except (TypeError, ValueError):
            fresh = False
        if fresh:
            return {
                "ticker": ticker,
                "status": canonical_thesis_status(persisted.get("status")),
                "reason": persisted.get("reason") or "persisted thesis review",
                "source": persisted.get("source") or "core_thesis_status",
                "assessed_at": persisted.get("assessed_at"),
                "freshness": "CURRENT",
                "material_events": _json(persisted.get("material_events_json"), []),
            }

    if conn is None:
        return {
            "ticker": ticker, "status": "UNKNOWN", "reason": "thesis storage unavailable",
            "source": "unavailable", "assessed_at": None, "freshness": "UNAVAILABLE",
            "material_events": [],
        }
    try:
        thesis = conn.execute(
            "SELECT * FROM investment_thesis WHERE ticker=?", (ticker,)
        ).fetchone()
    except Exception:
        thesis = None
    if thesis is None:
        return {
            "ticker": ticker, "status": "UNKNOWN",
            "reason": "no current structured investment thesis",
            "source": "investment_thesis", "assessed_at": None,
            "freshness": "MISSING", "material_events": [],
        }

    invalidations = [str(x).strip().lower() for x in
                     _json(thesis["invalidation_conditions_json"], []) if str(x).strip()]
    monitoring = [str(x).strip().lower() for x in
                  _json(thesis["monitoring_keywords_json"], []) if str(x).strip()]
    if not invalidations and not monitoring:
        return {
            "ticker": ticker, "status": "UNKNOWN",
            "reason": "structured thesis has no machine-checkable conditions",
            "source": "investment_thesis", "assessed_at": thesis["updated_at"],
            "freshness": "INCOMPLETE", "material_events": [],
        }
    since = (now - timedelta(days=7)).isoformat(timespec="seconds")
    rows = conn.execute(
        """SELECT headline,sentiment,relevance,published_at FROM news_items
           WHERE ticker=? AND COALESCE(created_at,published_at)>=?
           ORDER BY COALESCE(relevance,0) DESC,id DESC LIMIT 30""",
        (ticker, since),
    ).fetchall()
    broken: list[str] = []
    damaged: list[str] = []
    events: list[dict[str, Any]] = []
    for row in rows:
        headline = str(row["headline"] or "")
        lowered = headline.lower()
        invalidation_hits = [condition for condition in invalidations if condition in lowered]
        monitoring_hits = [keyword for keyword in monitoring if keyword in lowered]
        if invalidation_hits:
            broken.extend(invalidation_hits)
        if monitoring_hits and str(row["sentiment"] or "").lower() == "negative":
            damaged.extend(monitoring_hits)
        if invalidation_hits or monitoring_hits:
            events.append({"headline": headline, "published_at": row["published_at"]})
    if broken:
        status, reason = "BROKEN", "material news matched thesis invalidation conditions"
    elif damaged:
        status, reason = "DAMAGED", "negative material news matched thesis monitoring conditions"
    else:
        status, reason = "ALIVE", "no deterministic thesis deterioration found"
    return {
        "ticker": ticker, "status": status, "reason": reason,
        "source": "deterministic_thesis_check", "assessed_at": now.isoformat(),
        "freshness": "CURRENT", "material_events": events[:5],
    }


def thesis_gate(status: Any, role: str, cfg) -> dict[str, Any]:
    status = canonical_thesis_status(status)
    conviction = role in {core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}
    manager_cfg = core_strategy.settings(cfg).get("portfolio_manager", {}) or {}
    damaged_fraction = max(min(_number(manager_cfg.get("damaged_thesis_max_fraction"), 0.25), 1), 0)
    watch_fraction = max(min(_number(manager_cfg.get("watch_thesis_max_fraction"), 0.5), 1), 0)
    if status == "BROKEN":
        return {"allowed": False, "multiplier": 0.0, "decision": "THESIS_REVIEW",
                "reason": "BROKEN thesis blocks additional CORE capital"}
    if status == "UNKNOWN" and conviction:
        return {"allowed": False, "multiplier": 0.0, "decision": "SAFETY_REVIEW",
                "reason": "critical thesis is UNKNOWN for a conviction purchase"}
    if status == "DAMAGED":
        return {"allowed": True, "multiplier": damaged_fraction, "decision": "REVIEW",
                "reason": "DAMAGED thesis limits the normal tranche"}
    if status == "WATCH":
        return {"allowed": True, "multiplier": watch_fraction, "decision": "WATCH",
                "reason": "WATCH thesis status reduces the normal tranche"}
    return {"allowed": True, "multiplier": 1.0, "decision": "ALLOW",
            "reason": "thesis gate passed"}


def _max_addition_for_weight(book: float, current_value: float, cap_pct: float) -> float:
    cap = max(min(cap_pct / 100.0, 0.999999), 0.0)
    if cap <= 0:
        return 0.0
    if book <= 0:
        return 0.0
    return max((cap * book - current_value) / (1.0 - cap), 0.0)


def cash_reserve_status(*, cash_balance_usd: float, core_nav_usd: float,
                        minimum_cash_reserve_pct: float | None,
                        ledger_configured: bool) -> dict[str, Any]:
    """State the cash-reserve prerequisite for additional CORE capital.

    A zero balance with no ledger row is not evidence that the broker account
    has no cash; it is an unverified portfolio input.  Treating it as either
    available or unavailable would be an invention.  Until the user syncs the
    balance, new CORE capital is therefore held for review rather than sized.
    """
    balance = max(_number(cash_balance_usd), 0.0)
    nav = max(_number(core_nav_usd), 0.0)
    if minimum_cash_reserve_pct is None:
        return {
            "status": "NOT_CONFIGURED", "capital_permitted": True,
            "tracked_cash_usd": round(balance, 2), "core_nav_usd": round(nav, 2),
            "current_cash_pct": round(balance / nav * 100.0, 2) if nav else 0.0,
            "minimum_cash_reserve_pct": None, "required_cash_usd": 0.0,
            "shortfall_usd": 0.0,
            "reason": "no minimum cash-reserve policy was supplied",
        }

    required_pct = max(min(_number(minimum_cash_reserve_pct), 100.0), 0.0)
    current_pct = balance / nav * 100.0 if nav else 0.0
    required_cash = nav * required_pct / 100.0
    shortfall = max(required_cash - balance, 0.0)
    if not ledger_configured:
        status = "UNVERIFIED"
        permitted = False
        reason = "cash ledger has not been synchronized with the broker balance"
    elif balance + 0.005 < required_cash:
        status = "BELOW_MINIMUM"
        permitted = False
        reason = "tracked cash is below the active minimum reserve"
    else:
        status = "COMPLIANT"
        permitted = True
        reason = "tracked cash meets the active minimum reserve"
    return {
        "status": status, "capital_permitted": permitted,
        "tracked_cash_usd": round(balance, 2), "core_nav_usd": round(nav, 2),
        "current_cash_pct": round(current_pct, 2),
        "minimum_cash_reserve_pct": round(required_pct, 2),
        "required_cash_usd": round(required_cash, 2),
        "shortfall_usd": round(shortfall, 2), "reason": reason,
    }


@dataclass
class ProjectedCaps:
    max_safe_amount_usd: float
    sector_cap_amount_usd: float
    position_cap_amount_usd: float | None
    cluster_cap_amount_usd: float | None
    asset_cluster_cap_amount_usd: float | None
    conviction_cap_amount_usd: float | None
    binding_cap: str
    starter_constraint: bool
    errors: list[str]


def projected_caps(cfg, candidate: dict[str, Any], plan: dict[str, Any], guardrail=None) -> ProjectedCaps:
    """Calculate the largest addition that keeps the projected CORE state safe."""
    book = max(_number(candidate.get("core_book_market_value")), 0.0)
    current_sector = max(_number(plan.get("current_market_value_usd")), 0.0)
    current_ticker = max(_number(candidate.get("core_ticker_market_value")), 0.0)
    target_pct = max(_number(plan.get("target_pct")), 0.0)
    ticker = str(candidate.get("ticker") or "").upper()
    role = str(candidate.get("core_policy_role") or core_strategy.asset_role(
        cfg, ticker, candidate.get("sector"), candidate.get("asset_kind")
    ))
    manager_cfg = core_strategy.settings(cfg).get("portfolio_manager", {}) or {}
    risk_rules = getattr(cfg, "strategy", {}).get("risk_rules", {}) or {}
    errors: list[str] = []

    sector_cap = _max_addition_for_weight(book, current_sector, target_pct)
    limits: list[tuple[str, float]] = [("sector_cap", sector_cap)]

    position_cap: float | None = None
    individual = role in {core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}
    if individual:
        cap_pct = _number(risk_rules.get("max_single_core_stock_weight"), 7.0)
        ticker_caps = risk_rules.get("ticker_max_core_weight_pct", {}) or {}
        if ticker in {str(key).upper() for key in ticker_caps}:
            configured = next(value for key, value in ticker_caps.items() if str(key).upper() == ticker)
            cap_pct = min(cap_pct, _number(configured, cap_pct))
        position_cap = _max_addition_for_weight(book, current_ticker, cap_pct)
        limits.append(("position_cap", position_cap))

    # The legacy sector aggregate is intentionally not a capital cap.  It is
    # still reported for diagnostics, but a 5%-sensitivity defense fund must
    # not receive the same capacity treatment as a 90%-sensitivity chip fund.
    # Candidate-sensitive effective exposure is a downgrade-only overlay in
    # ``core_ai_cycle``; named asset clusters below remain hard caps.
    cluster_cap: float | None = None
    cluster_cfg = getattr(cfg, "correlation_guardrail", {}) or {}

    asset_cluster_cap: float | None = None
    current_clusters = candidate.get("core_asset_cluster_market_values") or {}
    asset_caps = cluster_cfg.get("asset_cluster_caps_pct", {}) or {}
    for name, cluster in (cluster_cfg.get("asset_clusters", {}) or {}).items():
        members = {str(value).upper() for value in (cluster.get("members") or [])}
        if ticker not in members or name not in asset_caps:
            continue
        allowed = _max_addition_for_weight(
            book, _number(current_clusters.get(name)), _number(asset_caps.get(name))
        )
        asset_cluster_cap = allowed if asset_cluster_cap is None else min(asset_cluster_cap, allowed)
    if asset_cluster_cap is not None:
        limits.append(("asset_cluster_cap", asset_cluster_cap))

    conviction_cap: float | None = None
    if role == core_strategy.CONVICTION_UPGRADE:
        policy = core_strategy.sector_policy(cfg, str(candidate.get("sector") or ""))
        share_pct = _number(
            policy.get("max_upgrade_share_pct"),
            _number(manager_cfg.get("conviction_replacement_max_pct"), 30.0),
        )
        share = max(min(share_pct / 100.0, 0.99), 0.0)
        current_conviction = max(_number(candidate.get("core_conviction_sector_market_value")), 0.0)
        conviction_cap = max(
            (share * current_sector - current_conviction) / (1.0 - share), 0.0
        ) if share > 0 else 0.0
        limits.append(("conviction_cap", conviction_cap))

    binding, maximum = min(limits, key=lambda row: row[1])
    starter = bool(book <= 0 or target_pct / 100.0 * book < _number(
        manager_cfg.get("minimum_executed_tranche_usd"), 5.0
    ))
    if book <= 0:
        maximum = min(
            _number(manager_cfg.get("empty_portfolio_starter_usd"), 5.0),
            max(_number(plan.get("cycle_tranche_usd")), 0.0),
        )
        binding = "empty_portfolio_starter"
        starter = True
    if maximum <= 0:
        errors.append(f"no projected capacity remains under {binding}")
    return ProjectedCaps(
        max_safe_amount_usd=round(max(maximum, 0.0), 2),
        sector_cap_amount_usd=round(sector_cap, 2),
        position_cap_amount_usd=None if position_cap is None else round(position_cap, 2),
        cluster_cap_amount_usd=None if cluster_cap is None else round(cluster_cap, 2),
        asset_cluster_cap_amount_usd=(None if asset_cluster_cap is None else round(asset_cluster_cap, 2)),
        conviction_cap_amount_usd=None if conviction_cap is None else round(conviction_cap, 2),
        binding_cap=binding, starter_constraint=starter, errors=errors,
    )


def projected_state(candidate: dict[str, Any], plan: dict[str, Any], amount: float,
                    guardrail=None) -> dict[str, float]:
    amount = max(_number(amount), 0.0)
    book = max(_number(candidate.get("core_book_market_value")), 0.0)
    denominator = book + amount
    current_sector = max(_number(plan.get("current_market_value_usd")), 0.0)
    current_ticker = max(_number(candidate.get("core_ticker_market_value")), 0.0)
    cluster_pct = _number(getattr(guardrail, "combined_weight", 0.0))
    cluster_value = cluster_pct / 100.0 * book
    cluster_sectors = set(getattr(guardrail, "cluster", []) or [])
    adds_to_cluster = str(candidate.get("sector") or "") in cluster_sectors
    projected_cluster_value = cluster_value + amount if adds_to_cluster else cluster_value
    overlay = candidate.get("ai_cycle_overlay") or {}
    effective_before_pct = _number(overlay.get("effective_ai_capex_pct"))
    effective_before_value = effective_before_pct / 100.0 * book
    candidate_sensitivity = max(min(_number(candidate.get("ai_capex_sensitivity")), 100.0), 0.0)
    effective_after_value = effective_before_value + amount * candidate_sensitivity / 100.0
    return {
        "core_nav_after_usd": round(denominator, 2),
        "sector_weight_after_pct": round((current_sector + amount) / denominator * 100, 2) if denominator else 0.0,
        "position_weight_after_pct": round((current_ticker + amount) / denominator * 100, 2) if denominator else 0.0,
        # Kept only for historical report compatibility.  It is not a capital
        # gate and is explicitly labelled legacy by the CORE presentation.
        "legacy_broad_cluster_weight_after_pct": round(projected_cluster_value / denominator * 100, 2) if denominator else 0.0,
        "cluster_weight_after_pct": round(projected_cluster_value / denominator * 100, 2) if denominator else 0.0,
        "effective_ai_capex_before_pct": round(effective_before_pct, 2),
        "candidate_ai_capex_sensitivity": round(candidate_sensitivity, 1),
        "candidate_incremental_effective_ai_capex_usd": round(
            amount * candidate_sensitivity / 100.0, 2
        ),
        "effective_ai_capex_after_pct": round(
            effective_after_value / denominator * 100, 2
        ) if denominator else 0.0,
    }


def global_risk_envelope(local_amount: float, global_policy: dict[str, Any] | None,
                         cfg) -> dict[str, Any]:
    manager_cfg = core_strategy.settings(cfg).get("portfolio_manager", {}) or {}
    missing = (
        not global_policy
        or not isinstance(global_policy.get("policy"), dict)
        or str(global_policy.get("status") or "").upper() in {
            "NO_SNAPSHOT", "DATA_UNAVAILABLE"
        }
    )
    if missing:
        multiplier = max(min(_number(
            manager_cfg.get("missing_global_risk_multiplier"), 0.5
        ), 1.0), 0.0)
        return {
            "regime": "DATA_UNAVAILABLE", "multiplier": multiplier,
            "maximum_amount_usd": round(max(local_amount, 0.0) * multiplier, 2),
            "data_status": "UNAVAILABLE",
        }
    regime = str(global_policy.get("market_regime") or "DATA_DEGRADED").upper()
    multiplier = max(min(_number(
        (global_policy.get("policy") or {}).get("core_dca_multiplier"), 0.5
    ), 1.0), 0.0)
    return {
        "regime": regime, "multiplier": multiplier,
        "maximum_amount_usd": round(max(local_amount, 0.0) * multiplier, 2),
        "data_status": str(global_policy.get("data_status") or "AVAILABLE").upper(),
    }


def timing_confidence(candidate: dict[str, Any]) -> dict[str, Any]:
    if candidate.get("timing_model") == "short_duration_reserve":
        fresh = (
            candidate.get("price") is not None
            and candidate.get("price_ok") is not False
            and str(candidate.get("data_freshness") or "UNAVAILABLE").upper() == "FRESH"
        )
        return {
            "level": "HIGH" if fresh else "LOW",
            "coverage_pct": 100.0 if fresh else 0.0,
            "missing": [] if fresh else ["fresh_price"],
            "model": "short_duration_reserve",
        }
    required = ("price", "rsi", "ma50", "ma200", "drawdown_pct")
    optional = ("weekly_rsi", "atr")
    present_required = sum(candidate.get(key) is not None for key in required)
    present_optional = sum(candidate.get(key) is not None for key in optional)
    coverage = (present_required + present_optional) / (len(required) + len(optional))
    if present_required < len(required) - 1:
        level = "LOW"
    elif coverage >= 0.85:
        level = "HIGH"
    else:
        level = "MEDIUM"
    missing = [key for key in required + optional if candidate.get(key) is None]
    return {"level": level, "coverage_pct": round(coverage * 100, 1), "missing": missing}
