"""Deterministic CORE v3 ETF-first selection and overlap policy.

This layer only narrows or penalizes CORE candidates. It does not affect the
opportunity/speculative universes and never calls an LLM.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any


CORE_DEFAULT = "core_default"
DEFAULT_ALTERNATIVE = "default_alternative"
CONVICTION_UPGRADE = "conviction_upgrade"
STRATEGIC_SATELLITE = "strategic_satellite"
MONITORING_ONLY = "monitoring_only"
UNCONFIGURED = "unconfigured"


def _upper(values: Iterable[Any] | None) -> set[str]:
    return {str(value).upper().strip() for value in (values or []) if value}


def _get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return getattr(row, key, default)


def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def settings(cfg) -> dict[str, Any]:
    return getattr(cfg, "core_strategy_cfg", {}) or {}


def sector_policy(cfg, sector: str | None) -> dict[str, Any]:
    if not sector:
        return {}
    return settings(cfg).get("sector_policies", {}).get(sector, {}) or {}


def candidate_role(cfg, ticker: str, sector: str | None) -> str | None:
    """Configured economic role used for explanation, never for scoring."""
    roles = sector_policy(cfg, sector).get("candidate_roles") or {}
    return roles.get(str(ticker or "").upper())


def research_overlay(cfg, ticker: str, sector: str | None) -> dict[str, Any]:
    """Return the latest documented research overlay without sizing capital."""
    overlays = sector_policy(cfg, sector).get("research_overlays") or {}
    return dict(overlays.get(str(ticker or "").upper()) or {})


def suballocation_group(cfg, sector: str, ticker: str) -> str | None:
    groups = sector_policy(cfg, sector).get("subgroups") or {}
    ticker = str(ticker or "").upper()
    return next((name for name, members in groups.items()
                 if ticker in _upper(members)), None)


def suballocation_gap_score(cfg, sector: str, ticker: str, positions) -> float | None:
    """Return the instrument subgroup's target-share gap inside one sector."""
    policy = sector_policy(cfg, sector)
    targets = policy.get("suballocation_pct") or {}
    groups = policy.get("subgroups") or {}
    if not targets or not groups:
        return None
    ticker = str(ticker or "").upper()
    group = suballocation_group(cfg, sector, ticker)
    if group is None or group not in targets:
        return None

    sector_total = 0.0
    group_total = 0.0
    group_members = _upper(groups.get(group))
    for position in positions or []:
        mode = str(_get(position, "mode", "core") or "core").lower()
        position_sector = _get(position, "sector")
        position_ticker = str(_get(position, "ticker", "") or "").upper()
        value = _number(_get(position, "market_value")) or 0.0
        if value <= 0:
            value = ((_number(_get(position, "quantity")) or 0.0)
                     * (_number(_get(position, "avg_price")) or 0.0))
        if mode != "core" or position_sector != sector or value <= 0:
            continue
        sector_total += value
        if position_ticker in group_members:
            group_total += value
    actual_share = group_total / sector_total * 100.0 if sector_total > 0 else 0.0
    return round(((_number(targets.get(group)) or 0.0) - actual_share), 4)


def suballocation_allows_add(cfg, sector: str, ticker: str, positions) -> bool:
    """Prevent a full internal sleeve from receiving new CORE capital.

    This applies equally to defaults, alternatives and satellites.  A sector
    can be underweight overall while one of its economic building blocks is
    already above its configured share.  ``None`` means the sector has no
    internal allocation constraint for the given instrument.
    """
    gap = suballocation_gap_score(cfg, sector, ticker, positions)
    return gap is None or gap > 0


def theme_attribution(cfg, ticker: str, sector: str | None) -> dict[str, Any]:
    """Return explanatory themes while preserving one accounting sector.

    A company such as ABB may benefit from both grid investment and industrial
    automation. Those labels enrich review and correlation context, but the
    holding is still counted exactly once under its configured primary sector.
    """
    ticker = str(ticker or "").upper().strip()
    configured = settings(cfg).get("multi_theme_attribution", {}).get(ticker, {}) or {}
    primary = str(configured.get("primary_sector") or sector or "") or None
    themes = list(dict.fromkeys(
        str(value).strip() for value in (configured.get("themes") or []) if value
    ))
    return {
        "primary_sector": primary,
        "themes": themes,
        "allocation_counted_once": True,
    }


def asset_role(cfg, ticker: str, sector: str | None, asset_kind: str | None = None) -> str:
    ticker = str(ticker or "").upper()
    policy = sector_policy(cfg, sector)
    if ticker in _upper(policy.get("core_default")):
        return CORE_DEFAULT
    if ticker in _upper(policy.get("default_alternatives")):
        return DEFAULT_ALTERNATIVE
    if ticker in _upper(policy.get("conviction_upgrades")):
        return CONVICTION_UPGRADE
    if ticker in _upper(policy.get("strategic_satellites")):
        return STRATEGIC_SATELLITE
    if ticker in _upper(policy.get("monitoring_only")):
        return MONITORING_ONLY
    return UNCONFIGURED


def core_asset_allowed(cfg, ticker: str, sector: str, asset_kind: str | None = None) -> bool:
    return asset_role(cfg, ticker, sector, asset_kind) in {
        CORE_DEFAULT, DEFAULT_ALTERNATIVE, CONVICTION_UPGRADE, STRATEGIC_SATELLITE,
    }


def strategic_tier(cfg, sector: str | None) -> int | None:
    for raw_tier, sectors in settings(cfg).get("strategic_tiers", {}).items():
        if sector in (sectors or []):
            try:
                return int(raw_tier)
            except (TypeError, ValueError):
                return None
    return None


def strategic_priority_score(cfg, sector: str | None) -> float:
    tier = strategic_tier(cfg, sector)
    if tier is None:
        return 0.0
    scores = settings(cfg).get("strategic_priority_score_by_tier", {})
    return float(scores.get(tier, scores.get(str(tier), 0.0)) or 0.0)


def _timing_proxy(candidate: dict[str, Any]) -> float:
    """Small comparison-only proxy; the portfolio manager remains timing source of truth."""
    score = 50.0
    rsi = _number(candidate.get("rsi"))
    if rsi is not None:
        score += 12 if 32 <= rsi < 50 else -18 if rsi > 75 else -8 if rsi > 68 else 0
    drawdown = _number(candidate.get("drawdown_pct"))
    if drawdown is not None:
        score += 10 if -25 <= drawdown <= -8 else -5 if drawdown > -2 else 0
    return max(min(score, 100.0), 0.0)


def _fundamental_quality_available(candidate: dict[str, Any]) -> bool:
    facts = candidate.get("sec_fundamentals") or {}
    net_income = _number(facts.get("net_income"))
    free_cash_flow = _number(facts.get("free_cash_flow"))
    return (net_income is not None and free_cash_flow is not None
            and net_income > 0 and free_cash_flow > 0)


def _active_core_holdings(holdings: Iterable[Any]) -> list[Any]:
    out = []
    for row in holdings:
        mode = str(_get(row, "mode", "core") or "core").lower()
        qty = _number(_get(row, "quantity", _get(row, "qty", 0))) or 0.0
        if mode == "core" and qty > 0:
            out.append(row)
    return out


def _overlap_penalty(cfg, ticker: str, role: str, holdings: list[Any]) -> tuple[float, list[str]]:
    ticker = ticker.upper()
    held = {str(_get(row, "ticker", "")).upper() for row in holdings}
    penalty = 0.0
    reasons: list[str] = []
    clusters = getattr(cfg, "correlation_guardrail", {}).get("asset_clusters", {})
    for name, cluster in clusters.items():
        members = _upper(cluster.get("members"))
        roles = {str(value) for value in (cluster.get("applies_to_roles") or [])}
        if ticker not in members or (roles and role not in roles):
            continue
        anchors = _upper(cluster.get("etf_anchors"))
        held_anchors = sorted((held & anchors) - {ticker})
        held_members = sorted((held & members) - anchors - {ticker})
        cluster_penalty = 0.0
        if held_anchors:
            points = float(cluster.get("etf_anchor_penalty_points", 0) or 0)
            cluster_penalty += points
            reasons.append(f"{name}: ETF anchor already held ({', '.join(held_anchors)}) -{points:g}")
        if held_members:
            per_member = float(cluster.get("existing_member_penalty_points", 0) or 0)
            member_points = per_member * len(held_members)
            cluster_penalty += member_points
            reasons.append(
                f"{name}: {len(held_members)} overlapping stock(s) already held -{member_points:g}"
            )
        cluster_penalty = min(
            cluster_penalty,
            float(cluster.get("max_penalty_points", cluster_penalty) or cluster_penalty),
        )
        penalty += cluster_penalty
    return round(penalty, 2), reasons


def annotate_candidates(cfg, candidates: list[dict[str, Any]],
                        holdings: Iterable[Any] = ()) -> list[dict[str, Any]]:
    """Attach ETF/conviction eligibility and holding-aware overlap penalties."""
    active_holdings = _active_core_holdings(holdings)
    held_tickers = {str(_get(row, "ticker", "")).upper() for row in active_holdings}
    annotated: list[dict[str, Any]] = []
    for raw in candidates:
        candidate = dict(raw)
        ticker = str(candidate.get("ticker") or "").upper()
        sector = candidate.get("sector")
        role = asset_role(cfg, ticker, sector, candidate.get("asset_kind"))
        candidate["core_policy_role"] = role
        candidate["core_strategic_tier"] = strategic_tier(cfg, sector)
        candidate["core_strategic_priority_score"] = strategic_priority_score(cfg, sector)
        attribution = theme_attribution(cfg, ticker, sector)
        candidate["core_primary_sector"] = attribution["primary_sector"]
        candidate["core_theme_attribution"] = attribution["themes"]
        candidate["core_allocation_counted_once"] = attribution["allocation_counted_once"]
        annotated.append(candidate)

    default_scores: dict[str, tuple[str, float]] = {}
    default_candidates: dict[str, dict[str, Any]] = {}
    for candidate in annotated:
        if candidate["core_policy_role"] not in {CORE_DEFAULT, DEFAULT_ALTERNATIVE}:
            continue
        score = _number(candidate.get("score"))
        if score is None:
            continue
        sector = str(candidate.get("sector") or "")
        current = default_scores.get(sector)
        rank = (score, candidate["core_policy_role"] == CORE_DEFAULT)
        if current is None or rank > (current[1], asset_role(
                cfg, current[0], sector) == CORE_DEFAULT):
            default_scores[sector] = (str(candidate["ticker"]), score)
            default_candidates[sector] = candidate

    global_conviction_cfg = settings(cfg).get("conviction", {})

    for candidate in annotated:
        ticker = str(candidate.get("ticker") or "").upper()
        sector = str(candidate.get("sector") or "")
        role = candidate["core_policy_role"]
        eligible = role in {CORE_DEFAULT, DEFAULT_ALTERNATIVE, STRATEGIC_SATELLITE}
        reasons: list[str] = []
        reference = default_scores.get(sector)
        candidate_score = _number(candidate.get("score"))
        advantage = None
        if role == CONVICTION_UPGRADE:
            conviction_cfg = {
                **global_conviction_cfg,
                **(sector_policy(cfg, sector).get("conviction") or {}),
            }
            min_score = float(conviction_cfg.get("min_candidate_score", 0) or 0)
            min_advantage = float(
                conviction_cfg.get("min_score_advantage_vs_default", 0) or 0
            )
            require_comparison = bool(
                conviction_cfg.get("require_default_comparison", True)
            )
            if reference is not None and candidate_score is not None:
                advantage = candidate_score - reference[1]
            score_ok = candidate_score is not None and candidate_score >= min_score
            comparison_ok = (
                advantage is not None and advantage >= min_advantage
            ) if require_comparison else (advantage is None or advantage >= min_advantage)
            policy = sector_policy(cfg, sector)
            conviction_set = _upper(policy.get("conviction_upgrades"))
            held_convictions = held_tickers & conviction_set
            max_positions = policy.get("max_conviction_positions")
            capacity_ok = (
                max_positions is None
                or ticker in held_convictions
                or len(held_convictions) < int(max_positions)
            )
            reference_candidate = default_candidates.get(sector) or {}
            evidence_supplied = any(key in candidate for key in (
                "thesis_status", "sec_fundamentals", "valuation", "rsi", "drawdown_pct"
            ))
            thesis_ok = str(candidate.get("thesis_status") or "UNKNOWN").upper() == "ALIVE"
            candidate_valuation = str(candidate.get("valuation") or "neutral").lower()
            reference_valuation = str(reference_candidate.get("valuation") or "neutral").lower()
            candidate_pe = _number(candidate.get("forward_pe"))
            reference_pe = _number(reference_candidate.get("forward_pe"))
            valuation_ok = candidate_valuation == "passed" and (
                reference_valuation != "passed"
                or (candidate_pe is not None and reference_pe is not None
                    and candidate_pe <= reference_pe * 0.9)
            )
            timing_advantage = _timing_proxy(candidate) - _timing_proxy(reference_candidate)
            timing_ok = bool(reference_candidate) and timing_advantage >= float(
                conviction_cfg.get("min_timing_advantage", 5) or 5
            )
            fundamentals_ok = _fundamental_quality_available(candidate)
            if not conviction_cfg.get("require_alive_thesis", True):
                thesis_ok = True
            if not conviction_cfg.get("require_valuation_advantage", True):
                valuation_ok = True
            if not conviction_cfg.get("require_timing_advantage", True):
                timing_ok = True
            safety_ready = thesis_ok and valuation_ok and timing_ok and fundamentals_ok
            # This function is also used by strategy/universe inspection with
            # score-only rows. Preserve classification eligibility there, but
            # mark it as not safety-ready. Live capital paths provide evidence
            # and enforce every safety condition below.
            eligible = (score_ok and comparison_ok and capacity_ok
                        and (safety_ready if evidence_supplied else True))
            if not score_ok:
                reasons.append(f"conviction score must be >= {min_score:g}")
            if not comparison_ok:
                if reference is None:
                    reasons.append("no Core Default ETF score available for comparison")
                else:
                    reasons.append(
                        f"must beat {reference[0]} by {min_advantage:g} score points"
                    )
            if not capacity_ok:
                reasons.append(
                    f"sector already has {len(held_convictions)} conviction positions "
                    f"(max {int(max_positions)})"
                )
            if not thesis_ok:
                reasons.append("conviction purchase requires a fresh ALIVE thesis")
            if not fundamentals_ok:
                reasons.append("positive current net income and free cash flow are required")
            if not valuation_ok:
                reasons.append("conviction candidate lacks a clear valuation advantage over the ETF")
            if not timing_ok:
                reasons.append("conviction timing advantage over the ETF is not sufficient")
            candidate["core_conviction_positions_held"] = sorted(held_convictions)
            candidate["core_conviction_timing_advantage"] = round(timing_advantage, 2)
            candidate["core_conviction_valuation_advantage"] = valuation_ok
            candidate["core_conviction_safety_ready"] = safety_ready
        elif role in {MONITORING_ONLY, UNCONFIGURED}:
            eligible = False
            reasons.append("asset is monitoring-only or outside configured CORE roles")

        overlap_penalty, overlap_reasons = _overlap_penalty(
            cfg, ticker, role, active_holdings
        )
        policy = sector_policy(cfg, sector)
        satellites = _upper(policy.get("strategic_satellites"))
        sector_assets = (_upper(policy.get("core_default"))
                         | _upper(policy.get("default_alternatives"))
                         | satellites)
        sector_value = 0.0
        satellite_value = 0.0
        for holding in active_holdings:
            held_ticker = str(_get(holding, "ticker", "")).upper()
            if held_ticker not in sector_assets:
                continue
            quantity = _number(_get(holding, "quantity", _get(holding, "qty", 0))) or 0.0
            price = _number(_get(holding, "avg_price", 0)) or 0.0
            value = max(quantity * price, 0.0)
            sector_value += value
            if held_ticker in satellites:
                satellite_value += value
        satellite_share = (
            satellite_value / sector_value * 100.0 if sector_value > 0 else 0.0
        )
        satellite_target = _number((policy.get("suballocation_pct") or {}).get("china"))
        if (role == STRATEGIC_SATELLITE and satellite_target is not None
                and satellite_share >= satellite_target):
            points = float(policy.get("satellite_overweight_penalty_points", 0) or 0)
            overlap_penalty += points
            overlap_reasons.append(
                f"strategic satellite already {satellite_share:.1f}% of ETF suballocation "
                f"(target {satellite_target:g}%) -{points:g}"
            )
        candidate["core_policy_eligible"] = eligible
        candidate["core_policy_reasons"] = reasons
        candidate["core_default_reference_ticker"] = reference[0] if reference else None
        candidate["core_default_reference_score"] = reference[1] if reference else None
        candidate["core_conviction_score_advantage"] = (
            round(advantage, 2) if advantage is not None else None
        )
        candidate["core_satellite_current_share_pct"] = round(satellite_share, 2)
        candidate["core_overlap_penalty"] = round(overlap_penalty, 2)
        candidate["core_overlap_reasons"] = overlap_reasons
    return annotated
