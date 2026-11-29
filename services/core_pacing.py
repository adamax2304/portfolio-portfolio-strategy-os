"""Deterministic CORE accumulation pacing.

The module decides how much CORE capital is due by sector during the configured
accumulation vintage. It never calls an LLM and never executes a trade.
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from typing import Any

from services import core_ai_cycle, core_strategy

from services import db, portfolio, relative_strength


def active(cfg) -> bool:
    phase = cfg.accumulation_phase_cfg
    pacing = phase.get("pacing", {})
    return bool(
        phase.get("enabled", False)
        and phase.get("core_buildout_enabled", False)
        and pacing.get("enabled", False)
    )


def rollout_stage(cfg) -> str:
    stage = str(cfg.accumulation_phase_cfg.get("pacing", {}).get(
        "rollout_stage", "dry_run"
    )).lower()
    return stage if stage in {"dry_run", "live"} else "dry_run"


def _settings(cfg) -> dict[str, Any]:
    return cfg.accumulation_phase_cfg.get("pacing", {})


def _monthly_budget(cfg) -> float:
    value = cfg.trade_budgets_cfg.get("core_monthly_usd")
    if value is None:
        value = cfg.budgeting_cfg.get("monthly_core_budget_usd", 0)
    return max(float(value or 0.0), 0.0)


def _month_delta(start: date, current: date) -> int:
    return max((current.year - start.year) * 12 + current.month - start.month, 0)


def vintage_month(vintage_start: str | date, current: date | None = None) -> int:
    start = (
        date.fromisoformat(vintage_start)
        if isinstance(vintage_start, str)
        else vintage_start
    )
    return _month_delta(start, current or date.today()) + 1


def target_value_path(
    target_pct: float,
    monthly_core_budget_usd: float,
    expected_months: int,
    month_number: int,
) -> float:
    months = max(int(expected_months), 1)
    final_value = max(float(monthly_core_budget_usd), 0.0) * months * (
        max(float(target_pct), 0.0) / 100.0
    )
    progress = min(max(int(month_number), 0), months) / months
    return round(final_value * progress, 6)


def classify_drawdown(drawdown_pct: float | None, pacing_cfg: dict[str, Any]) -> str:
    if drawdown_pct is None:
        return "none"
    tiers = pacing_cfg.get("accelerator_tiers", {})
    deep_trigger = float(tiers.get("deep", {}).get("drawdown_pct_min", -25))
    good_trigger = float(tiers.get("good", {}).get("drawdown_pct_min", -15))
    mild_trigger = float(tiers.get("mild", {}).get("drawdown_pct_min", -8))
    value = float(drawdown_pct)
    if value <= deep_trigger:
        return "deep"
    if value <= good_trigger:
        return "good"
    if value <= mild_trigger:
        return "mild"
    return "none"


def _tier_trigger(tier: str, pacing_cfg: dict[str, Any]) -> float | None:
    if tier == "none":
        return None
    raw = pacing_cfg.get("accelerator_tiers", {}).get(tier, {})
    value = raw.get("drawdown_pct_min")
    return float(value) if value is not None else None


def _recent_daily_drawdowns(conn, ticker: str, limit: int) -> list[float | None]:
    rows = conn.execute(
        """SELECT p.drawdown_pct
           FROM price_snapshots p
           JOIN (
             SELECT substr(snapshot_at, 1, 10) AS trading_day,
                    MAX(id) AS latest_id
             FROM price_snapshots
             WHERE ticker=?
             GROUP BY substr(snapshot_at, 1, 10)
           ) latest ON latest.latest_id=p.id
           WHERE p.ticker=?
           ORDER BY p.snapshot_at DESC
           LIMIT ?""",
        (ticker.upper(), ticker.upper(), max(int(limit), 1)),
    ).fetchall()
    return [
        (float(row["drawdown_pct"]) if row["drawdown_pct"] is not None else None)
        for row in rows
    ]


def persistence_days(
    conn,
    ticker: str,
    tier: str,
    pacing_cfg: dict[str, Any],
    *,
    required: int | None = None,
) -> int:
    trigger = _tier_trigger(tier, pacing_cfg)
    if trigger is None:
        return 0
    need = max(int(required or pacing_cfg.get("persistence_days_required", 3)), 1)
    count = 0
    for value in _recent_daily_drawdowns(conn, ticker, max(need + 5, 10)):
        if value is None or value > trigger:
            break
        count += 1
    return count


def _recent_thesis_alive(cfg, conn, ticker: str, current: datetime) -> bool:
    ttl_hours = float(getattr(cfg, "agent_system_cfg", {}).get(
        "cache_ttl_hours", {}
    ).get("core_thesis_monitor", 168))
    since = (current - timedelta(hours=max(ttl_hours, 1))).isoformat(
        timespec="seconds"
    )
    row = conn.execute(
        """SELECT output_json
           FROM agent_runs
           WHERE agent_name='core_thesis_monitor' AND ticker=?
             AND status='ok' AND schema_valid=1 AND created_at>=?
           ORDER BY id DESC LIMIT 1""",
        (ticker.upper(), since),
    ).fetchone()
    if row is None or not row["output_json"]:
        return False
    try:
        payload = json.loads(row["output_json"])
    except (TypeError, ValueError):
        return False
    return str(payload.get("thesis_status") or "").lower() == "alive"


def _scope(candidate: dict[str, Any], cfg) -> str:
    if not _settings(cfg).get("relative_strength_scope_check", True):
        return "not_checked"
    ticker = str(candidate.get("ticker") or "").upper()
    benchmark = str(candidate.get("sector_benchmark_ticker") or "").upper()
    if ticker and benchmark and ticker == benchmark:
        return "sector_wide"
    comparison = relative_strength.classify(
        candidate.get("return_20d_pct"),
        candidate.get("sector_return_20d_pct"),
        cfg,
    )
    if comparison is None:
        return "unknown"
    return "ticker_specific" if comparison["tier"] == "Lagging" else "sector_wide"


def _pending_by_sector(cfg, conn, current: datetime) -> dict[str, float]:
    hours = float(cfg.trade_signals_cfg.get("dedupe_window_hours", 48))
    cutoff = (current - timedelta(hours=max(hours, 1))).isoformat(
        timespec="seconds"
    )
    rows = conn.execute(
        """SELECT sector, amount_usd, source_payload_json
           FROM trade_signals
           WHERE mode='core' AND status='pending' AND created_at>=?""",
        (cutoff,),
    ).fetchall()
    out: dict[str, float] = {}
    for row in rows:
        sector = str(row["sector"] or "")
        if not sector:
            try:
                payload = json.loads(row["source_payload_json"] or "{}")
            except (TypeError, ValueError):
                continue
            sector = str(payload.get("sector") or "")
        if sector:
            out[sector] = out.get(sector, 0.0) + float(row["amount_usd"] or 0.0)
    return out


def _buy_state(conn) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        """SELECT sector, COALESCE(SUM(amount), 0) AS invested,
                  MAX(executed_at) AS last_buy_at
           FROM transactions
           WHERE mode='core' AND action='buy' AND sector IS NOT NULL
           GROUP BY sector"""
    ).fetchall()
    return {
        str(row["sector"]): {
            "invested": float(row["invested"] or 0.0),
            "last_buy_at": row["last_buy_at"],
        }
        for row in rows
    }


def _existing_state(conn) -> dict[str, dict[str, Any]]:
    return {
        str(row["sector"]): dict(row)
        for row in conn.execute("SELECT * FROM core_sector_pacing").fetchall()
    }


def reconcile_target_state(cfg, conn, *, current: datetime | None = None) -> dict[str, list[str]]:
    """Align persistent pacing/queue state with the current strategy targets.

    A target migration must not rewrite historical transactions. Existing
    sector rows are retained for auditability; retired targets become zero and
    their still-pending advisory queue intents are cancelled.
    """
    now = (current or datetime.now()).isoformat(timespec="seconds")
    configured = {
        str(sector): max(float(target or 0.0), 0.0)
        for sector, target in cfg.target_allocations.items()
    }
    existing_state = _existing_state(conn)
    target_updates: list[str] = []
    for sector, row in existing_state.items():
        expected = configured.get(sector, 0.0)
        actual = float(row.get("target_pct") or 0.0)
        if abs(actual - expected) <= 0.000001:
            continue
        conn.execute(
            "UPDATE core_sector_pacing SET target_pct=?, last_computed_at=? WHERE sector=?",
            (expected, now, sector),
        )
        target_updates.append(sector)

    # A renamed/removed sector is as retired as an explicit zero target. Keep
    # its historical pacing row but never let an old advisory intent survive.
    retired = sorted({
        *(sector for sector, target in configured.items() if target <= 0),
        *(sector for sector in existing_state if sector not in configured),
    })
    queue_cancelled: list[str] = []
    if retired:
        placeholders = ",".join("?" for _ in retired)
        rows = conn.execute(
            f"SELECT sector FROM core_accumulation_queue "
            f"WHERE sector IN ({placeholders}) AND status IN ('WAITING','READY')",
            retired,
        ).fetchall()
        if rows:
            conn.execute(
                f"""UPDATE core_accumulation_queue
                    SET status='CANCELLED', queued_amount_usd=0,
                        queued_tranche_usd=0, recommended_now_usd=0,
                        capital_intent_usd=0, decision='TARGET_REMOVED', updated_at=?
                    WHERE sector IN ({placeholders}) AND status IN ('WAITING','READY')""",
                (now, *retired),
            )
            queue_cancelled = [str(row["sector"]) for row in rows]
    if target_updates or queue_cancelled:
        conn.commit()
    return {"target_updates": target_updates, "queue_cancelled": queue_cancelled}


def _upsert_state(conn, row: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO core_sector_pacing
           (sector, target_pct, vintage_start, vintage_months,
            cumulative_invested_usd, last_buy_at, months_since_last_buy,
            last_drawdown_tier, last_computed_at)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(sector) DO UPDATE SET
             target_pct=excluded.target_pct,
             vintage_start=excluded.vintage_start,
             vintage_months=excluded.vintage_months,
             cumulative_invested_usd=excluded.cumulative_invested_usd,
             last_buy_at=excluded.last_buy_at,
             months_since_last_buy=excluded.months_since_last_buy,
             last_drawdown_tier=excluded.last_drawdown_tier,
             last_computed_at=excluded.last_computed_at""",
        (
            row["sector"],
            row["target_pct"],
            row["vintage_start"],
            row["vintage_months"],
            row["cumulative_invested_usd"],
            row["last_buy_at"],
            row["months_since_last_buy"],
            row["last_drawdown_tier"],
            row["last_computed_at"],
        ),
    )


def _best_by_sector(candidates: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        sector = str(candidate.get("sector") or "")
        if not sector:
            continue
        current = best.get(sector)
        rank = (
            float(candidate.get("score") or candidate.get("pacing_rank_score") or 0.0),
            candidate.get("asset_kind") == "etf",
            str(candidate.get("ticker") or ""),
        )
        current_rank = (
            float(current.get("score") or current.get("pacing_rank_score") or 0.0),
            current.get("asset_kind") == "etf",
            str(current.get("ticker") or ""),
        ) if current else None
        if current is None or rank > current_rank:
            best[sector] = candidate
    return best


def get_cycle_tranches(
    cfg,
    conn,
    candidates: list[dict[str, Any]],
    *,
    remaining_core_budget: float,
    current: datetime | None = None,
    persist: bool = True,
    current_sector_values: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """Return one deterministic pacing tranche per target sector."""
    now = current or datetime.now()
    reconcile_target_state(cfg, conn, current=now)
    today = now.date()
    phase = cfg.accumulation_phase_cfg
    pacing_cfg = _settings(cfg)
    expected_months = max(int(phase.get("expected_months", 24)), 1)
    monthly_budget = _monthly_budget(cfg)
    final_core_capital = monthly_budget * expected_months
    floor_pct = max(float(pacing_cfg.get("min_floor_pct_of_tranche", 25)), 0.0)
    gap_fill_pct = min(max(float(
        pacing_cfg.get("max_gap_fill_pct_per_cycle", 35)
    ), 0.0), 100.0)
    persistence_required = max(int(
        pacing_cfg.get("persistence_days_required", 3)
    ), 1)
    urgency_per_month = float(pacing_cfg.get("urgency_score_per_month", 2))
    urgency_cap = float(pacing_cfg.get("urgency_score_cap", 20))
    drawdown_score_scale = float(pacing_cfg.get(
        "drawdown_score_per_multiplier", 8
    ))
    max_trade = float(cfg.trade_signals_cfg.get(
        "max_core_trade_usd", float("inf")
    ) or float("inf"))

    candidate_by_sector = _best_by_sector(candidates)
    pending = _pending_by_sector(cfg, conn, now)
    buys = _buy_state(conn)
    state_rows = _existing_state(conn)
    default_vintage = today.replace(day=1).isoformat()
    plans: list[dict[str, Any]] = []

    for sector, raw_target_pct in cfg.target_allocations.items():
        target_pct = float(raw_target_pct or 0.0)
        if target_pct <= 0:
            continue
        candidate = candidate_by_sector.get(sector)
        ticker = str((candidate or {}).get("ticker") or "").upper() or None
        old_state = state_rows.get(sector, {})
        vintage_start = str(old_state.get("vintage_start") or default_vintage)
        month_number = vintage_month(vintage_start, today)
        nominal = monthly_budget * target_pct / 100.0
        final_target = final_core_capital * target_pct / 100.0
        target_path = target_value_path(
            target_pct, monthly_budget, expected_months, month_number
        )
        current_value = max(float(
            (current_sector_values or {}).get(
                sector, (candidate or {}).get("core_sector_market_value") or 0.0
            )
        ), 0.0)
        actual_pct = float((candidate or {}).get("actual_pct") or 0.0)
        ai_priority = dict((candidate or {}).get("ai_cycle_new_capital_priority") or
                           core_ai_cycle.new_capital_priority(
                               cfg, sector, (candidate or {}).get("ai_cycle_overlay"),
                               actual_pct=actual_pct, target_pct=target_pct,
                           ))
        pending_amount = max(float(pending.get(sector, 0.0)), 0.0)
        required_topup = target_path - current_value - pending_amount
        floor_tranche = nominal * floor_pct / 100.0
        # The pacing floor is only a budget-allocation aid for a sector that is
        # actually behind its current target path.  It must never create a new
        # purchase merely because a held sector has sold off while it is already
        # fully funded for this stage of the build-out.
        ahead_of_target_path = required_topup <= 0

        buy = buys.get(sector, {})
        last_buy_at = buy.get("last_buy_at")
        if last_buy_at:
            last_buy_date = date.fromisoformat(str(last_buy_at)[:10])
            months_since_buy = _month_delta(last_buy_date, today)
        else:
            months_since_buy = month_number

        observed_tier = classify_drawdown(
            (candidate or {}).get("drawdown_pct"), pacing_cfg
        )
        persisted_days = (
            persistence_days(
                conn, ticker, observed_tier, pacing_cfg,
                required=persistence_required,
            )
            if ticker else 0
        )
        persistent = (
            observed_tier != "none"
            and persisted_days >= persistence_required
        )
        scope = _scope(candidate or {}, cfg) if ticker else "unknown"
        thesis_alive = (
            _recent_thesis_alive(cfg, conn, ticker, now) if ticker else False
        )
        effective_tier = observed_tier if persistent else "none"
        if effective_tier == "deep" and not thesis_alive:
            effective_tier = "good"
        if scope in {"ticker_specific", "unknown"} and not thesis_alive:
            effective_tier = "none"

        tier_cfg = pacing_cfg.get(
            "accelerator_tiers", {}
        ).get(effective_tier, {})
        multiplier = float(tier_cfg.get("multiplier", 1.0))
        base_tranche = max(required_topup, 0.0)
        proposed = base_tranche
        accelerated = False
        if effective_tier != "none" and required_topup > 0:
            proposed = max(base_tranche, nominal * multiplier)
            final_gap = max(
                final_target - current_value - pending_amount, 0.0
            )
            proposed = min(proposed, final_gap * gap_fill_pct / 100.0)
            accelerated = proposed > base_tranche + 0.005

        blocked_reason = (
            "sector is at or ahead of its current target path; new capital paused"
            if ahead_of_target_path else None
        )
        valuation = str((candidate or {}).get("valuation") or "neutral")
        if blocked_reason:
            proposed = 0.0
        elif candidate is None or not ticker:
            blocked_reason = "no eligible priced CORE candidate for sector"
        elif candidate.get("price_ok") is False:
            blocked_reason = "no current price for sector candidate"
        elif valuation == "failed":
            blocked_reason = "valuation gate failed"
        elif candidate.get("freshness_block_reason"):
            blocked_reason = str(candidate["freshness_block_reason"])
        if blocked_reason:
            proposed = 0.0
        elif proposed > 0 and float(remaining_core_budget) <= 0:
            blocked_reason = "monthly CORE budget exhausted"

        requested_tranche = min(max(proposed, 0.0), max_trade)
        urgency = min(
            max(months_since_buy, 0) * urgency_per_month, urgency_cap
        )
        drawdown_bonus = (
            max(multiplier - 1.0, 0.0) * drawdown_score_scale
        )
        months_behind = (
            math.ceil(max(required_topup, 0.0) / nominal)
            if nominal > 0 else 0
        )
        progress_pct = (
            min(current_value / final_target * 100.0, 999.0)
            if final_target > 0 else 0.0
        )

        plan = {
            "sector": sector,
            "ticker": ticker,
            "core_policy_role": (candidate or {}).get("core_policy_role"),
            "strategic_tier": core_strategy.strategic_tier(cfg, sector),
            "strategic_priority_score": core_strategy.strategic_priority_score(cfg, sector),
            "ai_cycle_priority_multiplier": float(ai_priority.get("multiplier") or 1.0),
            "ai_cycle_priority_action": ai_priority.get("action"),
            "ai_cycle_priority_reason": ai_priority.get("reason"),
            "target_pct": round(target_pct, 4),
            "vintage_start": vintage_start,
            "vintage_month": min(month_number, expected_months),
            "vintage_months": expected_months,
            "final_target_value_usd": round(final_target, 2),
            "target_value_path_usd": round(target_path, 2),
            "current_market_value_usd": round(current_value, 2),
            "target_progress_pct": round(progress_pct, 1),
            "pending_tranches_usd": round(pending_amount, 2),
            "required_topup_usd": round(required_topup, 2),
            "nominal_monthly_tranche_usd": round(nominal, 2),
            "floor_tranche_usd": round(floor_tranche, 2),
            "requested_tranche_usd": round(requested_tranche, 2),
            "cycle_tranche_usd": 0.0,
            "tranche_type": "topup" if required_topup > 0 else "no_add",
            "ahead_of_target_path": ahead_of_target_path,
            "accelerated": accelerated,
            "drawdown_tier": observed_tier,
            "effective_drawdown_tier": effective_tier,
            "drawdown_multiplier": multiplier,
            "persistence_days": persisted_days,
            "persistence_required": persistence_required,
            "scope": scope,
            "thesis_alive": thesis_alive,
            "months_since_last_buy": months_since_buy,
            "months_behind": months_behind,
            "pacing_urgency": round(urgency, 2),
            "drawdown_score_bonus": round(drawdown_bonus, 2),
            "candidate_score": round(float(
                (candidate or {}).get("score")
                or (candidate or {}).get("pacing_rank_score")
                or 0.0
            ), 2),
            "budget_limited": False,
            "blocked_reason": blocked_reason,
            "rollout_stage": rollout_stage(cfg),
        }
        plans.append(plan)
        if persist:
            _upsert_state(conn, {
                "sector": sector,
                "target_pct": target_pct,
                "vintage_start": vintage_start,
                "vintage_months": expected_months,
                "cumulative_invested_usd": float(
                    buy.get("invested") or 0.0
                ),
                "last_buy_at": last_buy_at,
                "months_since_last_buy": months_since_buy,
                "last_drawdown_tier": observed_tier,
                "last_computed_at": now.isoformat(timespec="seconds"),
            })
    if persist:
        conn.commit()

    # One monthly budget is shared by all sectors. Allocate in cents so the
    # displayed plan can never exceed it through independent per-sector caps
    # or floating-point rounding. First reserve each sector's configured
    # floor, then distribute the rest by deterministic pacing priority.
    remaining_cents = max(int(round(float(remaining_core_budget) * 100)), 0)
    priority = sorted(
        [
            row for row in plans
            if not row["blocked_reason"] and row["requested_tranche_usd"] > 0
        ],
        key=lambda row: (
            -float(row["pacing_urgency"]),
            -int(row["months_behind"]),
            -float(row["drawdown_score_bonus"]),
            -float(row.get("ai_cycle_priority_multiplier") or 1.0),
            -float(row["strategic_priority_score"]),
            -float(row["candidate_score"]),
            row["sector"],
        ),
    )
    allocated_cents = {row["sector"]: 0 for row in priority}
    requested_cents = {
        row["sector"]: max(int(round(row["requested_tranche_usd"] * 100)), 0)
        for row in priority
    }

    for row in priority:
        sector = row["sector"]
        floor_cents = max(int(round(row["floor_tranche_usd"] * 100)), 0)
        reserve = min(requested_cents[sector], floor_cents, remaining_cents)
        allocated_cents[sector] += reserve
        remaining_cents -= reserve

    for row in priority:
        if remaining_cents <= 0:
            break
        sector = row["sector"]
        extra_due = requested_cents[sector] - allocated_cents[sector]
        extra = min(max(extra_due, 0), remaining_cents)
        allocated_cents[sector] += extra
        remaining_cents -= extra

    for row in priority:
        sector = row["sector"]
        allocated = allocated_cents[sector] / 100.0
        row["cycle_tranche_usd"] = round(allocated, 2)
        row["budget_limited"] = allocated_cents[sector] < requested_cents[sector]
        if allocated_cents[sector] == 0 and requested_cents[sector] > 0:
            row["blocked_reason"] = (
                "monthly CORE budget allocated to higher-priority sectors"
            )

    plans.sort(key=lambda row: (
        row["blocked_reason"] is not None,
        -float(row["pacing_urgency"]),
        -float(row["cycle_tranche_usd"]),
        row["sector"],
    ))
    return plans


def update_state(
    cfg,
    conn,
    provider,
    *,
    current: datetime | None = None,
) -> dict[str, Any]:
    """Refresh pacing state from holdings and configured sector leads."""
    now = current or datetime.now()
    target_reconciliation = reconcile_target_state(cfg, conn, current=now)
    holdings = db.rows_to_dicts(
        db.get_holdings(conn, mode="core", include_zero=False)
    )
    lead_by_sector = {
        sector: cfg.sector_lead_ticker(sector)
        for sector, target in cfg.target_allocations.items()
        if float(target or 0) > 0
    }
    tickers = list(dict.fromkeys(
        [str(row["ticker"]).upper() for row in holdings]
        + [ticker for ticker in lead_by_sector.values() if ticker]
    ))
    quotes = provider.get_quotes(tickers, use_cache=True) if tickers else {}
    state = portfolio.build_state(
        holdings, quotes, cfg.target_allocations, cash_balance=db.cash_balance(conn)
    )
    ai_cycle_overlay = core_ai_cycle.portfolio_overlay(cfg, state, conn)
    market_by_sector: dict[str, float] = {}
    for position in state.positions:
        if position.mode == "core" and position.priced:
            sector = position.sector or "unassigned"
            market_by_sector[sector] = (
                market_by_sector.get(sector, 0.0)
                + float(position.market_value or 0.0)
            )
    candidates = []
    for sector, ticker in lead_by_sector.items():
        quote = quotes.get(ticker) if ticker else None
        candidates.append({
            "ticker": ticker,
            "sector": sector,
            "asset_kind": "etf" if ticker in cfg.etf_tickers() else "stock",
            "score": 0,
            "drawdown_pct": (
                getattr(quote, "drawdown_pct", None) if quote else None
            ),
            "return_20d_pct": (
                getattr(quote, "return_20d_pct", None) if quote else None
            ),
            "sector_benchmark_ticker": ticker,
            "sector_return_20d_pct": (
                getattr(quote, "return_20d_pct", None) if quote else None
            ),
            "core_sector_market_value": market_by_sector.get(sector, 0.0),
            "valuation": "neutral",
            "price_ok": bool(
                quote is not None and getattr(quote, "ok", False)
            ),
            "actual_pct": next((row.actual_pct for row in state.sector_weights
                                if row.sector == sector), 0.0),
            "target_pct": float(cfg.target_allocations.get(sector) or 0.0),
            "ai_cycle_overlay": ai_cycle_overlay,
            "ai_cycle_new_capital_priority": core_ai_cycle.new_capital_priority(
                cfg, sector, ai_cycle_overlay,
                actual_pct=next((row.actual_pct for row in state.sector_weights
                                 if row.sector == sector), 0.0),
                target_pct=float(cfg.target_allocations.get(sector) or 0.0),
            ),
        })
    month_start = now.date().replace(day=1).isoformat()
    spent = db.core_buy_total_since(conn, month_start)
    remaining = max(_monthly_budget(cfg) - spent, 0.0)
    sectors = get_cycle_tranches(
        cfg,
        conn,
        candidates,
        remaining_core_budget=remaining,
        current=now,
        persist=True,
        current_sector_values=market_by_sector,
    )
    return {
        "status": "ok",
        "rollout_stage": rollout_stage(cfg),
        "sectors": sectors,
        "updated_at": now.isoformat(timespec="seconds"),
        "target_reconciliation": target_reconciliation,
    }
