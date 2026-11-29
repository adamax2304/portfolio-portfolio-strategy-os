"""Read-only, query-scoped Telegram portfolio copilot."""
from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from services import agent_storage, core_ig_qs, core_intelligence, db
from services.agent_schemas import PortfolioCopilotOutput
from services import core_output_quality, core_strategy_context, global_market_risk

AGENT_NAME = "portfolio_copilot"
JOB_NAME = "core_portfolio_copilot_manual"
PROMPT = "prompts/agents/portfolio_copilot_igqs_v2.md"
CONTEXT_VERSION = "CORE-COPILOT-CONTEXT-v3.0"
READ_COMMANDS = {"/core", "/core_today", "/core_budget", "/core_portfolio",
                 "/core_why", "/core_detail", "/signals"}


def _short(value, limit=240):
    return str(value or "")[:limit]


def _card_view(card):
    model = card.get("valuation") or {}
    role_checked = core_output_quality.review({"asset_role_assessment": model.get("role_assessment") or {}})
    return {
        "ticker": card["ticker"], "card_id": card.get("card_id"),
        "thesis": {"state": (card.get("thesis") or {}).get("state"),
                   "risk": _short((card.get("thesis") or {}).get("risk"))},
        "financial_status": card.get("financial_status"),
        "critical_gaps": [_short(g, 160) for g in card.get("critical_gaps") or []][:8],
        "valuation": {"status": model.get("status"), "method": model.get("method"),
                      "attractive_max": model.get("attractive_max"), "fair_max": model.get("fair_max"),
                      "proxy_state": model.get("proxy_valuation_state"),
                      "role": _short((role_checked.get("asset_role_assessment") or {}).get("reasoning")),
                      "base_annualized_return_pct": (model.get("scenarios", {}).get("base") or {}).get("annualized_return_pct"),
                      "estimates_are_internal_not_consensus": True},
        "quality_warnings": role_checked.get("core_output_review"),
        "last_valuation_refresh": card.get("last_valuation_refresh"),
        "source_as_of": card.get("source_as_of"),
        "next_review_trigger": _short(card.get("next_review_trigger")),
    }


def _contribution_contract(cfg, conn, cards, decisions, photo):
    from services import core_budget
    budget = core_budget.status(conn) if core_budget.configured(conn) else None
    amount = float((budget or {}).get("uncommitted_usd") or 0)
    risk = global_market_risk.latest_policy(conn, cfg)
    age = core_intelligence.age_days(risk.get("created_at"))
    fresh = age is not None and 0 <= age <= 3
    multiplier = (risk.get("policy") or {}).get("core_dca_multiplier", 0) if fresh else 0
    if not isinstance(multiplier, (int, float)) or not math.isfinite(multiplier):
        multiplier = 0
    cap = min(float(core_ig_qs.settings(cfg)["max_single_equity_tranche_usd"]),
              float(core_intelligence.settings(cfg).get("regular_tranche_usd", 20)))
    ceiling = core_intelligence.risk_adjusted_tranche(amount, cap, amount, float(multiplier))
    current = core_strategy_context.current(conn) or {}
    reconciled = core_strategy_context.account_status(conn)
    if reconciled["ready"]:
        ceiling = min(ceiling, float(reconciled["cash"]["cash_usd"]))
    known = current.get("confirmed_instrument_weights_pct") or {}
    values = (photo or {}).get("market_values_usd") or {}
    visible_total = sum(values.values())
    futures = sum(values.get(t, 0) for t in ("DBMF", "KMLM"))
    by_ticker = {r["ticker"]: r for r in decisions}
    candidates = []
    for card in cards:
        ticker = card["ticker"]
        if (ticker not in known or card.get("critical_gaps")
                or card.get("financial_status") != "VERIFIED"
                or card["thesis"]["state"] not in {"THESIS_INTACT", "THESIS_STRENGTHENING"}):
            continue
        row = by_ticker.get(ticker) or {}
        price = row.get("price")
        quote_age = core_intelligence.age_days(row.get("price_as_of"))
        source = str(row.get("quote_source") or "")
        if (row.get("valuation_state") in {"FAIR", "ATTRACTIVE"}
                and isinstance(price, (int, float)) and math.isfinite(price) and price > 0
                and quote_age is not None and 0 <= quote_age <= float(core_ig_qs.settings(cfg)["max_price_age_hours"]) / 24
                and source and not any(s in source.lower() for s in ("mexc", "perpetual", "tokenized"))):
            candidates.append({"ticker": ticker, "reference_price": row["price"],
                               "price_as_of": row.get("price_as_of"),
                               "source": row.get("quote_source"),
                               "scope": "COMPARISON_ONLY_NOT_FULL_ADMISSION"})
    return {
        "version": CONTEXT_VERSION, "planning_budget": budget,
        "available_planning_usd": amount, "conditional_risk_ceiling_usd": ceiling,
        "risk_multiplier": max(0, min(1, multiplier)), "risk_as_of": risk.get("created_at"),
        "risk_fresh": fresh, "current_authorized_purchase_usd": 0,
        "current_action": "READ_ONLY_COMPARISON" if reconciled["ready"] else "WAIT", "maximum_scenario_assets": 1 if amount <= 25 else 2,
        "account_reconciled": reconciled["ready"],
        "allocation_status": core_strategy_context.block_reason(conn) if current else "COPILOT_HAS_NO_CAPITAL_AUTHORITY",
        "comparison_candidates": candidates,
        "observed_positions_value_usd": round(visible_total, 2) if values else None,
        "observed_managed_futures_pct": round(100 * futures / visible_total, 4) if visible_total else None,
        "weights_are_snapshot_only_not_account_NAV": True,
        "unknowns": (["exact_thematic_targets"] if not core_strategy_context.weights_complete(current) else [])
                    + ([] if reconciled["ready"] else ["broker_cash_and_quantities"])
                    + ["fresh_execution_quote", "fees_and_fractional_support", "full_factor_risk_admission"],
        "instruction": "Select at most one preferred_scenario_ticker from comparison_candidates, or null. "
                       "This selects a hypothetical comparison, never an approved BUY. "
                       "All sizing and current permission are rendered by code. Do not invent amounts "
                       "or imply full admission. Do not split a contribution <= USD25.",
    }


def _compact_context(cfg, conn, question: str) -> dict[str, Any]:
    cfg = core_ig_qs.current_config(cfg, conn)
    ig_qs_active = core_ig_qs.enabled(cfg)
    current = core_strategy_context.current(conn)
    photo = core_strategy_context.observation(conn) if current else None
    allowed = set(current.get("observed_tickers_from_user_photos") or []) if current else None
    holdings = (core_ig_qs.active_portfolio_holdings(cfg, conn) if ig_qs_active
                else [dict(row) for row in db.get_holdings(conn)])[:30]
    routines = [dict(row) for row in conn.execute(
        """SELECT id, job_name, started_at, finished_at, status, candidates_count,
                  signals_generated_count, signals_sent_count, ai_provider, ai_status
           FROM routine_runs ORDER BY id DESC LIMIT 8"""
    ).fetchall()]
    signals = [dict(row) for row in conn.execute(
        """SELECT id, created_at, ticker, mode, amount_usd, score, confidence,
                  horizon, status, sent_to_telegram
           FROM trade_signals ORDER BY id DESC LIMIT 15"""
    ).fetchall()]
    if ig_qs_active:
        signals = [row for row in signals
                   if str(row.get("mode") or "").lower() != "core"]
    agent_runs = [dict(row) for row in conn.execute(
        """SELECT created_at, agent_name, ticker, mode, status, verdict,
                  confidence, error, cost_usd
           FROM agent_runs ORDER BY id DESC LIMIT 15"""
    ).fetchall()]
    news = agent_storage.recent_news_reviews(conn, limit=12)
    core_decisions = [json.loads(row[0]) for row in conn.execute(
        "SELECT decision_json FROM core_ig_qs_journal WHERE id IN (SELECT MAX(id) "
        "FROM core_ig_qs_journal WHERE strategy_id=? GROUP BY ticker)",
        (core_ig_qs.STRATEGY_ID,))] if ig_qs_active else []
    canonical_cards = core_intelligence.latest_cards(conn) if ig_qs_active else {}
    if current:
        receipt = conn.execute("SELECT details_json FROM core_intelligence_runs WHERE "
                               "json_type(details_json,'$.current_research_observations')='object' "
                               "ORDER BY id DESC LIMIT 1").fetchone()
        cycle = json.loads(receipt[0]) if receipt else {}
        observations = cycle.get("current_research_observations") or {}
        for row in core_decisions:
            observation = observations.get(row["ticker"]) or {}
            card = canonical_cards.get(row["ticker"])
            if (card and observation.get("price_as_of")
                    and str(observation["price_as_of"]) > str(row.get("price_as_of") or "")):
                zone, _ = core_intelligence.price_zone(card, observation)
                row.update({k: observation.get(k) for k in ("price", "price_as_of", "quote_source")})
                row["valuation_state"] = zone
        for ticker, observation in observations.items():
            if (ticker in core_ig_qs.RESEARCH_ONLY_EXTENSIONS
                    and ticker not in {r["ticker"] for r in core_decisions}):
                card = canonical_cards.get(ticker) or {}
                zone, _ = core_intelligence.price_zone(card, {"price": observation.get("price"), "price_as_of": observation.get("price_as_of")}) if card else ("UNKNOWN", "")
                core_decisions.append({"ticker": ticker, **observation, "action": "WATCH", "valuation_state": zone,
                                       "proposed_tranche_usd": 0, "why_now": "Research-only observation, not admitted capital"})
    if allowed is not None:
        core_decisions = [r for r in core_decisions if r.get("ticker") in allowed]
        account = core_strategy_context.account_status(conn)
        holdings = ([{"ticker": t, "quantity": r["quantity"], "basis": "USER_RECONCILED_QUANTITIES"}
                     for t, r in account["positions"].items()] if account["ready"] else
                    [{"ticker": t, "market_value_usd": v, "quantity": None,
                     "basis": "USER_SCREENSHOT_VALUE_ONLY"}
                    for t, v in (photo or {}).get("market_values_usd", {}).items()])
    cards = [_card_view(card) for card in canonical_cards.values()
             if allowed is None or card["ticker"] in allowed] if ig_qs_active else []
    for item in news:
        item.pop("red_flags_json", None)
        item.pop("affected_modes_json", None)
    result = {
        "context_version": CONTEXT_VERSION,
        "question": question[:1000],
        "portfolio": holdings,
        "archived_legacy_core_excluded": ig_qs_active,
        "active_core_strategy": core_ig_qs.STRATEGY_ID if ig_qs_active else "LEGACY_V3_3",
        "target_allocations": (
            {ticker: row["target"] for ticker, row in core_ig_qs.validate(cfg).items()}
            if ig_qs_active else cfg.target_allocations),
        "core_investment_cards": cards,
        "observed_without_canonical_card": sorted((allowed or set()) - {r["ticker"] for r in cards}),
        "core_account_state": {"cash_verified": False, "actual_nav": None,
                               "amounts_are_contribution_scenarios": True} if ig_qs_active else None,
        "latest_core_decisions": [{key: row.get(key) for key in (
            "ticker", "decision_at", "action", "why_now", "blocking_data_gaps",
            "price", "price_as_of", "quote_source", "valuation_state",
            "proposed_tranche_usd", "allocation_basis", "policy_version",
            "accumulation_policy_version", "cash_flow_balance", "entry_timing")}
            for row in core_decisions],
        "recent_routine_runs": routines,
        "recent_trade_signals": signals,
        "recent_agent_runs": agent_runs,
        "recent_news_reviews": news,
        "llm_budget": agent_storage.cost_breakdown(conn, days=7) and {
            "daily_spent_usd": agent_storage.daily_usage_total(conn),
            "monthly_spent_usd": agent_storage.monthly_usage_total(conn),
        },
        "rules": {"read_only": True, "manual_confirmation_required": True},
        "valid_read_commands": sorted(READ_COMMANDS),
    }
    if current:
        result = core_strategy_context.agent_payload(conn, result, agent_name=AGENT_NAME)
        result["contribution_contract"] = _contribution_contract(cfg, conn, cards, core_decisions, photo)
        for key in ("recent_routine_runs", "recent_trade_signals", "recent_agent_runs", "recent_news_reviews"):
            result.pop(key, None)
    return result


def _contribution_question(question):
    return bool(re.search(r"\$|contribut|allocat|buy|пополн|взнос|потрат|докуп|купить|остат", question, re.I))


def _policy_question(question):
    """Explain formal rules from code, not an LLM's paraphrased arithmetic."""
    return bool(re.search(r"правил.*накопл|алгоритм.*распредел|как.*балансир|no.?chase|"
                          r"как.*провер.*ценов.*импульс|explain.*(?:policy|rules)|how.*rebalance", question, re.I)
                and not re.search(r"\$\s*\d|\d+\s*(?:usd|доллар)|(?:buy|купить)\s+[A-Z]{1,5}\b", question))


def _policy_answer(cfg):
    from services import core_intelligence as ci
    policy = ci.settings(cfg)
    balancing = policy.get("cash_flow_rebalancing") or {}
    timing = policy.get("no_chase") or {}
    lines = [
        f"CORE | {ci.ACCUMULATION_POLICY_VERSION}",
        "Балансировка — новыми подтверждёнными взносами, без автоматической продажи выросших позиций.",
        "Сначала тезис, финансовые данные, оценка и жёсткие лимиты; недовес сам по себе не разрешает покупку.",
    ]
    if balancing.get("enabled", True):
        lines.append(f"Допустимый недовес добавляет до {float(balancing.get('max_priority_points', 15)):g} баллов к рейтингу. "
                     "После каждого транша доли и приоритеты пересчитываются.")
    else:
        lines.append("Дополнительный приоритет недовеса сейчас выключен.")
    if timing.get("enabled", True):
        lines.append(f"Не гнаться за импульсом: цена не менее чем на {float(timing.get('minimum_extension_pct', 8)):g}% выше MA20 "
                     f"И (отклонение не менее {float(timing.get('minimum_atr_units', 3)):g} ATR ИЛИ RSI не менее {float(timing.get('minimum_rsi', 75)):g}). "
                     "Тогда вход откладывается. Новый максимум сам по себе не запрет; SGOV — исключение. "
                     "Недостающие метрики помечаются как непроверенные.")
    else:
        lines.append("Фильтр импульса сейчас выключен.")
    lines.append("Это описание правил, не торговый сигнал. Все реальные сделки — вручную; отсутствие хорошего варианта допускает сохранение денег.")
    return "\n".join(lines)


def _render_plan(contract, selected):
    permitted = float(contract["conditional_risk_ceiling_usd"])
    available = float(contract["available_planning_usd"])
    candidate = next((r for r in contract["comparison_candidates"] if r["ticker"] == selected), None)
    pending = ("Тематические веса, счёт, цена исполнения и полный риск-допуск требуют проверки."
               if "exact_thematic_targets" in contract.get("unknowns", [])
               else "Целевые доли восстановлены. Счёт, цена исполнения и полный риск-допуск требуют проверки.")
    lines = [f"CORE: сейчас WAIT. Плановый остаток ${available:.2f}; покупка не разрешена.", pending]
    if contract.get("account_reconciled"):
        lines = [f"CORE: справочное сравнение. Плановый остаток ${available:.2f}.",
                 "Счёт сверён по пользовательским данным. Этот ответ не создаёт нового разрешения или резерва на покупку."]
    if permitted > 0 and candidate:
        price = float(candidate["reference_price"])
        lines += [f"Условный сценарий после проверок: до ${permitted:.2f} в {selected}; "
                  f"${available - permitted:.2f} оставить.",
                  f"Риск-множитель {contract['risk_multiplier']:.2f}; данные риска {contract['risk_as_of']}.",
                  f"Справочная цена ${price:.4f} от {candidate['price_as_of']}; "
                  f"примерно {permitted / price:.4f} доли до комиссии. Это не будущая цена исполнения."]
    else:
        lines.append("Условного кандидата или свежего риск-лимита нет; сохранить весь остаток.")
    lines.append("Сценарий не резервирует деньги и не записывает сделку. Только ручное исполнение и подтверждение.")
    return "\n".join(lines)


def answer(cfg, conn, question: str, *, client=None) -> dict[str, Any]:
    from services.agent_runner import AgentRunner
    if core_ig_qs.enabled(cfg) and _policy_question(question):
        return {"status": "ok", "answer": _policy_answer(core_ig_qs.current_config(cfg, conn)),
                "cost_usd": 0.0, "llm_api_calls": 0, "explanation_method": "DETERMINISTIC_POLICY",
                "suggested_commands": [], "manual_execution_only": True}
    payload = _compact_context(cfg, conn, question)
    complex_markers = ("compare", "why", "почему", "сравни", "analy", "анализ")
    task_type = (
        "portfolio_question_analysis"
        if any(marker in question.lower() for marker in complex_markers)
        else "portfolio_status_lookup"
    )
    # The provider enforces task caps independently of the caller's request.
    # Isolate this output allowance from shared policy and monetary limits.
    call_cfg = copy.copy(cfg)
    call_cfg.strategy = copy.deepcopy(cfg.strategy)
    task_caps = call_cfg.strategy.setdefault("llm_budget", {}).setdefault("max_completion_tokens_by_task", {})
    task_caps[task_type] = 4000 if task_type == "portfolio_question_analysis" else 2200
    result = AgentRunner(call_cfg, conn, job_name=JOB_NAME, client=client).run(
        agent_name=AGENT_NAME, task_type=task_type, prompt_file=PROMPT,
        payload=payload, schema_model=PortfolioCopilotOutput,
        max_tokens=4000 if task_type == "portfolio_question_analysis" else 2200,
        max_repair_attempts=1, allow_provider_retry=False, request_timeout_seconds=60,
        mode="core" if core_ig_qs.enabled(cfg) else None,
    )
    if not result.ok or not result.data:
        return {"status": result.status, "answer": None, "cost_usd": result.cost_usd,
                "error": result.error}
    data = dict(result.data)
    original = data.get("suggested_commands") or []
    data["suggested_commands"] = [command for command in original
                                   if str(command).split() and str(command).split()[0] in READ_COMMANDS]
    review = {"invalid_commands_removed": [c for c in original if c not in data["suggested_commands"]]}
    if _contribution_question(question) and payload.get("contribution_contract"):
        data["answer"] = _render_plan(payload["contribution_contract"], data.get("preferred_scenario_ticker"))
        data["contribution_contract"] = payload["contribution_contract"]
        review["model_dollar_text_not_execution_authority"] = True
    return {"status": "ok", **data, "output_review": review,
            "agent_run_id": result.agent_run_id, "cost_usd": result.cost_usd}
