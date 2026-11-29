"""Legacy daily-analysis contract executed through the central LLM router."""
from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.config import PROJECT_ROOT

log = logging.getLogger("llm")

_ACTION = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"},
        "sector": {"type": "string"},
        "action": {"type": "string"},
        "reason": {"type": "string"},
        "confidence": {"type": "number"},
        "position_size_suggestion": {"type": "string"},
    },
    "required": ["ticker", "sector", "action", "reason", "confidence", "position_size_suggestion"],
    "additionalProperties": False,
}
_NAMED_REASON = {
    "type": "object",
    "properties": {"ticker": {"type": "string"}, "reason": {"type": "string"}},
    "required": ["ticker", "reason"],
    "additionalProperties": False,
}
_SELL = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"}, "action": {"type": "string"}, "reason": {"type": "string"},
    },
    "required": ["ticker", "action", "reason"],
    "additionalProperties": False,
}
_WATCH = {
    "type": "object",
    "properties": {
        "ticker": {"type": "string"}, "sector": {"type": "string"},
        "op": {"type": "string"}, "note": {"type": "string"},
    },
    "required": ["ticker", "sector", "op", "note"],
    "additionalProperties": False,
}
_ALERT = {
    "type": "object",
    "properties": {
        "mode": {"type": "string"}, "ticker": {"type": "string"},
        "alert_type": {"type": "string"}, "message": {"type": "string"},
    },
    "required": ["mode", "ticker", "alert_type", "message"],
    "additionalProperties": False,
}

OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "market_summary": {"type": "string"},
        "core_actions": {"type": "array", "items": _ACTION},
        "opportunity_actions": {"type": "array", "items": _ACTION},
        "speculative_actions": {"type": "array", "items": _ACTION},
        "do_not_buy": {"type": "array", "items": _NAMED_REASON},
        "sell_or_trim": {"type": "array", "items": _SELL},
        "watchlist_updates": {"type": "array", "items": _WATCH},
        "alerts": {"type": "array", "items": _ALERT},
    },
    "required": [
        "market_summary", "core_actions", "opportunity_actions", "speculative_actions",
        "do_not_buy", "sell_or_trim", "watchlist_updates", "alerts",
    ],
    "additionalProperties": False,
}

REQUIRED_KEYS = set(OUTPUT_SCHEMA["required"])


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _DailyAction(_StrictModel):
    ticker: str
    sector: str
    action: str
    reason: str
    confidence: float
    position_size_suggestion: str


class _DailyNamedReason(_StrictModel):
    ticker: str
    reason: str


class _DailySell(_StrictModel):
    ticker: str
    action: str
    reason: str


class _DailyWatch(_StrictModel):
    ticker: str
    sector: str
    op: str
    note: str


class _DailyAlert(_StrictModel):
    mode: str
    ticker: str
    alert_type: str
    message: str


class DailyAnalysisOutput(_StrictModel):
    market_summary: str
    core_actions: list[_DailyAction]
    opportunity_actions: list[_DailyAction]
    speculative_actions: list[_DailyAction]
    do_not_buy: list[_DailyNamedReason]
    sell_or_trim: list[_DailySell]
    watchlist_updates: list[_DailyWatch]
    alerts: list[_DailyAlert]


def _system_prompt(cfg) -> str:
    base_path = PROJECT_ROOT / "prompts" / "daily_system_prompt.md"
    base = base_path.read_text(encoding="utf-8") if base_path.exists() else ""
    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        strategy_essentials = {
            "active_core_strategy": core_ig_qs.STRATEGY_ID,
            "approved_core_tickers": sorted(core_ig_qs.settings(cfg).get("targets") or {}),
            "core_action_authority": "IG-QS only; this legacy daily analyst is market/opportunity context, not a CORE decision maker",
            "required_empty_outputs": ["core_actions", "sell_or_trim", "CORE alerts"],
            "legacy_sector_targets": "retired for new CORE advice",
        }
    else:
        strategy_essentials = {
            "target_allocations": cfg.target_allocations,
            "correlation_guardrail": cfg.correlation_guardrail,
            "risk_rules": cfg.risk_rules,
            "sell_trim_rules": cfg.sell_trim_rules,
            "scoring_thresholds": {
                k: v.get("include_in_report_if") for k, v in cfg.scoring.items()
            },
            "confidence_caveat": cfg.llm_cfg.get("confidence_caveat", ""),
        }
    return (
        base
        + "\n\n## Strategy parameters (authoritative — obey exactly)\n```json\n"
        + json.dumps(strategy_essentials, ensure_ascii=False, indent=2)
        + "\n```\n"
    )


def build_context(cfg, report: dict, news: list[dict] | None = None,
                  whale_13f: list[dict] | None = None,
                  insider: list[dict] | None = None,
                  opportunities: list[dict] | None = None,
                  journal: list[dict] | None = None) -> dict[str, Any]:
    p = report["portfolio"]
    from services import core_ig_qs
    ig_qs_active = report.get("active_core_strategy") == core_ig_qs.STRATEGY_ID
    return {
        "date": report["date"],
        "active_core_strategy": report.get("active_core_strategy"),
        "portfolio_state": {
            "long_term_book_value": p["long_term_book_value"],
            "total_pnl_core": p["total_pnl_core"],
            "total_pnl_pct_core": p["total_pnl_pct_core"],
            "positions": [
                {k: pos[k] for k in ("ticker", "sector", "mode", "unrealized_pnl_pct")}
                for pos in p["positions"]
            ],
            "unpriced": p["unpriced"],
        },
        "sector_weights": report["sector_weights"],
        "correlation_guardrail": report["correlation_guardrail"],
        "macro_kill_switch_active": report["macro_kill_switch_active"],
        "speculative_sleeve": report["speculative_sleeve"],
        "rule_based_buy_candidates": report["buy_candidates"],
        "rule_based_do_not_buy": report.get("do_not_buy", []),
        "overheated": report["overheated"],
        "limit_violations": [] if ig_qs_active else report["limit_violations"],
        "sell_trim_signals": [] if ig_qs_active else report.get("sell_trim", []),
        "speculative": report.get("speculative", {}),
        "opportunities": opportunities or [],
        "filtered_news": news or [],
        "whale_flow": {"form_13f": whale_13f or [], "form_4_insider": insider or []},
        "journal_recent": journal or [],
    }


def analyze(cfg, context: dict, *, conn=None, client=None) -> dict[str, Any] | None:
    """Returns the validated §14 JSON, {"_parse_error": True, "raw": ...} on
    persistent failure, or None when the LLM is not configured."""
    if not cfg.is_openrouter_ready() or conn is None:
        log.info("central LLM router not configured — staying rule-based")
        return None
    from services.agent_runner import AgentRunner
    llm_cfg = cfg.llm_cfg
    result = AgentRunner(cfg, conn, job_name="legacy_daily_analysis", client=client).run(
        agent_name="daily_portfolio_analyst",
        task_type="daily_portfolio_analysis",
        system_prompt=_system_prompt(cfg),
        payload=context,
        schema_model=DailyAnalysisOutput,
        max_tokens=min(int(llm_cfg.get("max_tokens", 8000)), 4000),
        max_repair_attempts=int(llm_cfg.get("repair_retries", 2)),
    )
    if result.ok and result.data is not None:
        return result.data
    if result.status in {"invalid_json", "schema_error", "truncated"}:
        return {"_parse_error": True, "raw": result.error or result.status}
    return None
