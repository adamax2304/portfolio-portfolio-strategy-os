"""Runtime build identity for long-lived Portfolio OS processes."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT
from services import db


OPPORTUNITY_DISCOVERY_VERSION = "3.2"
BUSINESS_CHANGE_VERSION = "3.2"
EXPECTATION_CHANGE_VERSION = "3.1"
SHARED_WEB_RESEARCH_VERSION = "1.0"
CORE_STRATEGY_VERSION = "IG_QS_V1_4"
SPECULATIVE_SWING_VERSION = "1.5"
EMERGING_DISCOVERY_VERSION = "2.2"

_SOURCE_FILES = (
    "services/runtime_identity.py",
    "services/scheduler.py",
    "services/routine.py",
    "services/opportunity_universe.py",
    "services/opportunity_evidence.py",
    "services/business_change.py",
    "services/expectation_change.py",
    "services/opportunity_research.py",
    "services/opportunity_capital_safety.py",
    "services/opportunity_classification.py",
    "services/issuer_identity.py",
    "services/issuer_taxonomy_audit.py",
    "services/opportunity_research_completeness.py",
    "services/opportunity_web_research.py",
    "services/web_research_gateway.py",
    "services/emerging_discovery.py",
    "services/emerging_research_integrity.py",
    "services/agent_schemas.py",
    "services/agents/emerging_common.py",
    "services/agents/emerging_discovery_analyst.py",
    "services/agents/emerging_theme_mapper.py",
    "services/agents/emerging_business_analyst.py",
    "prompts/agents/emerging_discovery_analyst.md",
    "prompts/agents/emerging_theme_mapper.md",
    "prompts/agents/emerging_business_analyst.md",
    "services/trade_signals.py",
    "services/armed_watch.py",
    "services/intraday_setup.py",
    "services/correlated_underlying.py",
    "services/sec_filings.py",
    "services/valuation_context.py",
    "services/core_research.py",
    "services/core_ai_cycle.py",
    "services/core_strategy.py",
    "services/core_pacing.py",
    "services/core_portfolio_manager.py",
    "services/core_portfolio_steward.py",
    "services/core_ig_qs.py",
    "services/core_strategy_context.py",
    "services/portfolio_guardian.py",
    "services/core_portfolio_reconciliation.py",
    "services/core_budget.py",
    "services/core_telegram.py",
    "services/telegram_bot.py",
    "services/core_output_quality.py",
    "services/core_intelligence.py",
    "services/core_financial_reconciliation.py",
    "services/core_data_freshness.py",
    "services/agents/portfolio_copilot.py",
    "prompts/agents/portfolio_copilot_igqs_v2.md",
    "data/core_strategy_context_2026-11-26.json",
    "data/core_strategy_context_recovered_2026-11-26.json",
    "data/core_user_value_snapshot_2026-11-26.json",
    "services/core_ig_qs_research.py",
    "prompts/agents/core_ig_qs_assessment.md",
    "services/digest.py",
    "services/mexc_spec_routine.py",
    "services/speculative_swing.py",
    "services/event_calendar.py",
    "services/speculative_risk.py",
    "services/public_narrative.py",
    "services/agent_context.py",
    "services/agent_runner.py",
    "services/agent_storage.py",
    "services/llm_router.py",
    "services/llm_openrouter.py",
    "services/llm_budget.py",
    "services/agents/news_event_classifier.py",
    "services/agents/research_agent.py",
    "services/agents/core_thesis_monitor.py",
    "services/agents/core_allocation_review.py",
    "prompts/agents/core_portfolio_steward.md",
    "services/agents/speculative_catalyst_validator.py",
    "services/agents/signal_review_agent.py",
    "prompts/agents/core_thesis_monitor.md",
    "prompts/agents/core_allocation_review.md",
    "services/mexc_stock_futures.py",
    "services/db.py",
    "services/prices.py",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(131072), b""):
                digest.update(chunk)
    except OSError:
        digest.update(b"missing")
    return digest.hexdigest()


def build_identity(cfg: Any, process_role: str) -> dict[str, Any]:
    source = hashlib.sha256()
    for relative in _SOURCE_FILES:
        path = PROJECT_ROOT / relative
        source.update(relative.encode("utf-8"))
        source.update(_sha256_file(path).encode("ascii"))
    config_path = PROJECT_ROOT / "data" / "strategy.yaml"
    watchlist_path = PROJECT_ROOT / "data" / "watchlist.yaml"
    issuer_registry_path = PROJECT_ROOT / "data" / "issuer_identity_registry.yaml"
    strategy_hash = _sha256_file(config_path)
    config_digest = hashlib.sha256(
        (
            strategy_hash
            + _sha256_file(watchlist_path)
            + _sha256_file(issuer_registry_path)
        ).encode("ascii")
    ).hexdigest()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return {
        "process_role": process_role,
        "pid": os.getpid(),
        "build_id": source.hexdigest()[:16],
        "started_at": started_at,
        "config_hash": config_digest[:16],
        "strategy_hash": strategy_hash[:16],
        "versions": {
            "opportunity_discovery": OPPORTUNITY_DISCOVERY_VERSION,
            "business_change": BUSINESS_CHANGE_VERSION,
            "expectation_change": EXPECTATION_CHANGE_VERSION,
            "shared_web_research": SHARED_WEB_RESEARCH_VERSION,
            "core_strategy": CORE_STRATEGY_VERSION,
            "speculative_swing": SPECULATIVE_SWING_VERSION,
            "emerging_discovery": EMERGING_DISCOVERY_VERSION,
        },
    }


def register(cfg: Any, conn: Any, process_role: str) -> dict[str, Any]:
    identity = build_identity(cfg, process_role)
    identity["runtime_id"] = db.register_runtime_build(conn, identity)
    return identity


def latest(conn: Any, process_role: str = "scheduler") -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT * FROM scheduler_runtime_builds WHERE process_role=?
           ORDER BY id DESC LIMIT 1""",
        (process_role,),
    ).fetchone()
    if not row:
        return None
    return dict(row)
