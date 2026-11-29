"""Post-close analysis for speculative ideas; no trading side effects."""
from __future__ import annotations

import json
from typing import Any

from services import agent_storage
from services.agent_schemas import SpeculativePostMortemOutput

AGENT_NAME = "speculative_post_mortem"
PROMPT = "prompts/agents/speculative_post_mortem.md"


def run(cfg, conn, ticker: str, *, client=None) -> dict[str, Any]:
    from services.agent_runner import AgentRunner
    ticker = ticker.upper()
    transactions = [dict(row) for row in conn.execute(
        """SELECT action, price, quantity, amount, note, executed_at
           FROM transactions WHERE ticker=? AND mode='speculative'
           ORDER BY executed_at""", (ticker,),
    ).fetchall()]
    signal_row = conn.execute(
        """SELECT * FROM trade_signals WHERE ticker=? AND mode='speculative'
           ORDER BY id DESC LIMIT 1""", (ticker,),
    ).fetchone()
    if not transactions and not signal_row:
        return {"status": "no_data", "ticker": ticker, "calls": 0, "cost_usd": 0.0}
    signal = dict(signal_row) if signal_row else None
    if signal and signal.get("source_payload_json"):
        try:
            signal["source_payload"] = json.loads(signal["source_payload_json"])
        except (TypeError, json.JSONDecodeError):
            pass
    payload = {
        "ticker": ticker,
        "original_signal": signal,
        "transactions": transactions,
        "position_reviews": agent_storage.recent_speculative_position_reviews(conn, ticker, 20),
        "classified_news": agent_storage.recent_news_reviews(conn, ticker, 20),
        "instruction": "Use unknown where outcome data is absent. Do not invent prices.",
    }
    result = AgentRunner(cfg, conn, job_name="speculative_post_mortem", client=client).run(
        agent_name=AGENT_NAME, task_type="trade_post_mortem", prompt_file=PROMPT,
        payload=payload, schema_model=SpeculativePostMortemOutput, max_tokens=1000,
        ticker=ticker, mode="speculative",
    )
    if not result.ok or not result.data:
        return {"status": result.status, "ticker": ticker, "calls": 1,
                "cost_usd": result.cost_usd, "error": result.error}
    if result.data["ticker"].upper() != ticker:
        return {"status": "ticker_mismatch", "ticker": ticker, "calls": 1,
                "cost_usd": result.cost_usd}
    result.data["ticker"] = ticker
    return {"status": "ok", **result.data, "calls": 1, "cost_usd": result.cost_usd,
           "agent_run_id": result.agent_run_id}
