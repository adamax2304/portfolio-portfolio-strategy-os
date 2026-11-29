"""Advisory-only monitor for open speculative positions."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from services import agent_storage, db
from services.agent_context import compact_news
from services.agent_schemas import SpeculativePositionMonitorOutput

AGENT_NAME = "speculative_position_monitor"
PROMPT = "prompts/agents/speculative_position_monitor.md"


def _quote_value(quote, field: str):
    return quote.get(field) if isinstance(quote, dict) else getattr(quote, field, None)


def _days_held(conn, ticker: str) -> int:
    row = conn.execute(
        """SELECT MIN(executed_at) AS opened_at FROM transactions
           WHERE ticker=? AND mode='speculative' AND action='buy'""",
        (ticker.upper(),),
    ).fetchone()
    if not row or not row["opened_at"]:
        return 0
    try:
        return max((datetime.now() - datetime.fromisoformat(row["opened_at"])).days, 0)
    except (TypeError, ValueError):
        return 0


def run(cfg, conn, provider, *, client=None,
        tickers: list[str] | None = None) -> dict[str, Any]:
    from services.agent_runner import AgentRunner
    holdings = [dict(row) for row in db.get_holdings(conn, mode="speculative")]
    requested = {str(ticker).upper() for ticker in (tickers or []) if ticker}
    if requested:
        holdings = [holding for holding in holdings
                    if str(holding.get("ticker") or "").upper() in requested]
    if not holdings:
        return {"status": "no_positions", "reviews": [], "alerts": [],
                "calls": 0, "cost_usd": 0.0}
    runner = AgentRunner(cfg, conn, job_name="speculative_position_monitor", client=client)
    quotes = provider.get_quotes([h["ticker"] for h in holdings], use_cache=True)
    reviews = []
    alerts = []
    calls = 0
    cost = 0.0
    for holding in holdings[:5]:
        ticker = holding["ticker"].upper()
        quote = quotes.get(ticker)
        current_price = _quote_value(quote, "price") if quote is not None else None
        pnl_pct = ((current_price / float(holding["avg_price"]) - 1) * 100
                   if current_price and float(holding["avg_price"] or 0) > 0 else None)
        days_held = _days_held(conn, ticker)
        payload = {
            "position": {**holding, "current_price": current_price,
                         "unrealized_pnl_pct": pnl_pct, "days_held": days_held},
            "exit_rules": {
                "stop_loss": cfg.speculative_cfg.get("stop_loss", {}),
                "take_profit": cfg.speculative_cfg.get("take_profit", {}),
                "max_holding_days": cfg.speculative_cfg.get("max_holding_days", {}),
            },
            "technicals": {field: _quote_value(quote, field) for field in
                           ("rsi", "ma20", "ma50", "ma200", "volume_ratio")
                           if quote is not None},
            "classified_news": compact_news(agent_storage.recent_news_reviews(conn, ticker, 10)),
        }
        ttl = float(cfg.agent_system_cfg.get("cache_ttl_hours", {}).get(AGENT_NAME, 24))
        review = agent_storage.cached_agent_output(
            conn, AGENT_NAME, ticker, "speculative", ttl, payload
        )
        source_agent_run_id = None
        if review is None:
            result = runner.run(
                agent_name=AGENT_NAME, task_type="position_monitoring_analysis", prompt_file=PROMPT,
                payload=payload, schema_model=SpeculativePositionMonitorOutput,
                max_tokens=800, ticker=ticker, mode="speculative",
            )
            calls += 1
            cost += result.cost_usd
            if not result.ok or not result.data:
                continue
            review = result.data
            source_agent_run_id = result.agent_run_id
        if review["ticker"].upper() != ticker:
            continue
        review["ticker"] = ticker
        review["days_held"] = days_held
        if source_agent_run_id is not None:
            agent_storage.save_speculative_position_review(conn, review, source_agent_run_id)
        reviews.append(review)
        if review["position_status"] != "no_action":
            alerts.append(review)
    return {"status": "ok" if reviews else "fallback_rules", "reviews": reviews,
            "alerts": alerts, "calls": calls, "cost_usd": round(cost, 6)}


def render_alert(review: dict[str, Any]) -> str:
    red_flags = "; ".join(review.get("red_flags") or []) or "None reported"
    action = str(review["recommended_action"]).replace("_", " ")
    catalyst = str(review["catalyst_status"]).replace("_", " ")
    momentum = str(review["momentum_status"]).replace("_", " ")
    return "\n".join([
        f"🧭 SPECULATIVE POSITION · {review['ticker']}",
        f"Agent view: {action}",
        "",
        f"Catalyst: {catalyst} · Momentum: {momentum}",
        f"Days held: {review['days_held']}",
        f"Reason: {review['reason']}",
        f"Risks: {red_flags}",
        "",
        "Review only · all position decisions remain manual.",
    ])
