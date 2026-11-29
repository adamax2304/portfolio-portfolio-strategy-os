"""Weekly report-only calibration; never edits strategy.yaml."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import json
from typing import Any

from services import agent_storage
from services.agent_schemas import CalibrationOutput

AGENT_NAME = "calibration_agent"
PROMPT = "prompts/agents/calibration_agent.md"
MIN_SAMPLE = 30


def _enrich_outcomes(conn, decisions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach only outcomes observable in stored snapshots; never fetch or infer."""
    now = datetime.now()
    for item in decisions:
        try:
            created = datetime.fromisoformat(str(item["created_at"]))
        except (TypeError, ValueError):
            continue
        entry = item.get("price_at_decision")
        if not entry:
            continue
        for days in (7, 30):
            target = created + timedelta(days=days)
            if target > now:
                item[f"return_{days}d_pct"] = None
                continue
            row = conn.execute(
                """SELECT price, snapshot_at FROM price_snapshots
                   WHERE ticker=? AND snapshot_at>=? AND price IS NOT NULL
                   ORDER BY snapshot_at ASC LIMIT 1""",
                (item["ticker"], target.isoformat(timespec="seconds")),
            ).fetchone()
            item[f"return_{days}d_pct"] = (
                round((float(row["price"]) / float(entry) - 1.0) * 100.0, 2)
                if row and float(entry) > 0 else None
            )
            item[f"outcome_snapshot_{days}d"] = row["snapshot_at"] if row else None
    return decisions


def run(cfg, conn, *, client=None) -> dict[str, Any]:
    from services.agent_runner import AgentRunner
    end = date.today()
    start = end - timedelta(days=30)
    decisions = [dict(row) for row in conn.execute(
        """SELECT created_at, ticker, mode, candidate_score, passed_hard_gates,
                  rejected_reason, price_at_decision, rsi, drawdown_pct,
                  valuation_state, macro_state, agent_verdict, agent_confidence,
                  final_action
           FROM decision_audit WHERE created_at>=? ORDER BY id DESC LIMIT 200""",
        (start.isoformat(),),
    ).fetchall()]
    decisions = _enrich_outcomes(conn, decisions)
    signals = [dict(row) for row in conn.execute(
        """SELECT created_at, ticker, mode, score, confidence, status,
                  sent_to_telegram FROM trade_signals WHERE created_at>=?
           ORDER BY id DESC LIMIT 200""", (start.isoformat(),),
    ).fetchall()]
    emerging_outcomes = []
    for row in conn.execute(
        """SELECT candidate_id,ticker,horizon_days,discovery_as_of,evaluated_at,
                  thesis_fingerprint,outcome_json,status
             FROM emerging_attribution
            WHERE evaluated_at>=? AND status='EVALUATED'
            ORDER BY evaluated_at DESC LIMIT 200""",
        (start.isoformat(),),
    ).fetchall():
        item = dict(row)
        try:
            item["outcome"] = json.loads(item.pop("outcome_json") or "{}")
        except (TypeError, json.JSONDecodeError):
            item["outcome"] = {}
        emerging_outcomes.append(item)
    terminal_outcomes = [dict(row) for row in conn.execute(
        """SELECT s.mode, COALESCE(
                    CASE WHEN mo.outcome IN ('result_win','result_loss') THEN mo.outcome END,
                    CASE WHEN mm.outcome IN ('result_win','result_loss') THEN mm.outcome END
                  ) AS outcome
             FROM trade_signals s
             LEFT JOIN trade_signal_outcomes mo ON mo.signal_id=s.id
             LEFT JOIN trade_signal_model_outcomes mm ON mm.signal_id=s.id
            WHERE s.sent_to_telegram=1 AND s.created_at>=?""",
        (start.isoformat(),),
    ).fetchall()]
    terminal_outcomes = [row for row in terminal_outcomes if row.get("outcome")]
    mode_counts: dict[str, int] = {}
    for row in terminal_outcomes:
        mode = str(row.get("mode") or "unknown")
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
    if len(terminal_outcomes) < MIN_SAMPLE:
        report = {
            "status": "insufficient_sample_size", "period_start": start.isoformat(),
            "period_end": end.isoformat(), "summary": (
                f"Only {len(terminal_outcomes)} terminal signal outcomes; "
                f"at least {MIN_SAMPLE} are required before calibration."
            ), "rejected_winners": [], "false_positives": [],
            "threshold_suggestions": [], "recommendations": [],
            "outcomes_by_mode": mode_counts,
            "do_not_auto_apply": True, "calls": 0, "cost_usd": 0.0,
        }
        agent_storage.save_calibration_report(conn, report, 0)
        return report
    payload = {
        "period_start": start.isoformat(), "period_end": end.isoformat(),
        "decision_audit": decisions, "trade_signals": signals,
        "emerging_discovery_outcomes": emerging_outcomes,
        "current_thresholds": {
            key: value for key, value in cfg.trade_signals_cfg.items()
            if key.startswith("min_score_") or key.startswith("upgrade_")
        },
        "instruction": "Report suggestions only. Never edit configuration.",
    }
    result = AgentRunner(cfg, conn, job_name="weekly_calibration", client=client).run(
        agent_name=AGENT_NAME, task_type="calibration_analysis", prompt_file=PROMPT,
        payload=payload, schema_model=CalibrationOutput, max_tokens=1400,
    )
    if not result.ok or not result.data:
        return {"status": result.status, "calls": 1, "cost_usd": result.cost_usd,
                "error": result.error}
    report = result.data
    report["do_not_auto_apply"] = True
    agent_storage.save_calibration_report(conn, report, result.agent_run_id)
    return {**report, "calls": 1, "cost_usd": result.cost_usd}
