"""Strategy Analytics Dashboard (v3.0) — consolidates the aggregations
built across the "Speculative Trader Mode v3.0" initiative (Setup
Classification Memory, Regime Memory, Decision Attribution, Human Feedback
Loop) into one view. Adds no new data collection of its own beyond
db.average_agent_impact(); this module is purely a combine-and-render
layer over queries that already exist and are independently tested.
"""
from __future__ import annotations

from typing import Any

from services import db


def build_dashboard(conn) -> dict[str, Any]:
    return {
        "win_rate_by_setup_type": db.win_rate_by_setup_type(conn),
        "win_rate_by_regime": db.win_rate_by_regime(conn),
        "agent_impact": db.average_agent_impact(conn),
        "common_skip_reasons": db.common_skip_reasons(conn),
    }


def render_dashboard(dashboard: dict[str, Any]) -> str:
    lines = ["STRATEGY ANALYTICS DASHBOARD", ""]

    lines.append("By setup type:")
    if dashboard["win_rate_by_setup_type"]:
        for r in dashboard["win_rate_by_setup_type"]:
            lines.append(f"  {r['setup_type']}: {r['wins']}W/{r['losses']}L "
                        f"({r['win_rate_pct']:.0f}% win rate, n={r['total']})")
    else:
        lines.append("  no graded signals with a setup_type yet")
    lines.append("")

    lines.append("By market regime:")
    if dashboard["win_rate_by_regime"]:
        for r in dashboard["win_rate_by_regime"]:
            lines.append(f"  {r['regime']}: {r['wins']}W/{r['losses']}L "
                        f"({r['win_rate_pct']:.0f}% win rate, n={r['total']})")
    else:
        lines.append("  no graded signals with a market_regime yet")
    lines.append("")

    lines.append("By pipeline stage (average score impact):")
    if dashboard["agent_impact"]:
        for r in dashboard["agent_impact"]:
            lines.append(f"  {r['agent_name']}: {r['avg_impact']:+.1f} (n={r['count']})")
    else:
        lines.append("  no decision attribution data yet")
    lines.append("")

    lines.append("Most common skip reasons:")
    if dashboard["common_skip_reasons"]:
        for r in dashboard["common_skip_reasons"]:
            lines.append(f"  {r['reason_code']}: {r['count']}x")
    else:
        lines.append("  no skip reasons recorded yet")

    return "\n".join(lines)
