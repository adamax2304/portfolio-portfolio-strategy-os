"""Deterministic trade-signal feedback and threshold review.

This module never edits strategy.yaml. It waits for auditable terminal outcomes
(manual labels first, high-integrity replay observations second), then proposes
stricter score floors only after a configured sample size.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Any

from services import db

MODES = ("core", "opportunity", "speculative")


def _cfg(cfg) -> dict[str, Any]:
    value = cfg.strategy.get("signal_calibration", {})
    return value if isinstance(value, dict) else {}


def build_threshold_review(cfg, conn, *, persist: bool = True) -> dict[str, Any]:
    settings = _cfg(cfg)
    lookback_days = max(int(settings.get("lookback_days", 90)), 1)
    min_sample = max(int(settings.get("min_decided_per_mode", 30)), 30)
    tighten_below = float(settings.get("tighten_if_win_rate_below_pct", 45))
    step = max(float(settings.get("tighten_step_points", 5)), 0.0)
    maximum = min(max(float(settings.get("max_threshold", 95)), 0.0), 100.0)
    cutoff = (datetime.now() - timedelta(days=lookback_days)).isoformat(timespec="seconds")
    rows = [dict(row) for row in db.calibration_signal_outcomes_since(conn, cutoff)]
    rows = [row for row in rows if int(row.get("sent_to_telegram") or 0) == 1]

    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_mode[str(row.get("mode") or "unknown")].append(row)

    stats: dict[str, dict[str, Any]] = {}
    suggestions: list[dict[str, Any]] = []
    for mode in MODES:
        items = by_mode.get(mode, [])
        decided = [item for item in items if item.get("outcome") in {
            "result_win", "result_loss",
        }]
        wins = sum(item["outcome"] == "result_win" for item in decided)
        losses = sum(item["outcome"] == "result_loss" for item in decided)
        win_rate = round(wins / len(decided) * 100.0, 1) if decided else None
        stats[mode] = {
            "labeled": len(items), "decided": len(decided), "wins": wins,
            "losses": losses, "win_rate_pct": win_rate,
            "sample_required": min_sample,
        }
        if len(decided) < min_sample or win_rate is None or win_rate >= tighten_below:
            continue
        key = f"min_score_{mode}"
        current = float(cfg.trade_signals_cfg.get(key, 0))
        suggested = min(current + step, maximum)
        if suggested <= current:
            continue
        suggestions.append({
            "config_path": f"trade_signals.{key}",
            "current_value": current,
            "suggested_value": suggested,
            "reason": (
                f"{mode} win rate is {win_rate:.1f}% over {len(decided)} decided "
                f"signals, below the {tighten_below:.1f}% pilot floor"
            ),
            "do_not_auto_apply": True,
        })

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "lookback_days": lookback_days,
        "status": "tightening_suggested" if suggestions else "collecting_or_stable",
        "stats": stats, "suggestions": suggestions,
        "auto_applied": False,
    }
    if persist:
        report["review_id"] = db.save_signal_threshold_review(
            conn, lookback_days, json.dumps(report, ensure_ascii=False),
        )
    return report


def render_threshold_review(report: dict[str, Any]) -> str:
    lines = ["Signal calibration (auditable outcomes, no auto-apply):"]
    for mode in MODES:
        stat = report.get("stats", {}).get(mode, {})
        rate = stat.get("win_rate_pct")
        rate_text = f"{rate:.1f}%" if isinstance(rate, (int, float)) else "n/a"
        lines.append(
            f"- {mode}: {stat.get('decided', 0)}/{stat.get('sample_required', 0)} "
            f"decided, WR {rate_text}"
        )
    for item in report.get("suggestions", []):
        lines.append(
            f"- SUGGEST: {item['config_path']} {item['current_value']:g} -> "
            f"{item['suggested_value']:g}; {item['reason']}"
        )
    if not report.get("suggestions"):
        lines.append("- No tightening proposal yet; thresholds stay unchanged.")
    return "\n".join(lines)
