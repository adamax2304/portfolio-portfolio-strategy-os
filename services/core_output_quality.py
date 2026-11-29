"""Narrow checks for demonstrated CORE reasoning errors, not investment scoring."""
from __future__ import annotations

import copy
import re

VERSION = "CORE-OUTPUT-CHECK-v1.1"
PROMPT_NOTICE = (
    "CORE output checks: beta is not correlation; neither gold nor managed futures "
    "guarantees an uncorrelated return or a hedge. Internal account/target reconciliation "
    "is not a business catalyst or a public web-research question. Financial reconciliation "
    "and industry facts still require primary evidence. Research READY is not a BUY."
)


def internal_question(text):
    return bool(re.search(
        r"broker\s+(?:cash|balance|account)|(?:user|our|my|internal)\s+(?:account|cash|budget|holdings)|"
        r"thematic\s+(?:target|weight)|approved\s+(?:portfolio\s+)?target\s+(?:weight|distribution)|"
        r"(?:account|portfolio)\s+reconciliation|reconcil\w*\s+(?:cash|portfolio|account)",
        str(text), re.I))


def bad_correlation(text):
    text = str(text or "")
    if re.search(r"not\s+(?:a\s+)?correlation|does not guarantee|cannot guarantee|not guaranteed|"
                 r"beta is not|не гарант|не равн", text, re.I):
        return False
    mismatch = re.search(r"correlation[^.;]{0,65}\([^)]{0,35}\bbeta\b|"
                         r"\bbeta\s+(?:proves|means|equals|implies)\b[^.;]{0,40}correlation", text, re.I)
    unqualified_hedge = (re.search(r"\buncorrelated\b", text, re.I)
                         and not re.search(r"may|can|potential|historical|measured|estimate", text, re.I))
    return bool(mismatch or unqualified_hedge)


def review(output):
    """Append an auditable correction; never strengthen admission or confidence."""
    result = copy.deepcopy(output)
    issues = []
    requests = []
    for request in result.get("research_requests") or []:
        if internal_question(request.get("question")):
            issues.append({"code": "PRIVATE_ACCOUNT_IS_NOT_WEB_RESEARCH", "original": request})
        else:
            requests.append(request)
    if "research_requests" in result:
        result["research_requests"] = requests
    critical = []
    for gap in result.get("critical_evidence_gaps") or []:
        if internal_question(gap):
            issues.append({"code": "ACCOUNT_DEPENDENCY_IS_NOT_RESEARCH_GAP", "original": gap})
            result.setdefault("operational_dependencies", []).append(gap)
        else:
            critical.append(gap)
    if "critical_evidence_gaps" in result:
        result["critical_evidence_gaps"] = critical
    catalysts = []
    for catalyst in result.get("catalysts") or []:
        if isinstance(catalyst, str) and (internal_question(catalyst) or re.search(
                r"(?:finaliz|confirm|reconcil)\w*.*(?:portfolio|allocation|thematic|target)|"
                r"(?:portfolio\s+target|thematic\s+weight|account).*reconcil", catalyst, re.I)):
            issues.append({"code": "ADMINISTRATIVE_GATE_IS_NOT_CATALYST", "original": catalyst})
        else:
            catalysts.append(catalyst)
    if "catalysts" in result:
        result["catalysts"] = catalysts
    role = result.get("asset_role_assessment")
    if isinstance(role, dict) and bad_correlation(role.get("reasoning")):
        issues.append({"code": "UNSUPPORTED_CORRELATION_ASSERTION", "original": role["reasoning"]})
        role["reasoning"] = "The fund's diversification role does not establish zero correlation or guarantee downside protection."
    for key in ("summary", "bull_case", "claims"):
        value = result.get(key)
        rows = value if isinstance(value, list) else [value] if isinstance(value, str) else []
        retained = []
        for row in rows:
            text = row.get("claim", "") if isinstance(row, dict) else row
            if bad_correlation(text):
                issues.append({"code": "UNSUPPORTED_CORRELATION_ASSERTION", "original": row})
            else:
                retained.append(row)
        if isinstance(value, list):
            result[key] = retained
        elif isinstance(value, str) and len(retained) != len(rows):
            result[key] = "Diversification is a potential portfolio role, not proof of zero correlation or a guaranteed hedge."
    if issues:
        result["core_output_review"] = {"version": VERSION, "issues": issues,
                                        "status": "CORRECTED_RESEARCH_ONLY"}
        if result.get("decision_support") == "supports_signal":
            result["decision_support"] = "neutral"
    return result


def applies(agent_name, mode, payload):
    if mode and str(mode).lower() not in {"core", "core_ig_qs"}:
        return False
    if payload.get("historical_replay") or payload.get("point_in_time") or "auditor" in agent_name:
        return False
    return str(mode or "").lower() in {"core", "core_ig_qs"} or agent_name in {
        "portfolio_copilot", "core_ig_qs_assessment", "core_ig_qs_research_planner"}
