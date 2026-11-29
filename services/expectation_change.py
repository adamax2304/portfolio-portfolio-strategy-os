"""Deterministic expectation-change discovery for Opportunity Mode.

This module deliberately does not decide whether to buy.  It turns structured
analyst, estimate, filing, IR, and price evidence into a bounded research
priority.  Missing provider access is represented as degraded data, never as
evidence that no revisions occurred.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import logging
from typing import Any, Callable, Protocol
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from services import corporate_actions

log = logging.getLogger("expectation_change")

RESEARCH_NOW = "RESEARCH_NOW"
WATCH = "WATCH"
IGNORE = "IGNORE"
RISK_REVIEW = "RISK_REVIEW"

SUBTYPES = {
    "RERATING", "QUALITY_DIP", "TURNAROUND", "CATALYST",
    "SPECIAL_SITUATION", "POST_EVENT",
}

DIVERGENCE_POSITIVE_NEGATIVE = "POSITIVE_EXPECTATION_NEGATIVE_PRICE"
DIVERGENCE_POSITIVE_FLAT = "POSITIVE_EXPECTATION_FLAT_PRICE"
DIVERGENCE_NEGATIVE_POSITIVE = "NEGATIVE_EXPECTATION_POSITIVE_PRICE"
DIVERGENCE_ALIGNED = "ALIGNED"

INFLECTION_TAGS = {
    "REVENUE_ACCELERATION", "SEGMENT_ACCELERATION", "MARGIN_INFLECTION", "BACKLOG_ACCELERATION",
    "ORDER_ACCELERATION", "FCF_INFLECTION", "CUSTOMER_MIX_CHANGE", "CAPACITY_EXPANSION",
    "NEW_END_MARKET", "BUSINESS_TRANSFORMATION",
}

STRONG_CONTRACT_TAGS = {
    "CUSTOMER_PREPAYMENT", "CAPACITY_RESERVATION", "NON_CANCELLABLE_BACKLOG",
    "LONG_TERM_SUPPLY", "SOLE_SOURCE", "GOVERNMENT_AWARD",
}

_TIER_A = {
    "goldman sachs", "jpmorgan", "jp morgan", "morgan stanley",
    "bank of america", "bofa", "ubs", "citi", "citigroup", "barclays",
    "jefferies", "deutsche bank",
}


class AnalystRevisionProvider(Protocol):
    name: str

    def analyst_actions(self, ticker: str) -> dict[str, Any]: ...


class EstimateRevisionProvider(Protocol):
    name: str

    def estimates(self, ticker: str) -> dict[str, Any]: ...


class PriceTargetProvider(Protocol):
    name: str

    def price_targets(self, ticker: str) -> dict[str, Any]: ...


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _frame_value(frame: Any, index: Any, column: str) -> float | None:
    try:
        if frame is None or getattr(frame, "empty", True):
            return None
        return _number(frame.loc[index, column])
    except (KeyError, TypeError, ValueError, AttributeError):
        return None


def _pct_change(old: Any, new: Any) -> float | None:
    previous = _number(old)
    current = _number(new)
    if previous in (None, 0.0) or current is None:
        return None
    return (current / previous - 1.0) * 100.0


def _http_json(url: str, params: dict[str, Any], *, timeout: float = 12.0) -> Any:
    request = Request(
        url + "?" + urlencode({key: value for key, value in params.items() if value is not None}),
        headers={"User-Agent": "portfolio-strategy-os/2.0"},
    )
    with urlopen(request, timeout=timeout) as response:  # nosec B310 - fixed HTTPS providers
        return json.loads(response.read().decode("utf-8"))


def institution_tier(name: Any, configured: dict[str, Any] | None = None) -> str:
    normalized = str(name or "").strip().lower()
    tiers = configured or {}
    for tier in ("A", "B", "C"):
        values = {str(value).strip().lower() for value in tiers.get(tier, [])}
        if normalized in values:
            return tier
    if normalized in _TIER_A:
        return "A"
    return "C" if not normalized else "B"


def _provider_result(name: str, *, status: str, data: list[dict[str, Any]] | None = None,
                     error: str | None = None, capability: str = "available") -> dict[str, Any]:
    return {
        "provider": name,
        "status": status,
        "capability": capability,
        "as_of": _now_iso(),
        "data": data or [],
        "error": error,
    }


def _provider_exception_result(name: str, exc: Exception) -> dict[str, Any]:
    """Preserve entitlement failures as capability state, not generic outages."""
    if isinstance(exc, HTTPError) and exc.code in {401, 403}:
        return _provider_result(
            name, status="entitlement_blocked", capability="plan_restricted",
            error=f"HTTP {exc.code}: provider entitlement does not include this endpoint",
        )
    return _provider_result(name, status="degraded", error=str(exc))


@dataclass
class FinnhubRevisionProvider:
    api_key: str
    timeout: float = 12.0
    name: str = "finnhub"

    def analyst_actions(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        try:
            rows = _http_json(
                "https://finnhub.io/api/v1/stock/upgrade-downgrade",
                {"symbol": ticker, "token": self.api_key}, timeout=self.timeout,
            )
            if isinstance(rows, dict) and rows.get("error"):
                return _provider_result(
                    self.name, status="degraded", error=str(rows["error"]),
                    capability="plan_restricted",
                )
            actions = []
            for row in rows if isinstance(rows, list) else []:
                actions.append({
                    "ticker": ticker.upper(),
                    "institution": row.get("company"),
                    "analyst": row.get("analyst"),
                    "previous_rating": row.get("fromGrade"),
                    "new_rating": row.get("toGrade"),
                    "action": row.get("action"),
                    "action_date": row.get("gradeTime") or row.get("time"),
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=actions)
        except Exception as exc:
            return _provider_exception_result(self.name, exc)

    def estimates(self, ticker: str) -> dict[str, Any]:
        # Deep forward estimates are plan-dependent.  The explicit status is
        # important: callers must not interpret an empty response as no change.
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        return _provider_result(
            self.name, status="not_queried", capability="plan_dependent",
            error="forward estimate entitlement is not assumed",
        )

    def price_targets(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        try:
            row = _http_json(
                "https://finnhub.io/api/v1/stock/price-target",
                {"symbol": ticker, "token": self.api_key}, timeout=self.timeout,
            )
            if not isinstance(row, dict) or row.get("error"):
                return _provider_result(
                    self.name, status="degraded",
                    error=str((row or {}).get("error") or "invalid price-target response"),
                    capability="plan_restricted",
                )
            mean = _number(row.get("targetMean"))
            data = [{
                "mean": mean, "high": _number(row.get("targetHigh")),
                "low": _number(row.get("targetLow")),
                "median": _number(row.get("targetMedian")),
                "date": row.get("lastUpdated"), "source": self.name,
            }] if mean is not None else []
            return _provider_result(self.name, status="ok", data=data)
        except Exception as exc:
            return _provider_exception_result(self.name, exc)


@dataclass
class FMPRevisionProvider:
    api_key: str
    timeout: float = 12.0
    name: str = "fmp"

    def analyst_actions(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        try:
            rows = _http_json(
                "https://financialmodelingprep.com/stable/grades",
                {"symbol": ticker, "apikey": self.api_key}, timeout=self.timeout,
            )
            actions = []
            for row in rows if isinstance(rows, list) else []:
                actions.append({
                    "ticker": ticker.upper(),
                    "institution": row.get("gradingCompany") or row.get("grading_company"),
                    "analyst": row.get("analyst"),
                    "previous_rating": row.get("previousGrade") or row.get("previous_grade"),
                    "new_rating": row.get("newGrade") or row.get("new_grade"),
                    "action": row.get("action"),
                    "action_date": row.get("date"),
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=actions)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def estimates(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        try:
            rows = _http_json(
                "https://financialmodelingprep.com/stable/analyst-estimates",
                {"symbol": ticker, "period": "annual", "page": 0, "limit": 10,
                 "apikey": self.api_key}, timeout=self.timeout,
            )
            estimates = []
            for row in rows if isinstance(rows, list) else []:
                estimates.append({
                    "date": row.get("date"),
                    "eps": _number(row.get("estimatedEpsAvg") or row.get("estimated_eps_avg")),
                    "eps_low": _number(row.get("estimatedEpsLow") or row.get("estimated_eps_low")),
                    "eps_high": _number(row.get("estimatedEpsHigh") or row.get("estimated_eps_high")),
                    "revenue": _number(row.get("estimatedRevenueAvg") or row.get("estimated_revenue_avg")),
                    "revenue_low": _number(row.get("estimatedRevenueLow") or row.get("estimated_revenue_low")),
                    "revenue_high": _number(row.get("estimatedRevenueHigh") or row.get("estimated_revenue_high")),
                    "ebitda": _number(row.get("estimatedEbitdaAvg") or row.get("estimated_ebitda_avg")),
                    "analyst_count": _number(row.get("numberAnalystEstimatedRevenue")
                                              or row.get("number_analyst_estimated_revenue")),
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=estimates)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def price_targets(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="unavailable")
        try:
            rows = _http_json(
                "https://financialmodelingprep.com/stable/price-target-consensus",
                {"symbol": ticker, "apikey": self.api_key}, timeout=self.timeout,
            )
            row = rows[0] if isinstance(rows, list) and rows else rows
            if not isinstance(row, dict):
                return _provider_result(self.name, status="ok", data=[])
            mean = _number(row.get("targetConsensus") or row.get("target_consensus"))
            data = [{
                "mean": mean,
                "median": _number(row.get("targetMedian") or row.get("target_median")),
                "date": row.get("date") or _now_iso(), "source": self.name,
            }] if mean is not None else []
            return _provider_result(self.name, status="ok", data=data)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))


@dataclass
class YahooRevisionProvider:
    """Free fallback for actions, annual EPS trends and target consensus."""

    name: str = "yahoo"

    @staticmethod
    def _ticker(ticker: str) -> Any:
        import yfinance as yf
        return yf.Ticker(ticker)

    def split_events(self, ticker: str) -> dict[str, Any]:
        try:
            series = self._ticker(ticker).splits
            events = [
                {"effective_date": index.date().isoformat(), "factor": float(value),
                 "source": "yfinance_splits"}
                for index, value in series.items() if float(value) > 0
            ] if series is not None else []
            return _provider_result(self.name, status="ok", data=events)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def analyst_actions(self, ticker: str) -> dict[str, Any]:
        try:
            frame = self._ticker(ticker).upgrades_downgrades
            if frame is None or getattr(frame, "empty", True):
                return _provider_result(self.name, status="ok", data=[])
            actions = []
            for index, row in frame.head(250).iterrows():
                actions.append({
                    "ticker": ticker.upper(),
                    "institution": row.get("Firm"),
                    "previous_rating": row.get("FromGrade"),
                    "new_rating": row.get("ToGrade"),
                    "previous_price_target": _number(row.get("priorPriceTarget")),
                    "new_price_target": _number(row.get("currentPriceTarget")),
                    "action": row.get("Action") or row.get("priceTargetAction"),
                    "action_date": getattr(index, "isoformat", lambda: str(index))(),
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=actions)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def estimates(self, ticker: str) -> dict[str, Any]:
        try:
            security = self._ticker(ticker)
            earnings = security.earnings_estimate
            revenue = security.revenue_estimate
            trend = security.eps_trend
            if all(value is None or getattr(value, "empty", True)
                   for value in (earnings, revenue, trend)):
                return _provider_result(self.name, status="ok", data=[])
            current = datetime.now(timezone.utc)
            estimates = []
            for offset, horizon in enumerate(("0y", "+1y")):
                eps = _frame_value(earnings, horizon, "avg")
                if eps is None:
                    eps = _frame_value(trend, horizon, "current")
                annual_revenue = _frame_value(revenue, horizon, "avg")
                revision_windows = {
                    str(days): {"eps": _frame_value(trend, horizon, column)}
                    for days, column in (
                        (7, "7daysAgo"), (30, "30daysAgo"),
                        (60, "60daysAgo"), (90, "90daysAgo"),
                    )
                }
                if eps is None and annual_revenue is None:
                    continue
                estimates.append({
                    "date": f"{current.year + offset}-12-31",
                    "horizon": "fy1" if offset == 0 else "fy2",
                    "eps": eps,
                    "eps_low": _frame_value(earnings, horizon, "low"),
                    "eps_high": _frame_value(earnings, horizon, "high"),
                    "revenue": annual_revenue,
                    "revenue_low": _frame_value(revenue, horizon, "low"),
                    "revenue_high": _frame_value(revenue, horizon, "high"),
                    "analyst_count": _frame_value(earnings, horizon, "numberOfAnalysts"),
                    "ebitda": None,
                    "revision_windows": revision_windows,
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=estimates)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def price_targets(self, ticker: str) -> dict[str, Any]:
        try:
            row = self._ticker(ticker).analyst_price_targets or {}
            mean = _number(row.get("mean"))
            data = [{
                "mean": mean, "high": _number(row.get("high")),
                "low": _number(row.get("low")),
                "median": _number(row.get("median")),
                "date": _now_iso(), "source": self.name,
            }] if mean is not None else []
            return _provider_result(self.name, status="ok", data=data)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))


@dataclass
class BenzingaRevisionProvider:
    """Optional adapter.  It is dormant unless a key is explicitly supplied."""

    api_key: str
    timeout: float = 12.0
    name: str = "benzinga"

    def analyst_actions(self, ticker: str) -> dict[str, Any]:
        if not self.api_key:
            return _provider_result(self.name, status="unconfigured", capability="optional")
        try:
            payload = _http_json(
                "https://api.benzinga.com/api/v2.1/calendar/ratings",
                {"token": self.api_key, "symbols": ticker, "pagesize": 100},
                timeout=self.timeout,
            )
            rows = payload.get("ratings", payload) if isinstance(payload, dict) else payload
            actions = []
            for row in rows if isinstance(rows, list) else []:
                actions.append({
                    "ticker": ticker.upper(),
                    "institution": row.get("firm"),
                    "analyst": row.get("analyst"),
                    "previous_rating": row.get("rating_prior"),
                    "new_rating": row.get("rating_current"),
                    "previous_price_target": _number(row.get("pt_prior")),
                    "new_price_target": _number(row.get("pt_current")),
                    "action": row.get("action_company") or row.get("action_pt"),
                    "action_date": row.get("date"),
                    "source": self.name,
                })
            return _provider_result(self.name, status="ok", data=actions)
        except Exception as exc:
            return _provider_result(self.name, status="degraded", error=str(exc))

    def estimates(self, ticker: str) -> dict[str, Any]:
        return _provider_result(
            self.name, status="not_supported", capability="analyst_actions_only"
        )

    def price_targets(self, ticker: str) -> dict[str, Any]:
        return _provider_result(
            self.name, status="not_supported", capability="analyst_actions_only"
        )


def normalize_analyst_actions(rows: list[dict[str, Any]], *, now: datetime | None = None,
                              max_age_days: int = 90,
                              institution_tiers: dict[str, Any] | None = None,
                              reset_at: str | None = None,
                              split_events: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    reset_dt = _parse_datetime(reset_at)
    normalized: list[dict[str, Any]] = []
    seen: set[str] = set()
    for source_row in rows:
        row = dict(source_row)
        action_dt = _parse_datetime(row.get("action_date"))
        if action_dt is not None and action_dt > current:
            continue
        age_days = ((current - action_dt).total_seconds() / 86400.0) if action_dt else None
        normalized_targets = corporate_actions.normalize_target_pair(
            _number(row.get("previous_price_target")),
            _number(row.get("new_price_target")),
            row.get("action_date"), [
                event for event in split_events or []
                if str(event.get("effective_date") or "")[:10] <= current.date().isoformat()
            ],
        )
        pt_change = _pct_change(normalized_targets["previous"], normalized_targets["current"])
        stale = bool(
            action_dt is None or (age_days is not None and age_days > max_age_days)
            or (reset_dt is not None and action_dt is not None and action_dt < reset_dt)
        )
        fingerprint = hashlib.sha256(json.dumps({
            "ticker": row.get("ticker"), "institution": row.get("institution"),
            "previous": row.get("previous_rating"), "new": row.get("new_rating"),
            "old_pt": row.get("previous_price_target"), "new_pt": row.get("new_price_target"),
            "date": row.get("action_date"), "source": row.get("source"),
        }, sort_keys=True, default=str).encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        row.update({
            "institution_tier": institution_tier(row.get("institution"), institution_tiers),
            "price_target_change_pct": round(pt_change, 2) if pt_change is not None else None,
            "price_target_delta": (
                round(normalized_targets["current"] - normalized_targets["previous"], 4)
                if normalized_targets["current"] is not None
                and normalized_targets["previous"] is not None else None
            ),
            "previous_price_target_normalized": normalized_targets["previous"],
            "new_price_target_normalized": normalized_targets["current"],
            "target_basis_status": normalized_targets["status"],
            "analyst_target_adjusted": normalized_targets["adjusted"],
            "split_factor": normalized_targets["split_factor"],
            "split_date": normalized_targets["split_date"],
            "age_days": round(age_days, 2) if age_days is not None else None,
            "analyst_freshness": "STALE" if stale else "FRESH",
            "pre_event": bool(reset_dt and action_dt and action_dt < reset_dt),
            "fingerprint": fingerprint,
        })
        normalized.append(row)
    return normalized


def _parse_datetime(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    try:
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(float(value), timezone.utc)
        result = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result.astimezone(timezone.utc)
    except (TypeError, ValueError, OSError):
        return None


def estimate_revision(current: dict[str, Any] | None,
                      history: dict[int, dict[str, Any]] | None) -> dict[str, Any]:
    """Compare a current forward estimate snapshot with stored 7/30/60/90d snapshots."""
    current = current or {}
    history = history or {}
    out: dict[str, Any] = {"current": current, "periods": {}}

    def value(snapshot: dict[str, Any], metric: str, horizon: str) -> Any:
        nested = snapshot.get(horizon) or {}
        if isinstance(nested, dict) and nested.get(metric) is not None:
            return nested.get(metric)
        return snapshot.get(metric) if horizon == "fy1" else None

    def embedded_value(snapshot: dict[str, Any], metric: str, horizon: str,
                       days: int) -> Any:
        nested = snapshot.get(horizon) or {}
        windows = nested.get("revision_windows") if isinstance(nested, dict) else None
        if isinstance(windows, dict):
            period = windows.get(str(days)) or windows.get(days) or {}
            if isinstance(period, dict):
                return period.get(metric)
        return None

    def per_share_change(previous: Any, latest: Any) -> float | None:
        old, new = _number(previous), _number(latest)
        if old is not None and new is not None and old * new > 0:
            ratio = max(abs(new / old), abs(old / new))
            if ratio >= 8:
                return None
        return _pct_change(previous, latest)

    for days in (7, 30, 60, 90):
        previous = history.get(days) or {}
        out["periods"][str(days)] = {
            "eps_pct": per_share_change(
                embedded_value(current, "eps", "fy1", days)
                if embedded_value(current, "eps", "fy1", days) is not None
                else value(previous, "eps", "fy1"),
                value(current, "eps", "fy1")
            ),
            "revenue_pct": _pct_change(
                value(previous, "revenue", "fy1"), value(current, "revenue", "fy1")
            ),
            "ebitda_pct": _pct_change(
                value(previous, "ebitda", "fy1"), value(current, "ebitda", "fy1")
            ),
            "eps_fy2_pct": per_share_change(
                embedded_value(current, "eps", "fy2", days)
                if embedded_value(current, "eps", "fy2", days) is not None
                else value(previous, "eps", "fy2"),
                value(current, "eps", "fy2")
            ),
            "revenue_fy2_pct": _pct_change(
                value(previous, "revenue", "fy2"), value(current, "revenue", "fy2")
            ),
            "ebitda_fy2_pct": _pct_change(
                value(previous, "ebitda", "fy2"), value(current, "ebitda", "fy2")
            ),
        }
    return out


def classify_divergence(expectation_momentum: float | None,
                        price_momentum: float | None) -> str:
    if expectation_momentum is None or price_momentum is None:
        return "UNAVAILABLE"
    if expectation_momentum >= 5 and price_momentum <= -5:
        return DIVERGENCE_POSITIVE_NEGATIVE
    if expectation_momentum >= 5 and abs(price_momentum) < 5:
        return DIVERGENCE_POSITIVE_FLAT
    if expectation_momentum <= -5 and price_momentum >= 5:
        return DIVERGENCE_NEGATIVE_POSITIVE
    return DIVERGENCE_ALIGNED


def business_inflections(evidence: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize already-structured filing/IR evidence; do not infer numbers from prose."""
    output: list[dict[str, Any]] = []
    for item in evidence or []:
        tag = str(item.get("tag") or item.get("event_type") or "").upper()
        if tag not in INFLECTION_TAGS:
            continue
        output.append({
            "tag": tag,
            "value": _number(item.get("value")),
            "comparison": _number(item.get("comparison")),
            "source": item.get("source"),
            "timestamp": item.get("timestamp") or item.get("published_at"),
            "confidence": str(item.get("confidence") or "MEDIUM").upper(),
        })
    return output


def derive_business_inflections(metrics: dict[str, Any] | None, *, source: str | None = None,
                                timestamp: str | None = None) -> list[dict[str, Any]]:
    """Derive tags only from supplied structured numbers, never article prose."""
    values = metrics or {}
    output: list[dict[str, Any]] = []
    segment_growth = _number(values.get("segment_growth_pct"))
    group_growth = _number(values.get("group_revenue_growth_pct"))
    if (segment_growth is not None and group_growth is not None
            and segment_growth >= max(25.0, group_growth + 20.0)):
        output.append({
            "tag": "SEGMENT_ACCELERATION", "value": segment_growth,
            "comparison": group_growth, "source": source, "timestamp": timestamp,
            "confidence": "HIGH",
        })
    backlog_growth = _number(values.get("backlog_growth_pct"))
    if backlog_growth is not None and backlog_growth >= 20.0:
        output.append({
            "tag": "BACKLOG_ACCELERATION", "value": backlog_growth,
            "comparison": None, "source": source, "timestamp": timestamp,
            "confidence": "HIGH",
        })
    margin_change = _number(values.get("operating_margin_change_bps"))
    if margin_change is not None and abs(margin_change) >= 200.0:
        output.append({
            "tag": "MARGIN_INFLECTION", "value": margin_change,
            "comparison": None, "source": source, "timestamp": timestamp,
            "confidence": "HIGH",
        })
    prior_fcf = _number(values.get("prior_free_cash_flow"))
    current_fcf = _number(values.get("free_cash_flow"))
    if prior_fcf is not None and current_fcf is not None and prior_fcf <= 0 < current_fcf:
        output.append({
            "tag": "FCF_INFLECTION", "value": current_fcf,
            "comparison": prior_fcf, "source": source, "timestamp": timestamp,
            "confidence": "HIGH",
        })
    return output


def contract_signals(evidence: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    output = []
    for item in evidence or []:
        tag = str(item.get("tag") or item.get("event_type") or "").upper()
        economics = any(_number(item.get(key)) is not None for key in (
            "value_usd", "backlog_usd", "prepayment_usd", "duration_years",
        ))
        strong = tag in STRONG_CONTRACT_TAGS and economics
        output.append({
            "tag": tag or "PARTNERSHIP_HEADLINE",
            "strength": "STRONG" if strong else "WEAK",
            "economics_available": economics,
            "source": item.get("source"),
            "timestamp": item.get("timestamp") or item.get("published_at"),
        })
    return output


def _analyst_score(actions: list[dict[str, Any]]) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    for action in actions:
        if action.get("analyst_freshness") != "FRESH":
            continue
        old = str(action.get("previous_rating") or "").lower()
        new = str(action.get("new_rating") or "").lower()
        tier_multiplier = {"A": 1.0, "B": 0.8, "C": 0.4}.get(
            str(action.get("institution_tier") or "C"), 0.4
        )
        rating_points = 0.0
        if any(value in old for value in ("sell", "underperform")) and any(
                value in new for value in ("hold", "neutral", "buy", "outperform")):
            rating_points = 20.0
        elif any(value in old for value in ("hold", "neutral")) and any(
                value in new for value in ("buy", "outperform", "overweight")):
            rating_points = 16.0
        elif old and new and old != new and str(action.get("action") or "").lower() in {
                "up", "upgrade", "upgraded"}:
            rating_points = 10.0
        pt_change = _number(action.get("price_target_change_pct"))
        target_points = min(max((pt_change or 0.0) / 3.0, 0.0), 15.0)
        attribution_complete = bool(
            action.get("institution") and action.get("source")
            and action.get("action_date") and action.get("reason")
        )
        evidence_multiplier = 1.0 if attribution_complete else 0.35
        contribution = (rating_points + target_points) * tier_multiplier * evidence_multiplier
        score += contribution
        if contribution >= 3 and attribution_complete:
            reasons.append(
                f"{action['institution']} target/rating revision "
                f"({str(action['action_date'])[:10]}, {action['source']})"
            )
    return min(score, 100.0), reasons


def _estimate_score(revisions: dict[str, Any]) -> tuple[float, float | None, list[str]]:
    periods = revisions.get("periods") or {}
    preferred = periods.get("30") or periods.get("60") or {}
    values = {
        "eps_fy1": _number(preferred.get("eps_pct")),
        "eps_fy2": _number(preferred.get("eps_fy2_pct")),
        "ebitda_fy1": _number(preferred.get("ebitda_pct")),
        "ebitda_fy2": _number(preferred.get("ebitda_fy2_pct")),
        "revenue_fy1": _number(preferred.get("revenue_pct")),
        "revenue_fy2": _number(preferred.get("revenue_fy2_pct")),
    }
    available = [value for value in values.values() if value is not None]
    if not available:
        return 0.0, None, []
    weighted = 0.0
    weight = 0.0
    factors = {
        "eps_fy1": 0.30, "eps_fy2": 0.20,
        "ebitda_fy1": 0.20, "ebitda_fy2": 0.10,
        "revenue_fy1": 0.12, "revenue_fy2": 0.08,
    }
    for key, value in values.items():
        factor = factors[key]
        if value is not None:
            weighted += value * factor
            weight += factor
    momentum = weighted / weight if weight else None
    score = min(max((momentum or 0.0) * 5.0, 0.0), 100.0)
    reasons = [f"30d forward estimate momentum {momentum:+.1f}%"] if momentum is not None and abs(momentum) >= 1 else []
    return score, momentum, reasons


def evaluate(*, ticker: str, quote: Any,
             analyst_actions: list[dict[str, Any]] | None = None,
             revisions: dict[str, Any] | None = None,
             inflections: list[dict[str, Any]] | None = None,
             contracts: list[dict[str, Any]] | None = None,
             valuation_score: float | None = None,
             company_quality: float | None = None,
             ownership_score: float | None = None,
             target_revision_30d: float | None = None,
             fundamental_reset: bool = False,
             data_quality: dict[str, Any] | None = None,
             analyst_breadth: dict[str, Any] | None = None,
             revision_acceleration: dict[str, Any] | None = None,
             consensus_dispersion: dict[str, Any] | None = None,
             cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Produce a research decision and separate Opportunity/Timing scores."""
    settings = cfg or {}
    actions = analyst_actions or []
    inflection_rows = inflections or []
    contract_rows = contracts or []
    analyst_score, analyst_reasons = _analyst_score(actions)
    estimate_score, expectation_momentum, estimate_reasons = _estimate_score(revisions or {})
    breadth = analyst_breadth or {}
    breadth_score = min(100.0, max(0.0,
        float(breadth.get("net_revision_breadth") or 0) * 4.0
        + float(breadth.get("unique_revising_firms") or 0) * 2.0
        + float(breadth.get("rating_upgrades") or 0) * 8.0
        - float(breadth.get("rating_downgrades") or 0) * 10.0
    ))
    acceleration = revision_acceleration or {}
    acceleration_bonus = min(max(float(acceleration.get("acceleration") or 0) * 2.0, 0.0), 20.0)
    inflection_score = min(100.0, sum(
        28.0 if row.get("confidence") == "HIGH" else 20.0 for row in inflection_rows
    ))
    strong_contracts = [row for row in contract_rows if row.get("strength") == "STRONG"]
    catalyst_score = min(100.0, 35.0 * len(strong_contracts))
    price_momentum = _number(_get(quote, "return_20d_pct"))
    if price_momentum is None:
        price_momentum = _number(_get(quote, "drawdown_pct"))
    divergence = classify_divergence(expectation_momentum, price_momentum)
    divergence_score = {
        DIVERGENCE_POSITIVE_NEGATIVE: 100.0,
        DIVERGENCE_POSITIVE_FLAT: 75.0,
        DIVERGENCE_NEGATIVE_POSITIVE: 0.0,
        DIVERGENCE_ALIGNED: 45.0,
    }.get(divergence, 25.0)
    target_revision = _number(target_revision_30d)
    target_score = min(max((target_revision or 0.0) * 1.5, 0.0), 45.0)
    raw_expectation_score = max(
        estimate_score,
        min(100.0, analyst_score * 0.55 + estimate_score * 0.70 + target_score * 0.5),
        min(100.0, breadth_score * 0.45 + estimate_score * 0.65 + acceleration_bonus),
    )
    feeds = data_quality or {}
    estimate_available = str(feeds.get("estimate_revision_feed") or "") == "AVAILABLE"
    if expectation_momentum is None:
        expectation_confidence = "LOW" if actions else "UNAVAILABLE"
    elif estimate_available and any(
            action.get("reason") and action.get("source") for action in actions):
        expectation_confidence = "HIGH"
    else:
        expectation_confidence = "MEDIUM"
    confidence_cap = {"HIGH": 100.0, "MEDIUM": 75.0,
                      "LOW": 45.0, "UNAVAILABLE": 30.0}[expectation_confidence]
    expectation_score = min(raw_expectation_score, confidence_cap)
    fundamental_score = min(100.0, inflection_score + catalyst_score * 0.35)
    # Missing data has zero positive contribution. A strong expectation or
    # business event can still enter research without valuation coverage, but
    # unavailable inputs never masquerade as a neutral/good score.
    valuation = 0.0 if valuation_score is None else min(max(float(valuation_score), 0.0), 100.0)
    quality = 0.0 if company_quality is None else min(max(float(company_quality), 0.0), 100.0)
    ownership = min(max(float(ownership_score or 0.0), 0.0), 100.0)
    catalyst_path = max(catalyst_score, 50.0 if inflection_rows else 0.0)
    components = {
        "expectation_change": expectation_score,
        "fundamental_inflection": fundamental_score,
        "valuation": valuation,
        "catalyst_path": catalyst_path,
        "price_dislocation": divergence_score,
        "company_quality": quality,
        "ownership_context": ownership,
    }
    weights = settings.get("score_weights") or {
        "expectation_change": 0.25, "fundamental_inflection": 0.20,
        "valuation": 0.15, "catalyst_path": 0.15,
        "price_dislocation": 0.10, "company_quality": 0.10,
        "ownership_context": 0.05,
    }
    opportunity_quality = sum(components[key] * float(weights.get(key, 0.0)) for key in components)
    timing = current_entry_timing(
        quote, fundamental_reset=fundamental_reset,
        cfg=settings.get("timing") or {},
    )
    reasons = analyst_reasons + estimate_reasons
    reasons.extend(f"business inflection: {row['tag']}" for row in inflection_rows)
    reasons.extend(f"economic contract: {row['tag']}" for row in strong_contracts)
    if divergence in {DIVERGENCE_POSITIVE_NEGATIVE, DIVERGENCE_POSITIVE_FLAT}:
        reasons.append(divergence.lower())
    critical_degraded = bool((data_quality or {}).get("critical_degraded"))
    if fundamental_reset:
        decision = RISK_REVIEW
        subtype = "TURNAROUND"
    elif expectation_momentum is not None and expectation_momentum <= -5:
        # Falling estimates plus a falling price is deterioration, not a
        # deterministic quality-dip reward.
        decision = RISK_REVIEW
        subtype = "TURNAROUND"
        reasons.append("forward estimates are deteriorating")
    elif critical_degraded and not reasons:
        decision = WATCH
        subtype = "QUALITY_DIP"
    elif expectation_score >= float(settings.get("research_expectation_min", 55)) and (
            fundamental_score >= 35 or divergence_score >= 75):
        decision = RESEARCH_NOW
        subtype = "RERATING"
    elif inflection_rows or strong_contracts or fundamental_score >= 45 or analyst_score >= 35:
        decision = WATCH
        subtype = "CATALYST" if strong_contracts else "RERATING"
    elif _number(_get(quote, "drawdown_pct")) is not None and float(_get(quote, "drawdown_pct")) <= -15:
        decision = WATCH
        subtype = "QUALITY_DIP"
    else:
        decision = IGNORE
        subtype = "QUALITY_DIP"
    fingerprint = hashlib.sha256(json.dumps({
        "ticker": ticker.upper(), "decision": decision, "subtype": subtype,
        "actions": [row.get("fingerprint") for row in actions],
        "revisions": revisions, "inflections": inflection_rows,
        "contracts": strong_contracts, "fundamental_reset": fundamental_reset,
    }, sort_keys=True, default=str).encode()).hexdigest()
    return {
        "ticker": ticker.upper(),
        "decision": decision,
        "subtype": subtype if subtype in SUBTYPES else "QUALITY_DIP",
        "secondary_tags": sorted({row["tag"] for row in inflection_rows}),
        "opportunity_quality": round(min(max(opportunity_quality, 0.0), 100.0), 1),
        "current_entry_timing": timing["score"],
        "raw_entry_timing": timing.get("raw_score"),
        "actionable_entry_timing": timing.get("actionable_score"),
        "timing_confidence_penalty": timing.get("confidence_penalty"),
        "timing_decision": timing["decision"],
        "timing_confidence": timing["confidence"],
        "timing_inputs": timing["inputs"],
        "timing_missing_inputs": timing.get("missing_inputs") or [],
        "components": {key: round(value, 1) for key, value in components.items()},
        "expectation_raw_score": round(raw_expectation_score, 1),
        "expectation_confidence": expectation_confidence,
        "expectation_confidence_cap": confidence_cap,
        "revision_components": {
            "analyst_actions": round(analyst_score, 1),
            "consensus_estimates": round(estimate_score, 1),
            "revision_breadth": round(breadth_score, 1),
            "target_consensus": round(target_score, 1),
            "acceleration_bonus": round(acceleration_bonus, 1),
        },
        "analyst_actions": actions,
        "estimate_revisions": revisions or {},
        "analyst_revision_breadth": breadth,
        "revision_acceleration": acceleration,
        "consensus_dispersion": consensus_dispersion or {},
        "target_revision_30d": round(target_revision, 2) if target_revision is not None else None,
        "expectation_momentum": round(expectation_momentum, 2) if expectation_momentum is not None else None,
        "price_momentum": price_momentum,
        "divergence_type": divergence,
        "divergence_score": divergence_score,
        "inflections": inflection_rows,
        "contracts": contract_rows,
        "reasons": reasons,
        "data_quality": data_quality or {},
        "component_availability": {
            "valuation": valuation_score is not None,
            "company_quality": company_quality is not None,
            "ownership": ownership_score is not None,
            "estimate_revisions": expectation_momentum is not None,
        },
        "fundamental_reset": fundamental_reset,
        "fingerprint": fingerprint,
        "updated_at": _now_iso(),
    }


def business_reset_from_state(business_state: dict[str, Any] | None) -> bool:
    """Accept only the Business Change module's explicit company-level reset.

    A weak or isolated negative segment is risk evidence, not a company-wide
    reset. ``business_change`` owns materiality and combination rules and is
    the sole deterministic publisher of ``NEGATIVE_RESET``.
    """
    state = business_state or {}
    return bool(
        state.get("negative_reset")
        or str(state.get("decision") or "").upper() == RISK_REVIEW
        or str(state.get("discovery_stage") or "").upper() == "NEGATIVE_RESET"
    )


def current_entry_timing(quote: Any, *, fundamental_reset: bool = False,
                         cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Daily/weekly timing only; no intraday microstructure inputs."""
    if fundamental_reset:
        return {
            "score": 15.0, "raw_score": 15.0, "actionable_score": 15.0,
            "confidence_penalty": 0.0,
            "decision": "POST_EVENT_BASE_REQUIRED",
            "confidence": "LOW",
            "is_actionable": False,
            "actionability_status": "BLOCKED_FUNDAMENTAL_RESET",
            "inputs": {
                "price": _number(_get(quote, "price")),
                "rsi": _number(_get(quote, "rsi")),
                "weekly_rsi": _number(_get(quote, "weekly_rsi")),
                "ma20": _number(_get(quote, "ma20")),
                "ma50": _number(_get(quote, "ma50")),
                "ma200": _number(_get(quote, "ma200")),
                "drawdown": _number(_get(quote, "drawdown_pct")),
                "atr": _number(_get(quote, "atr")),
                "high_52w": _number(_get(quote, "high_52w")),
                "volume_ratio": _number(_get(quote, "volume_ratio")),
            },
            "missing_inputs": ["post_reset_structure"],
        }
    settings = cfg or {}
    values = {
        "price": _number(_get(quote, "price")),
        "rsi": _number(_get(quote, "rsi")),
        "weekly_rsi": _number(_get(quote, "weekly_rsi")),
        "ma20": _number(_get(quote, "ma20")),
        "ma50": _number(_get(quote, "ma50")),
        "ma200": _number(_get(quote, "ma200")),
        "drawdown": _number(_get(quote, "drawdown_pct")),
        "atr": _number(_get(quote, "atr")),
        "high_52w": _number(_get(quote, "high_52w")),
        "volume_ratio": _number(_get(quote, "volume_ratio")),
    }
    raw_score = 55.0
    rsi = values["rsi"]
    if rsi is not None:
        if rsi < 35:
            raw_score += 12
        elif rsi < 45:
            raw_score += 7
        elif rsi > 75:
            raw_score -= 30
        elif rsi > 68:
            raw_score -= 18
        elif rsi > 60:
            raw_score -= 8
    weekly = values["weekly_rsi"]
    if weekly is not None:
        raw_score += 5 if weekly < 50 else (-8 if weekly > 70 else 0)
    price, ma50, atr = values["price"], values["ma50"], values["atr"]
    if price is not None and ma50:
        extension_pct = (price / ma50 - 1.0) * 100.0
        if extension_pct > 10:
            raw_score -= 20
        elif extension_pct > 6:
            raw_score -= 10
        elif -5 <= extension_pct <= 2:
            raw_score += 8
        if atr and price - ma50 > 2 * atr:
            raw_score -= 15
    ma20, ma200 = values["ma20"], values["ma200"]
    if price is not None and ma20 and ma50 and ma200:
        if price >= ma20 >= ma50 >= ma200:
            raw_score += float(settings.get("aligned_uptrend_bonus", 8))
        elif price < ma200:
            raw_score -= float(settings.get("below_200dma_penalty", 12))
    high_52w = values["high_52w"]
    if price is not None and high_52w:
        from_high_pct = (price / high_52w - 1.0) * 100.0
        if from_high_pct >= -3 and rsi is not None and rsi >= 65:
            raw_score -= float(settings.get("near_high_extended_penalty", 10))
    volume_ratio = values["volume_ratio"]
    if volume_ratio is not None:
        if 1.1 <= volume_ratio <= 2.5:
            raw_score += float(settings.get("constructive_volume_bonus", 4))
        elif volume_ratio >= 4 and rsi is not None and rsi >= 70:
            raw_score -= float(settings.get("climactic_volume_penalty", 8))
    drawdown = values["drawdown"]
    if drawdown is not None:
        raw_score += 8 if -25 <= drawdown <= -8 else (-10 if drawdown > -3 else 0)
    raw_score = round(min(max(raw_score, 0.0), 100.0), 1)
    missing = [name for name, value in values.items() if value is None]
    # A daily Opportunity score is not actionable without enough daily trend,
    # volatility and volume inputs. Preserve the raw diagnostic score, then cap
    # the executable interpretation instead of presenting a misleading high
    # score with LOW confidence.
    available = sum(value is not None for value in values.values())
    critical = ("price", "rsi", "ma20", "ma50", "ma200", "atr", "volume_ratio")
    critical_available = sum(values[name] is not None for name in critical)
    confidence = "HIGH" if critical_available >= 6 and available >= 7 else \
        "MEDIUM" if critical_available >= 4 and available >= 5 else "LOW"
    low_cap = float(settings.get("low_confidence_actionable_cap", 55))
    medium_cap = float(settings.get("medium_confidence_actionable_cap", 100))
    cap = low_cap if confidence == "LOW" else medium_cap if confidence == "MEDIUM" else 100.0
    actionable_score = round(min(raw_score, cap), 1)
    penalty = round(max(raw_score - actionable_score, 0.0), 1)
    is_actionable = confidence != "LOW"
    decision = ("BUY_NOW" if actionable_score >= 72 else
                "PARTIAL" if actionable_score >= 58 else "WAIT") if is_actionable else "WAIT"
    return {
        "score": actionable_score, "raw_score": raw_score,
        "actionable_score": actionable_score, "confidence_penalty": penalty,
        "decision": decision, "confidence": confidence,
        "is_actionable": is_actionable,
        "actionability_status": "ACTIONABLE" if is_actionable else "BLOCKED_LOW_CONFIDENCE",
        "inputs": values,
        "missing_inputs": missing,
        "input_coverage": {"available": available, "total": len(values),
                           "critical_available": critical_available,
                           "critical_total": len(critical)},
    }


def _capability_feed_status(results: list[dict[str, Any]], *, empty_status: str,
                            usable_data: list[dict[str, Any]] | None = None) -> str:
    successful = [result for result in results if result.get("status") == "ok"]
    if usable_data is not None:
        if usable_data:
            return "AVAILABLE"
    elif any(result.get("data") for result in successful):
        return "AVAILABLE"
    if successful:
        return empty_status
    if any(result.get("status") in {"partial", "degraded", "error"} for result in results):
        return "DEGRADED"
    return "UNAVAILABLE"


def collect_provider_data(cfg: Any, ticker: str, *,
                          include_estimates: bool = True,
                          instrument_type: str | None = None) -> dict[str, Any]:
    """Bounded provider fan-out for a prefiltered ticker, never a universe scan."""
    if str(instrument_type or "").casefold() in {"etf", "fund"}:
        return {
            "analyst_actions": [], "split_events": [], "split_status": "NOT_APPLICABLE",
            "estimate_snapshots": [], "target_snapshots": [], "providers": {},
            "analyst_feed_status": "NOT_APPLICABLE",
            "estimate_feed_status": "NOT_APPLICABLE",
            "target_feed_status": "NOT_APPLICABLE",
            "analyst_coverage_status": "NOT_APPLICABLE",
            "feed_status": "NOT_APPLICABLE",
        }
    settings = getattr(cfg, "opportunity_v2_cfg", {}) or {}
    timeout = float(settings.get("provider_timeout_seconds", 12))
    registry = {
        "finnhub": FinnhubRevisionProvider(
            getattr(cfg, "finnhub_api_key", ""), timeout=timeout
        ),
        "fmp": FMPRevisionProvider(getattr(cfg, "fmp_api_key", ""), timeout=timeout),
        "benzinga": BenzingaRevisionProvider(
            getattr(cfg, "benzinga_api_key", ""), timeout=timeout
        ),
        "yahoo": YahooRevisionProvider(),
    }
    configured_order = [
        str(name).lower() for name in settings.get(
            "provider_priority", ["fmp", "yahoo", "finnhub", "benzinga"]
        )
    ]
    order = list(dict.fromkeys([*configured_order, "yahoo"]))
    providers: list[Any] = [registry[name] for name in order if name in registry]
    disabled_capabilities = {
        str(provider).lower(): {str(value) for value in values}
        for provider, values in (
            settings.get("provider_disabled_capabilities", {}) or {}
        ).items()
        if isinstance(values, (list, tuple, set))
    }

    def prioritized(method: str) -> list[dict[str, Any]]:
        results = []
        for provider in providers:
            if method in disabled_capabilities.get(provider.name, set()):
                result = _provider_result(
                    provider.name, status="entitlement_blocked",
                    capability="plan_restricted",
                    error=f"{method} disabled by configured provider capability policy",
                )
            else:
                result = getattr(provider, method)(ticker)
            results.append(result)
            if result.get("status") == "ok" and result.get("data"):
                break
        return results

    analyst_results = prioritized("analyst_actions")
    estimate_results = prioritized("estimates") if include_estimates else [
        _provider_result(
            provider.name, status="not_queried", capability="scheduled_daily",
            error="estimate refresh was not selected for this bounded scan",
        )
        for provider in providers
    ]
    target_results = prioritized("price_targets")
    actions = [row for result in analyst_results for row in result.get("data", [])]
    split_result = registry["yahoo"].split_events(ticker)
    estimate_snapshots = [
        row for result in estimate_results for row in result.get("data", [])
        if any(_number(row.get(key)) is not None and (
            key not in {"fy1_revenue", "fy2_revenue", "revenue"}
            or _number(row.get(key)) != 0
        ) for key in (
            "fy1_eps_mean", "fy2_eps_mean", "fy1_revenue", "fy2_revenue",
            "eps", "revenue", "analyst_count",
        ))
    ]
    target_snapshots = [row for result in target_results for row in result.get("data", [])]
    all_results = analyst_results + estimate_results + target_results
    return {
        "analyst_actions": actions,
        "split_events": split_result.get("data") or [],
        "split_status": split_result.get("status"),
        "estimate_snapshots": estimate_snapshots,
        "target_snapshots": target_snapshots,
        "providers": {
            f"{result['provider']}:{capability}": result
            for capability, results in (
                ("analyst", analyst_results), ("estimates", estimate_results),
                ("targets", target_results),
            )
            for result in results
        } | {"yahoo:splits": split_result},
        "analyst_feed_status": _capability_feed_status(
            analyst_results, empty_status="NO_COVERAGE", usable_data=actions
        ),
        "estimate_feed_status": _capability_feed_status(
            estimate_results, empty_status="NO_DATA", usable_data=estimate_snapshots
        ),
        "target_feed_status": _capability_feed_status(
            target_results, empty_status="NO_COVERAGE", usable_data=target_snapshots
        ),
        "analyst_coverage_status": (
            "COVERED" if actions else "NO_COVERAGE"
            if any(result.get("status") == "ok" for result in analyst_results)
            else "PROVIDER_UNAVAILABLE"
        ),
        "feed_status": (
            "AVAILABLE" if any(result.get("data") for result in all_results)
            else "NO_DATA" if any(result.get("status") == "ok" for result in all_results)
            else "DEGRADED" if any(result.get("status") in {"partial", "degraded", "error"}
                                   for result in all_results)
            else "UNAVAILABLE"
        ),
    }


def _current_target_snapshot(rows: list[dict[str, Any]], *, now: datetime | None = None
                             ) -> dict[str, Any] | None:
    current = now or datetime.now(timezone.utc)
    valid = [dict(row) for row in rows if _number(row.get("mean")) is not None]
    if not valid:
        return None
    valid.sort(key=lambda row: _parse_datetime(row.get("date")) or datetime.min.replace(
        tzinfo=timezone.utc
    ), reverse=True)
    selected = valid[0]
    selected["captured_at"] = current.isoformat(timespec="seconds")
    return selected


def _history_for_windows(history: list[dict[str, Any]], *, now: datetime | None = None
                         ) -> dict[int, dict[str, Any]]:
    current = now or datetime.now(timezone.utc)
    output: dict[int, dict[str, Any]] = {}
    for days in (7, 30, 60, 90):
        target_age = float(days)
        candidates = []
        for row in history:
            stamp = _parse_datetime(row.get("captured_at"))
            if stamp is None:
                continue
            age = (current - stamp).total_seconds() / 86400.0
            if age >= max(1.0, target_age * 0.65):
                candidates.append((abs(age - target_age), row))
        if candidates:
            output[days] = min(candidates, key=lambda item: item[0])[1]
    return output


def revision_history_confidence(history: list[dict[str, Any]], *,
                                now: datetime | None = None) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    stamps = [
        _parse_datetime(row.get("captured_at") or row.get("snapshot_date"))
        for row in history
    ]
    stamps = [stamp for stamp in stamps if stamp is not None and stamp <= current]
    days = max(((current - min(stamps)).total_seconds() / 86400.0), 0.0) if stamps else 0.0
    confidence = "HIGH" if days >= 90 else "MEDIUM" if days >= 30 else "LOW"
    return {"revision_history_days": round(days, 1),
            "revision_confidence": confidence,
            "snapshots": len(stamps)}


def _stored_estimate_snapshot(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "fy1": {
            "eps": row.get("fy1_eps_mean"), "eps_high": row.get("fy1_eps_high"),
            "eps_low": row.get("fy1_eps_low"), "revenue": row.get("fy1_revenue"),
            "analyst_count": row.get("analyst_count"), "source": row.get("source"),
        },
        "fy2": {
            "eps": row.get("fy2_eps_mean"), "eps_high": row.get("fy2_eps_high"),
            "eps_low": row.get("fy2_eps_low"), "revenue": row.get("fy2_revenue"),
            "source": row.get("source"),
        },
        "eps": row.get("fy1_eps_mean"), "revenue": row.get("fy1_revenue"),
        "source": row.get("source"), "captured_at": row.get("snapshot_date"),
    }


def _estimate_history_as_of(conn: Any, ticker: str, as_of: datetime) -> list[dict[str, Any]]:
    # Legacy rows have either a date or an ISO timestamp. The availability
    # cutoff is independent of the fiscal forecast period.
    current = as_of if as_of.tzinfo else as_of.replace(tzinfo=timezone.utc)
    stamp = current.astimezone(timezone.utc).isoformat(timespec="seconds")
    return [dict(row) for row in conn.execute(
        """SELECT * FROM opportunity_estimate_snapshots
           WHERE ticker=? AND snapshot_date<=? AND created_at<=?
           ORDER BY snapshot_date DESC,id DESC LIMIT 120""",
        (ticker.upper(), stamp, stamp),
    )]


def historical_provider_data(conn: Any, ticker: str, *, as_of: datetime) -> dict[str, Any]:
    """Replay-only normalized provider view built strictly from persisted rows."""
    from services import db
    stamp = as_of.isoformat(timespec="seconds")
    events = db.opportunity_expectation_events(conn, ticker, as_of=stamp, limit=200)
    actions = [dict(row.get("metadata") or {}) for row in events
               if row.get("event_type") == "ANALYST_ACTION"]
    history = _estimate_history_as_of(conn, ticker, as_of)
    latest = history[0] if history else None
    targets = []
    if latest and latest.get("target_consensus") is not None:
        targets.append({
            "ticker": ticker.upper(), "mean": latest.get("target_consensus"),
            "high": latest.get("target_high"), "low": latest.get("target_low"),
            "date": latest.get("snapshot_date"), "source": latest.get("source"),
        })
    return {
        "analyst_actions": actions, "estimate_snapshots": [],
        "target_snapshots": targets,
        "providers": {"persisted:replay": {
            "status": "ok" if actions or history else "empty",
            "data": actions, "as_of": stamp,
        }},
        "analyst_feed_status": "HISTORICAL" if actions else "DATA_GAP",
        "estimate_feed_status": "HISTORICAL" if history else "DATA_GAP",
        "target_feed_status": "HISTORICAL" if targets else "DATA_GAP",
        "feed_status": "HISTORICAL" if actions or history else "DATA_GAP",
    }


def _estimate_snapshot_row(ticker: str, current_estimate: dict[str, Any],
                           current_target: dict[str, Any] | None,
                           current: datetime) -> dict[str, Any]:
    fy1, fy2 = current_estimate.get("fy1") or {}, current_estimate.get("fy2") or {}
    target = current_target or {}
    payload = {"estimate": current_estimate, "target": target}
    identity = json.dumps({"ticker": ticker, "date": current.date().isoformat(),
                           "payload": payload}, sort_keys=True, default=str)
    return {
        "ticker": ticker, "snapshot_date": current.isoformat(timespec="seconds"),
        "fy1_eps_mean": fy1.get("eps"), "fy1_eps_high": fy1.get("eps_high"),
        "fy1_eps_low": fy1.get("eps_low"), "fy2_eps_mean": fy2.get("eps"),
        "fy2_eps_high": fy2.get("eps_high"), "fy2_eps_low": fy2.get("eps_low"),
        "fy1_revenue": fy1.get("revenue"), "fy2_revenue": fy2.get("revenue"),
        "analyst_count": fy1.get("analyst_count"), "target_consensus": target.get("mean"),
        "target_high": target.get("high"), "target_low": target.get("low"),
        "source": current_estimate.get("source") or target.get("source") or "unknown",
        "payload": payload,
        "fingerprint": hashlib.sha256(identity.encode("utf-8")).hexdigest(),
    }


def _current_forward_estimate(rows: list[dict[str, Any]], *, now: datetime | None = None
                              ) -> dict[str, Any] | None:
    current = now or datetime.now(timezone.utc)
    future_candidates = []
    recent_candidates = []
    for row in rows:
        stamp = _parse_datetime(row.get("date"))
        if stamp is None:
            continue
        distance = (stamp - current).total_seconds()
        if distance >= 0:
            future_candidates.append((distance, row))
        elif distance >= -370 * 86400:
            recent_candidates.append((abs(distance), row))
    candidates = future_candidates or recent_candidates
    if not candidates:
        return None
    ordered = [dict(item[1]) for item in sorted(candidates, key=lambda item: item[0])]
    fy1 = ordered[0]
    fy2 = ordered[1] if len(ordered) > 1 else None
    return {
        # Compatibility aliases keep existing DB/report readers on FY1 while
        # the nested snapshots preserve the two distinct forward horizons.
        "eps": fy1.get("eps"), "revenue": fy1.get("revenue"),
        "ebitda": fy1.get("ebitda"), "source": fy1.get("source"),
        "fy1": fy1, "fy2": fy2,
        "captured_at": current.isoformat(timespec="seconds"),
    }


def evidence_from_news(reviews: list[dict[str, Any]] | None
                       ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Translate only explicit structured event labels, never free-text guesses."""
    inflection_map = {
        "segment_acceleration": "SEGMENT_ACCELERATION",
        "margin_inflection": "MARGIN_INFLECTION",
        "backlog_acceleration": "BACKLOG_ACCELERATION",
        "fcf_inflection": "FCF_INFLECTION",
        "capacity_expansion": "CAPACITY_EXPANSION",
        "new_end_market": "NEW_END_MARKET",
        "business_transformation": "BUSINESS_TRANSFORMATION",
    }
    contract_map = {
        "customer_prepayment": "CUSTOMER_PREPAYMENT",
        "capacity_reservation": "CAPACITY_RESERVATION",
        "non_cancellable_backlog": "NON_CANCELLABLE_BACKLOG",
        "long_term_supply": "LONG_TERM_SUPPLY",
        "federal_contract": "GOVERNMENT_AWARD",
        "contract": "CONTRACT",
        "partnership": "PARTNERSHIP_HEADLINE",
    }
    reset_types = {
        "guidance_cut", "fundamental_reset", "restructuring", "divestiture",
        "impairment", "accounting_change", "business_model_change",
    }
    inflections: list[dict[str, Any]] = []
    contracts: list[dict[str, Any]] = []
    fundamental_reset = False
    for review in reviews or []:
        event_type = str(review.get("event_type") or "").lower()
        common = {
            "source": review.get("source"),
            "published_at": review.get("published_at"),
            "confidence": "HIGH" if review.get("source_tier") == "official" else "MEDIUM",
        }
        if event_type in inflection_map:
            inflections.append({"tag": inflection_map[event_type], **common})
        inflections.extend(derive_business_inflections(
            review.get("metrics"), source=review.get("source"),
            timestamp=review.get("published_at"),
        ))
        if event_type in contract_map:
            economics = review.get("economics") or {}
            contracts.append({"tag": contract_map[event_type], **common, **economics})
        if event_type in reset_types:
            fundamental_reset = True
    return inflections, contracts, fundamental_reset


def scan_universe(cfg: Any, conn: Any, tickers: list[str], quotes: dict[str, Any],
                  *, news_reviews: list[dict[str, Any]] | None = None,
                  business_by_ticker: dict[str, dict[str, Any]] | None = None,
                  now: datetime | None = None,
                  provider_fetcher: Callable[[Any, str], dict[str, Any]] = collect_provider_data,
                  persist: bool = True, use_live_providers: bool = True,
                  ) -> dict[str, dict[str, Any]]:
    """Bounded real pipeline integration for an already-cheap-filtered universe."""
    from services import db

    settings = getattr(cfg, "opportunity_v2_cfg", {}) or {}
    from services import business_change
    discovery_settings = getattr(cfg, "opportunity_discovery_v3_cfg", {}) or {}
    limit = max(
        int(settings.get("provider_tickers_per_run", 8)),
        int(discovery_settings.get("enrichment_limit", 20)), 1,
    )
    current = now or datetime.now(timezone.utc)
    as_of_iso = current.isoformat(timespec="seconds")
    reviews_by_ticker: dict[str, list[dict[str, Any]]] = {}
    for review in news_reviews or []:
        reviews_by_ticker.setdefault(str(review.get("ticker") or "").upper(), []).append(review)
    output: dict[str, dict[str, Any]] = {}
    ordered_tickers = [
        ticker for ticker in list(dict.fromkeys(
            str(value).upper() for value in tickers
        ))[:limit]
        if quotes.get(ticker) is not None and bool(_get(quotes.get(ticker), "ok"))
    ]
    provider_results: dict[str, dict[str, Any] | Exception] = {}
    if use_live_providers and ordered_tickers:
        workers = max(min(int(settings.get("provider_workers", 4)), len(ordered_tickers)), 1)
        with ThreadPoolExecutor(max_workers=workers,
                                thread_name_prefix="expectation-provider") as executor:
            futures = {
                ticker: executor.submit(provider_fetcher, cfg, ticker)
                for ticker in ordered_tickers
            }
            for ticker, future in futures.items():
                try:
                    provider_results[ticker] = future.result()
                except Exception as exc:
                    provider_results[ticker] = exc

    for ticker in ordered_tickers:
        quote = quotes.get(ticker)
        try:
            prefetched = provider_results.get(ticker)
            if isinstance(prefetched, Exception):
                raise prefetched
            provider_data = (prefetched if use_live_providers
                             else historical_provider_data(conn, ticker, as_of=current))
        except Exception as exc:
            # A revision-provider outage may remove confirmation, but must not
            # erase a first-party business-change trigger from research.
            provider_data = {
                "analyst_actions": [], "estimate_snapshots": [],
                "target_snapshots": [], "providers": {},
                "analyst_feed_status": "DEGRADED",
                "estimate_feed_status": "DEGRADED",
                "target_feed_status": "DEGRADED",
                "feed_status": "DEGRADED", "error": str(exc),
            }
        prior = db.latest_opportunity_revision_state(conn, ticker, as_of=as_of_iso) or {}
        stored_history_rows = _estimate_history_as_of(conn, ticker, current)
        previous_history = [_stored_estimate_snapshot(row) for row in stored_history_rows]
        if not previous_history:
            previous_history = list(prior.get("estimate_history") or [])
        previous_target_history = list(prior.get("target_history") or [])
        split_events = list(provider_data.get("split_events") or [])
        previous_history = [corporate_actions.normalize_per_share_snapshot(row, split_events)
                            for row in previous_history]
        previous_target_history = [corporate_actions.normalize_per_share_snapshot(row, split_events)
                                   for row in previous_target_history]
        fresh_estimate = _current_forward_estimate(
            list(provider_data.get("estimate_snapshots") or []), now=current
        )
        current_estimate = fresh_estimate or (previous_history[0] if previous_history else None) \
            or prior.get("provider_snapshot")
        history = previous_history
        if fresh_estimate:
            history = [*history, fresh_estimate][-120:]
        current_target = _current_target_snapshot(
            list(provider_data.get("target_snapshots") or []), now=current
        )
        target_history = previous_target_history
        if current_target:
            target_history = [*target_history, current_target][-120:]
        if fresh_estimate and persist:
            db.save_opportunity_estimate_snapshot(
                conn, _estimate_snapshot_row(ticker, fresh_estimate, current_target, current)
            )
        target_windows = _history_for_windows(previous_target_history, now=current)
        target_revision_30d = _pct_change(
            (target_windows.get(30) or {}).get("mean"),
            (current_target or {}).get("mean"),
        )
        if target_revision_30d is not None and abs(target_revision_30d) >= 700:
            target_revision_30d = None
        revision = (
            estimate_revision(
                current_estimate, _history_for_windows(previous_history, now=current)
            )
            if current_estimate else dict(prior.get("estimate_revisions") or {})
        )
        reset_at = prior.get("fundamental_reset_at")
        current_reset_dates = [
            review.get("published_at") for review in reviews_by_ticker.get(ticker, [])
            if str(review.get("event_type") or "").lower() in {
                "guidance_cut", "fundamental_reset", "restructuring", "divestiture",
                "impairment", "accounting_change", "business_model_change",
            } and review.get("published_at")
        ]
        if current_reset_dates:
            reset_at = max(current_reset_dates)
        inflection_rows, contract_rows, reset_from_news = evidence_from_news(
            reviews_by_ticker.get(ticker)
        )
        business_state = (business_by_ticker or {}).get(ticker) or {}
        business_tag_map = {
            "REVENUE_INFLECTION": "REVENUE_ACCELERATION",
            "SEGMENT_INFLECTION": "SEGMENT_ACCELERATION",
            "ORDER_INFLECTION": "ORDER_ACCELERATION",
            "BACKLOG_INFLECTION": "BACKLOG_ACCELERATION",
            "MARGIN_INFLECTION": "MARGIN_INFLECTION",
            "FCF_INFLECTION": "FCF_INFLECTION",
            "CAPACITY_CONSTRAINT": "CAPACITY_EXPANSION",
            "CUSTOMER_MIX_SHIFT": "CUSTOMER_MIX_CHANGE",
            "END_MARKET_SHIFT": "NEW_END_MARKET",
            "M&A_TRANSFORMATION": "BUSINESS_TRANSFORMATION",
        }
        for trigger in business_state.get("triggers") or []:
            tag = business_tag_map.get(trigger.get("class"))
            if tag and trigger.get("direction") == "POSITIVE":
                inflection_rows.append({
                    "tag": tag, "value": trigger.get("score"),
                    "comparison": trigger.get("segment_growth_gap_pp"),
                    "source": "business_change_v3", "timestamp": business_state.get("updated_at"),
                    "confidence": "HIGH" if trigger.get("strength") == "STRONG" else "MEDIUM",
                })
        business_reset = business_reset_from_state(business_state)
        actions = normalize_analyst_actions(
            list(provider_data.get("analyst_actions") or []), now=current,
            max_age_days=int(settings.get("analyst_action_max_age_days", 90)),
            institution_tiers=settings.get("institution_tiers"), reset_at=reset_at,
            split_events=list(provider_data.get("split_events") or []),
        )
        forward_pe = _number(_get(quote, "forward_pe"))
        valuation_score = None if forward_pe is None else (
            75.0 if forward_pe <= 18 else 60.0 if forward_pe <= 28 else 35.0
        )
        feed_status = str(provider_data.get("feed_status") or "UNAVAILABLE")
        analyst_feed_status = str(
            provider_data.get("analyst_feed_status") or feed_status
        )
        estimate_feed_status = str(
            provider_data.get("estimate_feed_status") or feed_status
        )
        target_feed_status = str(
            provider_data.get("target_feed_status") or feed_status
        )
        state = evaluate(
            ticker=ticker, quote=quote, analyst_actions=actions, revisions=revision,
            inflections=business_inflections(inflection_rows),
            contracts=contract_signals(contract_rows), valuation_score=valuation_score,
            target_revision_30d=target_revision_30d,
            fundamental_reset=(reset_from_news or business_reset
                               or bool(prior.get("fundamental_reset"))),
            analyst_breadth=business_change.analyst_revision_breadth(actions),
            revision_acceleration=business_change.revision_acceleration(revision),
            consensus_dispersion=business_change.consensus_dispersion(
                current_estimate, current_target
            ),
            data_quality={
                "analyst_revision_feed": analyst_feed_status,
                "estimate_revision_feed": estimate_feed_status,
                "target_revision_feed": target_feed_status,
                "providers": provider_data.get("providers") or {},
                "critical_degraded": (
                    analyst_feed_status != "AVAILABLE"
                    and estimate_feed_status != "AVAILABLE"
                    and target_feed_status != "AVAILABLE"
                ),
            }, cfg=settings,
        )
        state["estimate_history"] = history
        history_quality = revision_history_confidence(history, now=current)
        state.update(history_quality)
        state["target_history"] = target_history
        applicable_splits = [row for row in split_events
                             if str(row.get("effective_date") or "")[:10]
                             <= current.date().isoformat()]
        latest_split = max(applicable_splits, key=lambda row: str(row.get("effective_date"))) \
            if applicable_splits else {}
        adjusted_estimates = sum(
            row.get("corporate_action_normalization", {}).get("status") == "ADJUSTED"
            for row in previous_history
        )
        adjusted_targets = sum(
            row.get("corporate_action_normalization", {}).get("status") == "ADJUSTED"
            for row in previous_target_history
        )
        state["corporate_actions"] = {
            "split_source_status": provider_data.get("split_status"),
            "split_factor": latest_split.get("factor"),
            "split_date": latest_split.get("effective_date"),
            "market_effective_date": latest_split.get("effective_date"),
            "price_adjusted": str(_get(quote, "price_adjustment") or "")
                              in {"split_and_dividend_adjusted", "current_split_basis"},
            "eps_adjusted": bool(adjusted_estimates) or bool(
                latest_split and fresh_estimate and
                str(fresh_estimate.get("captured_at") or "")[:10]
                >= str(latest_split.get("effective_date"))
            ),
            "analyst_targets_adjusted_count": sum(
                bool(row.get("analyst_target_adjusted")) for row in actions
            ),
            "analyst_target_adjusted": any(
                row.get("analyst_target_adjusted") for row in actions
            ),
            "consensus_series_adjusted": adjusted_estimates + adjusted_targets,
            "unverified_target_jumps": sum(
                row.get("target_basis_status") == "IMPLAUSIBLE_TARGET_JUMP_UNVERIFIED"
                for row in actions
            ),
        }
        state["fundamental_reset_at"] = reset_at
        state["provider_snapshot"] = current_estimate
        state["business_change"] = business_state
        state["discovery_priority"] = business_state.get("discovery_priority")
        state["discovery_stage"] = business_state.get("discovery_stage")
        if business_state.get("decision") == "RISK_REVIEW":
            state["decision"] = RISK_REVIEW
            state["subtype"] = "TURNAROUND"
        elif (business_state.get("decision") == "RESEARCH_NOW"
              and state.get("decision") not in {RISK_REVIEW}):
            state["decision"] = RESEARCH_NOW
            if state.get("subtype") == "QUALITY_DIP":
                state["subtype"] = "RERATING"
        if persist:
            db.upsert_opportunity_revision_state(conn, state)
            for capability_key, provider_result in (provider_data.get("providers") or {}).items():
                provider_name, _, capability = str(capability_key).partition(":")
                status = str(provider_result.get("status") or "unknown")
                error = str(provider_result.get("error") or "").lower()
                rows = provider_result.get("data") or []
                db.save_opportunity_provider_health(conn, {
                    "provider": provider_name, "capability": capability or "unknown",
                    "status": status, "requests": int(status != "not_queried"),
                    "successes": int(status == "ok"),
                    "timeouts": int("timeout" in error),
                    "forbidden": int("403" in error or "forbidden" in error),
                    "rate_limited": int("429" in error or "rate" in error and "limit" in error),
                    "empty_results": int(status == "ok" and not rows),
                    "unique_tickers": int(bool(rows)),
                    "metadata": {"ticker": ticker, "error": provider_result.get("error")},
                })
        for action in actions:
            if not persist:
                continue
            db.save_opportunity_expectation_event(conn, {
                "ticker": ticker, "event_type": "ANALYST_ACTION",
                "provider": action.get("source"), "institution": action.get("institution"),
                "previous_value": action.get("previous_rating"),
                "new_value": action.get("new_rating"),
                "pct_change": action.get("price_target_change_pct"),
                "event_date": action.get("action_date"),
                "freshness": action.get("analyst_freshness"),
                "metadata": action, "dedupe_key": action["fingerprint"],
            })
        output[ticker] = state
    return output


def _get(value: Any, key: str) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)
