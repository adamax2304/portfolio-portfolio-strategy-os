"""Small, provenance-first valuation context for shortlisted candidates.

This is intentionally not a new buy gate.  It gives reviewers an honest
answer to "what valuation data was actually available?" without turning a
failed endpoint into a fake cheap/expensive conclusion.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

import requests


def _number(value: Any) -> float | None:
    try:
        number = float(value)
        return number if number == number else None
    except (TypeError, ValueError):
        return None


def _fx_rate(yf: Any, base: str, quote: str) -> float | None:
    if not base or not quote:
        return None
    if base == quote:
        return 1.0
    try:
        fast = yf.Ticker(f"{base}{quote}=X").fast_info
        if hasattr(fast, "get"):
            value = fast.get("last_price") or fast.get("lastPrice")
        else:
            value = fast["last_price"]
        rate = _number(value)
        return rate if rate and rate > 0 else None
    except Exception:
        return None


def _context(*, metrics: dict[str, Any], sources: list[str], reason: str | None,
             status_override: str | None = None,
             normalization: dict[str, Any] | None = None,
             company_metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    available = {key: value for key, value in metrics.items() if value is not None}
    decision_metrics = {
        "forward_pe", "ev_to_ebitda", "price_to_sales", "earnings_growth",
        "ebitda", "free_cash_flow", "fcf_yield", "net_debt_to_ebitda",
        "normalized_ebitda", "normalized_free_cash_flow",
        "normalized_ev_to_ebitda", "normalized_fcf_yield",
        # Fund instruments need fund economics, not company cash-flow fields.
        "nav_price", "premium_discount_pct", "expense_ratio",
        "fund_total_assets", "holdings_count",
    }
    decision_available = {
        key: value for key, value in available.items() if key in decision_metrics
    }
    status = status_override or (
        "AVAILABLE" if decision_available else "PARTIAL" if available else "UNAVAILABLE"
    )
    if status == "PARTIAL" and not reason:
        reason = (
            "descriptive market/balance-sheet fields are available, but no "
            "decision-useful valuation multiple or cash-flow metric was found"
        )
    return {
        "valuation_status": status,
        "valuation_source": ", ".join(sources) if sources else None,
        "valuation_timestamp": datetime.now().isoformat(timespec="seconds"),
        "valuation_reason": reason if status in {"UNAVAILABLE", "UNCERTAIN", "PARTIAL"} else None,
        "metrics": available,
        "company_metadata": company_metadata or {},
        "normalization": normalization or {"status": "NOT_REQUIRED"},
    }


def hydrate_from_sec(context: dict[str, Any] | None,
                     sec_fundamentals: dict[str, Any] | None) -> dict[str, Any]:
    """Merge already-ingested SEC Company Facts without another provider call.

    The automatic Opportunity scan limits expensive metadata lookups, but that
    must not hide a locally stored first-party balance sheet from a shortlisted
    candidate.  This helper only fills absent fields and preserves the original
    valuation-provider provenance.
    """
    output = dict(context or {})
    metrics = dict(output.get("metrics") or {})
    facts = dict(sec_fundamentals or {})
    if not facts:
        return output
    for target, source in (
        ("cash", "cash"), ("debt", "debt"),
        ("free_cash_flow", "free_cash_flow"),
        ("total_revenue", "revenue"),
    ):
        if _number(metrics.get(target)) is None:
            metrics[target] = _number(facts.get(source))
    if _number(metrics.get("net_debt")) is None:
        cash, debt = _number(metrics.get("cash")), _number(metrics.get("debt"))
        if cash is not None and debt is not None:
            metrics["net_debt"] = debt - cash
    sources = [item.strip() for item in str(output.get("valuation_source") or "").split(",")
               if item.strip() and item.strip().casefold() != "none"]
    if "sec_company_facts" not in sources:
        sources.append("sec_company_facts")
    output["metrics"] = {key: value for key, value in metrics.items() if value is not None}
    output["valuation_source"] = ", ".join(sources)
    output.setdefault("valuation_timestamp", facts.get("filed_at"))
    if output["metrics"] and str(output.get("valuation_status") or "").upper() == "UNAVAILABLE":
        output["valuation_status"] = "PARTIAL"
    return output


def resolve(cfg, ticker: str, *, known_forward_pe: Any = None,
            sec_fundamentals: dict[str, Any] | None = None,
            post_earnings_assessment: dict[str, Any] | None = None,
            session=requests, timeout: float = 8.0) -> dict[str, Any]:
    """Collect only documented metrics and preserve their source.

    Finnhub is queried first when configured; yfinance is a targeted fallback
    for the small post-screen shortlist.  No unaudited web aggregator is used.
    """
    ticker = str(ticker).upper()
    metrics: dict[str, Any] = {
        "forward_pe": _number(known_forward_pe),
        "ev_to_ebitda": None,
        "price_to_sales": None,
        "earnings_growth": None,
        "enterprise_value": None,
        "market_cap": None,
        "cash": None,
        "debt": None,
        "net_debt": None,
        "ebitda": None,
        "free_cash_flow": None,
        "fcf_yield": None,
        "net_debt_to_ebitda": None,
        "total_revenue": None,
        "revenue_growth": None,
        "gross_margin": None,
        "operating_margin": None,
        "current_ratio": None,
        "market_price": None,
        "nav_price": None,
        "premium_discount_pct": None,
        "expense_ratio": None,
        "fund_total_assets": None,
        "holdings_count": None,
    }
    company_metadata: dict[str, Any] = {}
    yfinance_financial_fields: set[str] = set()
    sources: list[str] = ["quote_snapshot"] if metrics["forward_pe"] is not None else []
    failures: list[str] = []
    key = getattr(cfg, "finnhub_api_key", "") or ""
    if key:
        try:
            response = session.get(
                "https://finnhub.io/api/v1/stock/metric",
                params={"symbol": ticker, "metric": "all", "token": key}, timeout=timeout,
            )
            response.raise_for_status()
            metric = (response.json() or {}).get("metric") or {}
            # Finnhub reports trailing valuation proxies; those are labelled
            # as such and never silently promoted to forward P/E.
            metrics["ev_to_ebitda"] = _number(metric.get("evToEbitdaTTM"))
            metrics["price_to_sales"] = _number(metric.get("psTTM"))
            metrics["earnings_growth"] = _number(metric.get("epsGrowth3Y"))
            if any(value is not None for value in metrics.values()):
                sources.append("finnhub_stock_metric")
        except Exception as exc:  # fail-open; the candidate remains analyzable
            failures.append(f"finnhub metric unavailable: {type(exc).__name__}")
    else:
        failures.append("FINNHUB_API_KEY is not configured")
    try:
        import yfinance as yf

        info = yf.Ticker(ticker).info or {}
        company_metadata = {
            key: info.get(key) for key in (
                "longName", "shortName", "quoteType", "exchange", "country",
                "sector", "industry", "industryKey", "sectorKey", "website",
                "longBusinessSummary", "marketCap", "averageVolume", "currency",
                "financialCurrency",
                "fundFamily", "category", "legalType",
            ) if info.get(key) is not None
        }
        metrics["forward_pe"] = metrics["forward_pe"] or _number(info.get("forwardPE"))
        metrics["ev_to_ebitda"] = metrics["ev_to_ebitda"] or _number(info.get("enterpriseToEbitda"))
        metrics["price_to_sales"] = metrics["price_to_sales"] or _number(
            info.get("priceToSalesTrailing12Months")
        )
        metrics["earnings_growth"] = metrics["earnings_growth"] or _number(info.get("earningsGrowth"))
        metrics["enterprise_value"] = _number(info.get("enterpriseValue"))
        metrics["market_cap"] = _number(info.get("marketCap"))
        for metric_name, info_name in (
            ("cash", "totalCash"), ("debt", "totalDebt"), ("ebitda", "ebitda"),
            ("free_cash_flow", "freeCashflow"), ("total_revenue", "totalRevenue"),
        ):
            metrics[metric_name] = _number(info.get(info_name))
            if metrics[metric_name] is not None:
                yfinance_financial_fields.add(metric_name)
        metrics["revenue_growth"] = _number(info.get("revenueGrowth"))
        metrics["gross_margin"] = _number(info.get("grossMargins"))
        metrics["operating_margin"] = _number(info.get("operatingMargins"))
        metrics["current_ratio"] = _number(info.get("currentRatio"))
        metrics["market_price"] = _number(
            info.get("currentPrice") or info.get("regularMarketPrice")
        )
        metrics["nav_price"] = _number(info.get("navPrice"))
        metrics["expense_ratio"] = _number(
            info.get("annualReportExpenseRatio") or info.get("netExpenseRatio")
        )
        metrics["fund_total_assets"] = _number(info.get("totalAssets"))
        metrics["holdings_count"] = _number(info.get("holdingsCount"))
        if metrics["market_price"] and metrics["nav_price"]:
            metrics["premium_discount_pct"] = (
                float(metrics["market_price"]) / float(metrics["nav_price"]) - 1.0
            ) * 100.0
        if any(value is not None for value in metrics.values()) and "yfinance_info" not in sources:
            sources.append("yfinance_info")
    except Exception as exc:
        failures.append(f"yfinance metadata unavailable: {type(exc).__name__}")
    sec = sec_fundamentals or {}
    if metrics["cash"] is None:
        metrics["cash"] = _number(sec.get("cash"))
    if metrics["debt"] is None:
        metrics["debt"] = _number(sec.get("debt"))
    if metrics["free_cash_flow"] is None:
        metrics["free_cash_flow"] = _number(sec.get("free_cash_flow"))
    if sec and "sec_company_facts" not in sources:
        sources.append("sec_company_facts")
    quote_currency = str(company_metadata.get("currency") or "").upper()
    financial_currency = str(company_metadata.get("financialCurrency") or "").upper()
    currency_normalization: dict[str, Any] = {
        "status": "NOT_REQUIRED", "quote_currency": quote_currency or None,
        "financial_currency": financial_currency or None, "fx_rate": None,
        "conflicts": [],
    }
    if quote_currency and financial_currency and quote_currency != financial_currency:
        rate = _fx_rate(yf, financial_currency, quote_currency)
        if rate is None:
            currency_normalization.update(
                status="CROSS_CURRENCY_RATE_UNAVAILABLE",
                reason="financial-statement currency differs from quote currency",
            )
        else:
            for field in yfinance_financial_fields:
                original = metrics.get(field)
                if original is None:
                    continue
                metrics[f"reported_{field}"] = original
                metrics[field] = float(original) * rate
            currency_normalization.update(
                status="CROSS_CURRENCY_NORMALIZED", fx_rate=rate,
                source="yfinance_fx",
            )
            sources.append("yfinance_fx")
    if metrics["debt"] is not None and metrics["cash"] is not None:
        metrics["net_debt"] = metrics["debt"] - metrics["cash"]
    can_reconcile_enterprise_value = (
        not quote_currency or not financial_currency or quote_currency == financial_currency
        or currency_normalization["status"] == "CROSS_CURRENCY_NORMALIZED"
    )
    if (can_reconcile_enterprise_value and metrics["market_cap"]
            and metrics["net_debt"] is not None):
        derived_ev = float(metrics["market_cap"]) + float(metrics["net_debt"])
        if derived_ev > 0:
            reported_ev = metrics.get("enterprise_value")
            metrics["derived_enterprise_value"] = derived_ev
            mismatch = reported_ev is not None and not (
                0.5 <= float(reported_ev) / derived_ev <= 2.0
            )
            if reported_ev is None or mismatch:
                if mismatch:
                    metrics["reported_enterprise_value"] = reported_ev
                    currency_normalization["conflicts"].append(
                        "provider enterprise value failed market-cap/net-debt plausibility check"
                    )
                metrics["enterprise_value"] = derived_ev
    if metrics.get("enterprise_value") and metrics.get("ebitda") and metrics["ebitda"] > 0:
        derived_multiple = float(metrics["enterprise_value"]) / float(metrics["ebitda"])
        reported_multiple = metrics.get("ev_to_ebitda")
        multiple_mismatch = reported_multiple is not None and not (
            0.5 <= float(reported_multiple) / derived_multiple <= 2.0
        )
        metrics["derived_ev_to_ebitda"] = derived_multiple
        if reported_multiple is None or multiple_mismatch:
            if multiple_mismatch:
                metrics["reported_ev_to_ebitda"] = reported_multiple
                currency_normalization["conflicts"].append(
                    "provider EV/EBITDA failed reconciled enterprise-value check"
                )
            metrics["ev_to_ebitda"] = derived_multiple
    if currency_normalization["conflicts"]:
        currency_normalization["status"] = "PROVIDER_VALUE_RECONCILED"
    if metrics["market_cap"] and metrics["free_cash_flow"] is not None:
        metrics["fcf_yield"] = metrics["free_cash_flow"] / metrics["market_cap"]
    if metrics["net_debt"] is not None and metrics["ebitda"] and metrics["ebitda"] > 0:
        metrics["net_debt_to_ebitda"] = metrics["net_debt"] / metrics["ebitda"]

    assessment = post_earnings_assessment or {}
    if str(assessment.get("classification") or "") == "FUNDAMENTAL_RESET":
        # A reported enterprise multiple can be mechanically correct while
        # still describing the pre-disposition business. Do not label that
        # result unavailable or, worse, attractively cheap. Preserve the
        # reported facts and explicitly require a pro-forma reconstruction.
        pro_forma = dict(assessment.get("normalized_financials") or {})
        normalized_ebitda = _number(pro_forma.get("ebitda"))
        normalized_fcf = _number(pro_forma.get("free_cash_flow"))
        normalized_debt = _number(pro_forma.get("debt"))
        normalized_cash = _number(pro_forma.get("cash"))
        if normalized_ebitda is not None:
            metrics["normalized_ebitda"] = normalized_ebitda
        if normalized_fcf is not None:
            metrics["normalized_free_cash_flow"] = normalized_fcf
        if normalized_debt is not None and normalized_cash is not None:
            metrics["normalized_net_debt"] = normalized_debt - normalized_cash
        if metrics.get("enterprise_value") and normalized_ebitda and normalized_ebitda > 0:
            metrics["normalized_ev_to_ebitda"] = metrics["enterprise_value"] / normalized_ebitda
        if metrics.get("market_cap") and normalized_fcf is not None:
            metrics["normalized_fcf_yield"] = normalized_fcf / metrics["market_cap"]
        normalized_complete = normalized_ebitda is not None and normalized_fcf is not None
        normalization = {
            "status": "PRO_FORMA_AVAILABLE" if normalized_complete else "RECONSTRUCTION_REQUIRED",
            "reason": (
                "post-reset EBITDA and free cash flow were supplied as pro-forma inputs"
                if normalized_complete else
                "business perimeter/guidance changed; reported multiples are not normalized"
            ),
            "event_date": assessment.get("event_date"),
            "currency_normalization": currency_normalization,
        }
        return _context(
            metrics=metrics, sources=sources,
            reason="valuation uncertain until post-reset fundamentals are normalized",
            status_override="PARTIAL" if normalized_complete else "UNCERTAIN",
            normalization=normalization,
            company_metadata=company_metadata,
        )
    return _context(
        metrics=metrics, sources=sources, reason="; ".join(failures) or None,
        company_metadata=company_metadata, normalization=currency_normalization,
    )


def enrich(cfg, candidates: list[dict[str, Any]], *, limit: int = 3,
           priority_min: float | None = None,
           extended_limit: int | None = None,
           fundamentals_by_ticker: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Attach valuation context to a bounded shortlist.

    SEC hydration remains cheap and applies to every supplied candidate.  The
    provider-backed pass keeps its ordinary ranking limit, while candidates
    already important enough for a research notification can receive the same
    context within a separate, still-bounded limit.  This prevents a surfaced
    ``RESEARCH_NOW`` idea from displaying stale ``UNAVAILABLE`` valuation just
    because it ranked fourth in a broad scan.
    """
    checked = 0
    fundamentals_by_ticker = fundamentals_by_ticker or {}
    # First-party SEC facts are free, deterministic enrichment.  Apply this to
    # every already-shortlisted Opportunity before the deliberately bounded
    # Finnhub/yfinance pass below.
    for candidate in candidates:
        ticker = str(candidate.get("ticker") or "").upper()
        current = hydrate_from_sec(
            candidate.get("valuation_context") or {
                "valuation_status": candidate.get("valuation_status", "UNAVAILABLE"),
                "valuation_source": candidate.get("valuation_source"),
                "valuation_timestamp": candidate.get("valuation_timestamp"),
                "valuation_reason": candidate.get("valuation_reason"),
                "metrics": {}, "normalization": {"status": "NOT_REQUIRED"},
            },
            fundamentals_by_ticker.get(ticker),
        )
        candidate["valuation_context"] = current
        candidate["valuation_status"] = current.get("valuation_status", "UNAVAILABLE")
        candidate["valuation_source"] = current.get("valuation_source")
        candidate["valuation_timestamp"] = current.get("valuation_timestamp")
        candidate["valuation_reason"] = current.get("valuation_reason")
    # Fundamental-reset candidates are not trade-ready, but they deserve an
    # honest valuation diagnosis before ordinary ranked candidates.
    prioritized = sorted(
        candidates,
        key=lambda candidate: (
            str((candidate.get("post_earnings_assessment") or {}).get("classification") or "")
            != "FUNDAMENTAL_RESET",
            -float(candidate.get("score") or 0.0),
        ),
    )
    selected = list(prioritized[:max(int(limit), 0)])
    if priority_min is not None:
        max_selected = max(int(extended_limit if extended_limit is not None else limit), 0)
        selected_ids = {id(candidate) for candidate in selected}
        for candidate in prioritized:
            if len(selected) >= max_selected:
                break
            if id(candidate) in selected_ids:
                continue
            priority = max(
                float(candidate.get("discovery_priority") or 0.0),
                float(candidate.get("score") or 0.0),
            )
            if priority >= float(priority_min):
                selected.append(candidate)
                selected_ids.add(id(candidate))

    for candidate in selected:
        context = resolve(cfg, candidate.get("ticker", ""),
                          known_forward_pe=candidate.get("forward_pe"),
                          sec_fundamentals=fundamentals_by_ticker.get(
                              str(candidate.get("ticker") or "").upper()
                          ),
                          post_earnings_assessment=candidate.get("post_earnings_assessment"))
        candidate["valuation_context"] = context
        candidate["valuation_status"] = context["valuation_status"]
        candidate["valuation_source"] = context["valuation_source"]
        candidate["valuation_timestamp"] = context["valuation_timestamp"]
        candidate["valuation_reason"] = context["valuation_reason"]
        candidate["forward_pe"] = context["metrics"].get("forward_pe")
        checked += 1
    return {"checked": checked, "selected": [
        str(candidate.get("ticker") or "").upper() for candidate in selected
    ]}
