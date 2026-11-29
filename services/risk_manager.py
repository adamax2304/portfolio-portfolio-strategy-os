"""Risk manager (ТЗ §4, §7.1, §8, §10).

- correlation_guardrail: aggregate weight of the ai_capex_cluster vs a ceiling —
  the whole point of v2, catching several core sectors falling on one driver.
- single-position limits: max core stock, spacex cap, quantum-in-core = 0.
- macro_kill_switch: manual flag in MVP (no auto capex feed).

Pure functions over the portfolio state so they are unit-testable without network.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from services.portfolio import PortfolioState, SectorWeight


@dataclass
class GuardrailResult:
    combined_weight: float
    max_combined: float
    exceeded: bool
    over_by: float
    cluster: list[str]
    suggestion: str


def correlation_guardrail(
    sector_weights: list[SectorWeight], guardrail_cfg: dict[str, Any]
) -> GuardrailResult:
    cluster = list(guardrail_cfg.get("ai_capex_cluster", []))
    max_combined = float(guardrail_cfg.get("max_combined_weight", 58))
    by_sector = {sw.sector: sw.actual_pct for sw in sector_weights}
    combined = round(sum(by_sector.get(s, 0.0) for s in cluster), 2)
    over_by = round(combined - max_combined, 2)
    exceeded = combined > max_combined
    suggestion = (
        guardrail_cfg.get("action_if_exceeded",
                          "trim into underweight non-cluster sector")
        if exceeded
        else "within limit"
    )
    return GuardrailResult(
        combined_weight=combined,
        max_combined=max_combined,
        exceeded=exceeded,
        over_by=over_by,
        cluster=cluster,
        suggestion=suggestion,
    )


@dataclass
class LimitViolation:
    ticker: str | None
    rule: str
    detail: str


def position_limit_violations(
    state: PortfolioState,
    risk_rules: dict[str, Any],
    targets: dict[str, float],
    etf_tickers: set[str] | None = None,
) -> list[LimitViolation]:
    """`etf_tickers`: diversified baskets exempt from the single-STOCK cap (§8).

    max_single_core_stock_weight is a single-company concentration rule. Sector
    ETFs (XLV, URA, SMH…) are meant to be large — a healthcare target of 20% is
    normal — and are governed by sector weights + the correlation guardrail, not
    the 7% single-name cap. Only individual stocks are capped here.
    """
    out: list[LimitViolation] = []
    book = state.long_term_book_value
    if book <= 0:
        return out

    etfs = {t.upper() for t in (etf_tickers or set())}
    max_core = float(risk_rules.get("max_single_core_stock_weight", 7))
    ticker_caps = {
        str(ticker).upper(): float(limit)
        for ticker, limit in (risk_rules.get("ticker_max_core_weight_pct", {}) or {}).items()
    }
    max_spacex = float(risk_rules.get("max_spacex_weight", 5))
    max_quantum = float(risk_rules.get("max_quantum_total_weight", 0))

    for p in state.positions:
        if p.is_speculative or not p.priced:
            continue
        weight = (p.market_value or 0.0) / book * 100.0

        # single-STOCK concentration — skip broad index and any known ETF basket
        is_basket = p.sector == "broad_index" or p.ticker.upper() in etfs
        ticker_cap = ticker_caps.get(p.ticker.upper())
        effective_cap = min(max_core, ticker_cap) if ticker_cap is not None else max_core
        if not is_basket and weight > effective_cap:
            rule = (
                "ticker_max_core_weight_pct"
                if ticker_cap is not None and ticker_cap <= max_core
                else "max_single_core_stock_weight"
            )
            out.append(LimitViolation(
                p.ticker, rule,
                f"{p.ticker} = {weight:.1f}% > {effective_cap:g}% of book",
            ))

    # spacex sleeve aggregate
    spacex_mv = sum((p.market_value or 0.0) for p in state.positions
                    if p.sector == "spacex_space_frontier" and p.priced and not p.is_speculative)
    spacex_w = spacex_mv / book * 100.0
    if spacex_w > max_spacex:
        out.append(LimitViolation(
            None, "max_spacex_weight",
            f"spacex sleeve = {spacex_w:.1f}% > {max_spacex}%",
        ))

    # quantum must never appear in core
    quantum_mv = sum((p.market_value or 0.0) for p in state.positions
                     if (p.sector or "").startswith("quantum") and not p.is_speculative and p.priced)
    quantum_w = quantum_mv / book * 100.0
    if quantum_w > max_quantum:
        out.append(LimitViolation(
            None, "max_quantum_total_weight",
            f"quantum in core = {quantum_w:.1f}% > {max_quantum}% (must live in speculative_sleeve)",
        ))

    return out


MACRO_KILL_SWITCH_SETTING_KEY = "macro_kill_switch_state"


def macro_kill_switch_active(conn, strategy: dict[str, Any]) -> bool:
    """DB setting wins (so /macro on|off takes effect on already-running
    processes without a restart); strategy.yaml's `state` is only the seed
    for a fresh DB with no override yet."""
    from services import db
    override = db.get_setting(conn, MACRO_KILL_SWITCH_SETTING_KEY)
    if override is not None:
        return override.lower() == "active"
    return str(strategy.get("macro_kill_switch", {}).get("state", "inactive")).lower() == "active"


@dataclass
class SellTrimSignal:
    ticker: str | None
    action: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {"ticker": self.ticker, "action": self.action, "reason": self.reason}


def sell_trim_signals(
    state: PortfolioState,
    sell_trim_rules: dict[str, Any],
    guardrail: GuardrailResult,
    quotes: dict[str, Any],
    thresholds: dict[str, Any],
) -> list[SellTrimSignal]:
    """Rule-based trim suggestions (ТЗ §10). Always suggestions — never auto-sell."""
    out: list[SellTrimSignal] = []
    core = sell_trim_rules.get("core_trim", {})
    tp = float(core.get("take_profit_pct", 25))
    rsi_hot = float(core.get("rsi_overbought", thresholds.get("rsi_overbought", 72)))

    for p in state.positions:
        if p.is_speculative or not p.priced or p.unrealized_pnl_pct is None:
            continue
        q = quotes.get(p.ticker)
        rsi = getattr(q, "rsi", None) if q is not None else None
        if p.unrealized_pnl_pct >= tp and rsi is not None and rsi >= rsi_hot:
            out.append(SellTrimSignal(
                p.ticker, "trim_partial",
                f"{p.ticker} +{p.unrealized_pnl_pct:.0f}% & RSI {rsi:.0f} "
                f"(≥{tp:.0f}% / {rsi_hot:.0f}) — take partial profit, keep core",
            ))

    if guardrail.exceeded:
        out.append(SellTrimSignal(
            None, "correlation_trim",
            f"ai_capex_cluster {guardrail.combined_weight:.1f}% > "
            f"{guardrail.max_combined:.0f}% — REBALANCE REVIEW: pause/reduce new "
            "cluster purchases and use new capital for underweights; no automatic sale",
        ))
    return out


def speculative_sleeve_status(
    state: PortfolioState, strategy: dict[str, Any]
) -> dict[str, Any]:
    """Return the configured spec budget view without coupling it to CORE."""
    from services import speculative
    return speculative.sleeve_summary(state, strategy.get("speculative_sleeve", {}))
