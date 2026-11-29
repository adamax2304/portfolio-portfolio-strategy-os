"""Speculative sleeve (ТЗ §7.3, §2, §8, §18 speculative_score).

Two halves:
1. Risk management (original): stop-loss / take-profit levels, per-trade and
   sleeve-size limit checks, open-position signals.
2. Candidate scoring (added later): `speculative_score` weights have lived in
   strategy.yaml since Phase 0 but were never wired to real features — this
   was dead config. `find_speculative_candidates` closes that gap by scoring
   the quantum/speculative watchlist against price action (unusual volume,
   breakout, already-pumped) + whale/insider hits (reused from
   Phase 2, same data) + narrative acceleration (public media velocity,
   services/public_narrative)
   + no_exit_plan (does thesis_notes have an entry for this ticker).

All functions are pure and unit-tested (no network) — callers pass in
already-fetched quotes / already-scanned whale-insider-narrative dicts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def stop_tp_levels(avg_price: float, volatile: bool, spec_cfg: dict[str, Any]) -> dict[str, float]:
    """Stop / TP1 / TP2 price levels for a spec position (§7.3)."""
    sl = spec_cfg.get("stop_loss", {"normal": -10, "volatile": -15})
    tp = spec_cfg.get("take_profit", {"tp1": 20, "tp2": 40})
    stop_pct = float(sl.get("volatile" if volatile else "normal", -10))
    tp1_pct = float(tp.get("tp1", 20))
    tp2_pct = float(tp.get("tp2", 40))
    return {
        "stop_pct": stop_pct,
        "tp1_pct": tp1_pct,
        "tp2_pct": tp2_pct,
        "stop": round(avg_price * (1 + stop_pct / 100.0), 4),
        "tp1": round(avg_price * (1 + tp1_pct / 100.0), 4),
        "tp2": round(avg_price * (1 + tp2_pct / 100.0), 4),
    }


def is_volatile(beta: float | None, sector: str | None, spec_cfg: dict[str, Any]) -> bool:
    vol_sectors = {s for s in spec_cfg.get("volatile_sectors", [])}
    if sector and sector in vol_sectors:
        return True
    thr = float(spec_cfg.get("volatile_beta_threshold", 1.5))
    return beta is not None and beta >= thr


def position_signal(price: float, levels: dict[str, float]) -> str:
    if price <= levels["stop"]:
        return "STOP_HIT"
    if price >= levels["tp2"]:
        return "TP2_HIT"
    if price >= levels["tp1"]:
        return "TP1_HIT"
    return "open"


@dataclass
class SpecPositionView:
    ticker: str
    sector: str | None
    avg_price: float
    price: float
    pnl_pct: float
    volatile: bool
    stop: float
    tp1: float
    tp2: float
    signal: str

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__


def evaluate_positions(state, spec_cfg: dict[str, Any], quotes: dict[str, Any]) -> list[dict]:
    out: list[dict] = []
    for p in state.positions:
        if not p.is_speculative or not p.priced:
            continue
        q = quotes.get(p.ticker)
        beta = getattr(q, "beta", None) if q is not None else None
        vol = is_volatile(beta, p.sector, spec_cfg)
        levels = stop_tp_levels(p.avg_price, vol, spec_cfg)
        signal = position_signal(p.price, levels)
        out.append(SpecPositionView(
            ticker=p.ticker, sector=p.sector, avg_price=p.avg_price, price=p.price,
            pnl_pct=round(p.unrealized_pnl_pct or 0.0, 2), volatile=vol,
            stop=levels["stop"], tp1=levels["tp1"], tp2=levels["tp2"], signal=signal,
        ).as_dict())
    return out


def check_add(book_value: float, open_spec_count: int, current_spec_value: float,
              proposed_value: float, high_conviction: bool,
              spec_cfg: dict[str, Any]) -> list[str]:
    """Limit checks when opening a spec position (§7.3, §8). Returns violations
    (empty = OK). Advisory — the caller warns, never hard-blocks.

    `max_single_trade_usd` (optional) is a flat dollar cap, checked unconditionally
    — the %-of-book checks below are meaningless while the core book is near $0."""
    out: list[str] = []
    max_open = int(spec_cfg.get("max_open_spec_trades", 5))
    budget_model = str(spec_cfg.get("budget_model", "book_percentage"))
    max_total_capital = spec_cfg.get("max_total_capital_usd")
    max_single_pct = float(spec_cfg.get("max_high_conviction_trade_weight", 2) if high_conviction
                           else spec_cfg.get("max_single_trade_weight", 1))
    max_total_pct = float(spec_cfg.get("max_total_weight", 10))
    max_single_usd = spec_cfg.get("max_single_trade_usd")

    if open_spec_count >= max_open:
        out.append(f"max_open_spec_trades: already {open_spec_count} open (limit {max_open})")
    if max_single_usd is not None and proposed_value > float(max_single_usd):
        out.append(f"trade ${proposed_value:.2f} > flat cap ${float(max_single_usd):.0f}/trade")
    if budget_model == "independent_capital_pool" or max_total_capital is not None:
        if max_total_capital is None:
            out.append("independent speculative pool requires max_total_capital_usd")
        elif current_spec_value + proposed_value > float(max_total_capital):
            out.append(
                f"speculative pool would be ${current_spec_value + proposed_value:.2f} "
                f"> ${float(max_total_capital):.2f} independent cap"
            )
    elif book_value > 0:
        w = proposed_value / book_value * 100.0
        if w > max_single_pct:
            label = "high-conviction " if high_conviction else ""
            out.append(f"single {label}trade {w:.2f}% > {max_single_pct:.0f}% of book")
        total_w = (current_spec_value + proposed_value) / book_value * 100.0
        if total_w > max_total_pct:
            out.append(f"sleeve would be {total_w:.1f}% > {max_total_pct:.0f}% of book")
    return out


def sleeve_summary(state, spec_cfg: dict[str, Any]) -> dict[str, Any]:
    book = state.long_term_book_value
    val = state.speculative_value
    budget_model = str(spec_cfg.get("budget_model", "book_percentage"))
    max_capital = spec_cfg.get("max_total_capital_usd")
    if budget_model == "independent_capital_pool" or max_capital is not None:
        cap = float(max_capital or 0.0)
        usage = (val / cap * 100.0) if cap > 0 else 0.0
        return {
            "value": round(val, 2),
            "budget_model": "independent_capital_pool",
            "max_total_capital_usd": round(cap, 2),
            "remaining_capital_usd": round(max(cap - val, 0.0), 2),
            "budget_usage_pct": round(usage, 2),
            "exceeded": val > cap if cap > 0 else True,
            "open_trades": sum(1 for p in state.positions if p.is_speculative and p.priced),
            "max_open_spec_trades": int(spec_cfg.get("max_open_spec_trades", 5)),
        }
    weight = (val / book * 100.0) if book > 0 else 0.0
    max_total = float(spec_cfg.get("max_total_weight", 10))
    return {
        "value": round(val, 2),
        "weight_pct_of_book": round(weight, 2),
        "max_total_weight": max_total,
        "exceeded": weight > max_total,
        "open_trades": sum(1 for p in state.positions if p.is_speculative and p.priced),
        "max_open_spec_trades": int(spec_cfg.get("max_open_spec_trades", 5)),
    }


# --- candidate scoring (§18 speculative_score — real features, not dead config) --
def _get(quote: Any, attr: str) -> Any:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get(attr)
    return getattr(quote, attr, None)


def build_speculative_features(
    quote: Any,
    whale_hit: bool,
    insider_hit: bool,
    narrative_hit: bool,
    has_thesis: bool,
    thresholds: dict[str, Any],
) -> dict[str, bool]:
    """Translate a quote + external signals into the §18 speculative_score
    boolean features. `has_thesis`: does thesis_notes have an entry for this
    ticker — the closest DB-derivable proxy for "has an actual exit plan"."""
    rsi = _get(quote, "rsi")
    price = _get(quote, "price")
    ma20 = _get(quote, "ma20")
    ma50 = _get(quote, "ma50")
    vol_ratio = _get(quote, "volume_ratio")
    unusual_vol_thr = float(thresholds.get("unusual_volume_ratio", 2.0))
    pumped_rsi_thr = float(thresholds.get("already_pumped_rsi", 80))
    breakout_rsi_lo = float(thresholds.get("breakout_rsi_low", 55))
    breakout_rsi_hi = float(thresholds.get("breakout_rsi_high", 75))

    unusual_volume = vol_ratio is not None and vol_ratio >= unusual_vol_thr
    breakout_setup = (price is not None and ma20 is not None and ma50 is not None
                      and price > ma20 > ma50 and rsi is not None
                      and breakout_rsi_lo <= rsi <= breakout_rsi_hi)
    already_pumped = rsi is not None and rsi >= pumped_rsi_thr

    return {
        "unusual_volume": bool(unusual_volume),
        "whale_activity": bool(whale_hit),
        "insider_buying": bool(insider_hit),
        "narrative_acceleration": bool(narrative_hit),
        "breakout_setup": bool(breakout_setup),
        "already_pumped_too_much": bool(already_pumped),
        # Average dollar volume is display-only for this small, manually
        # executed sleeve. Breakout confirmation still requires valid RVOL.
        "poor_liquidity": False,
        "no_exit_plan": not bool(has_thesis),
    }


def score_speculative_candidate(
    quote: Any, whale_hit: bool, insider_hit: bool, narrative_hit: bool,
    has_thesis: bool, scoring_cfg: dict[str, Any], thresholds: dict[str, Any],
) -> tuple[float, dict[str, bool], bool]:
    from services import scoring
    spec_cfg = scoring_cfg.get("speculative_score", {})
    weights = spec_cfg.get("weights", {})
    threshold = float(spec_cfg.get("include_in_report_if", 6))
    feats = build_speculative_features(
        quote, whale_hit, insider_hit, narrative_hit, has_thesis, thresholds)
    total = scoring.score(feats, weights)
    return total, feats, scoring.include_in_report(total, threshold)


def find_speculative_candidates(
    cfg, quotes: dict[str, Any], whale_by_ticker: dict[str, list] | None = None,
    insider_by_ticker: dict[str, list] | None = None,
    narrative_by_ticker: dict[str, Any] | None = None,
    tickers_with_thesis: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Scores the speculative universe (caller decides which tickers — typically
    the quantum_speculative watchlist + existing spec holdings + /watch'd spec
    names). Reuses the SAME whale/insider dicts Phase 2 already builds for
    opportunity scoring — no extra fetches."""
    whale_by_ticker = whale_by_ticker or {}
    insider_by_ticker = insider_by_ticker or {}
    narrative_by_ticker = narrative_by_ticker or {}
    tickers_with_thesis = tickers_with_thesis or set()
    thresholds = cfg.strategy.get("speculative_thresholds", {})

    out: list[dict[str, Any]] = []
    for ticker, q in quotes.items():
        if q is None or not getattr(q, "ok", False):
            continue
        whale_hit = ticker in whale_by_ticker
        insider_hit = ticker in insider_by_ticker
        narrative_hit = ticker in narrative_by_ticker
        has_thesis = ticker in tickers_with_thesis
        total, feats, include = score_speculative_candidate(
            q, whale_hit, insider_hit, narrative_hit, has_thesis, cfg.scoring, thresholds)
        if not include:
            continue
        out.append({
            "ticker": ticker,
            "score": total,
            "price": _get(q, "price"),
            "rsi": _get(q, "rsi"),
            "volume_ratio": _get(q, "volume_ratio"),
            "whale_activity": whale_hit,
            "insider_buying": insider_hit,
            "narrative_acceleration": narrative_hit,
            "reason": _spec_reason(feats),
        })
    out.sort(key=lambda c: -c["score"])
    return out


def _spec_reason(feats: dict[str, bool]) -> str:
    positive = [k for k, v in feats.items() if v and k not in
               ("already_pumped_too_much", "poor_liquidity", "no_exit_plan")]
    warnings = [k for k, v in feats.items() if v and k in
               ("already_pumped_too_much", "poor_liquidity", "no_exit_plan")]
    reason = ", ".join(positive) if positive else "weak signal"
    if warnings:
        reason += " (⚠️ " + ", ".join(warnings) + ")"
    return reason


def render_spec(positions: list[dict], sleeve: dict[str, Any]) -> str:
    lines = [f"🎲 Speculative sleeve: ${sleeve['value']:,.0f} "
             f"({sleeve['weight_pct_of_book']:.1f}% of book, "
             f"{sleeve['open_trades']}/{sleeve['max_open_spec_trades']} trades)"
             + ("  ⚠️ over cap" if sleeve["exceeded"] else "")]
    for p in positions:
        flag = {"STOP_HIT": " 🔴STOP", "TP1_HIT": " 🟢TP1", "TP2_HIT": " 🟢TP2"}.get(p["signal"], "")
        lines.append(f"   • {p['ticker']} {p['pnl_pct']:+.0f}% @ {p['price']:g} "
                     f"(stop {p['stop']:g} / tp1 {p['tp1']:g} / tp2 {p['tp2']:g}){flag}")
    return "\n".join(lines)
