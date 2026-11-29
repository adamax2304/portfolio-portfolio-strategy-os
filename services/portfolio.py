"""Portfolio math (ТЗ §19 steps 7): market value, PnL, sector weights.

Pure Python (no pandas) so it stays trivially testable. `quotes` maps
TICKER -> object/dict with a `.price` (or ["price"]). Positions without a price
are still listed (unpriced) but excluded from weight denominators.

CORE target completion uses CORE NAV only. Opportunity and Speculative sleeves
remain visible in total portfolio risk, but cannot alter CORE DCA needs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

SPEC_MODE = "speculative"
BAND_DEFAULT = 1.0  # +/- % tolerance before a sector is flagged under/overweight


def _price_of(quote: Any) -> float | None:
    if quote is None:
        return None
    if isinstance(quote, dict):
        return quote.get("price")
    return getattr(quote, "price", None)


@dataclass
class Position:
    ticker: str
    sector: str | None
    mode: str
    quantity: float
    avg_price: float
    price: float | None = None
    market_value: float | None = None
    cost_basis: float = 0.0
    unrealized_pnl: float | None = None
    unrealized_pnl_pct: float | None = None
    priced: bool = False

    @property
    def is_speculative(self) -> bool:
        return self.mode == SPEC_MODE


@dataclass
class SectorWeight:
    sector: str
    target_pct: float
    actual_pct: float
    market_value: float
    delta: float          # actual - target
    status: str           # underweight / overweight / on_target / missing


@dataclass
class PortfolioState:
    positions: list[Position]
    sector_weights: list[SectorWeight]
    long_term_book_value: float
    speculative_value: float
    total_cost_core: float
    total_pnl_core: float
    total_pnl_pct_core: float
    unpriced: list[str] = field(default_factory=list)
    core_nav: float = 0.0
    opportunity_value: float = 0.0
    total_portfolio_value: float = 0.0

    def sector_map(self) -> dict[str, SectorWeight]:
        return {sw.sector: sw for sw in self.sector_weights}


def build_positions(holdings: Iterable[dict], quotes: dict[str, Any]) -> list[Position]:
    positions: list[Position] = []
    for h in holdings:
        qty = float(h.get("quantity") or 0.0)
        if qty <= 0:
            continue
        avg = float(h.get("avg_price") or 0.0)
        price = _price_of(quotes.get(str(h["ticker"]).upper()))
        pos = Position(
            ticker=str(h["ticker"]).upper(),
            sector=h.get("sector"),
            mode=h.get("mode") or "core",
            quantity=qty,
            avg_price=avg,
            price=price,
            cost_basis=qty * avg,
        )
        if price is not None:
            pos.priced = True
            pos.market_value = qty * price
            pos.unrealized_pnl = pos.market_value - pos.cost_basis
            pos.unrealized_pnl_pct = (
                (price / avg - 1.0) * 100.0 if avg > 0 else None
            )
        positions.append(pos)
    return positions


def compute_sector_weights(
    positions: list[Position],
    targets: dict[str, float],
    band: float = BAND_DEFAULT,
    cash_balance: float = 0.0,
) -> tuple[list[SectorWeight], float]:
    """Weights of priced CORE positions vs targets. Returns (weights, CORE NAV).

    `cash_balance` (target_allocations.cash_gold_reserve, §5) is folded into
    both book_value and the cash_gold_reserve sector's market_value — without
    it that sector always reads 0/"missing" even when real cash is on hand.
    """
    # CORE allocation targets must use CORE NAV. Opportunity winners or losses
    # are a separate sleeve and must not silently alter CORE DCA requirements.
    core_positions = [p for p in positions if p.mode == "core" and p.priced]
    book_value = sum(p.market_value or 0.0 for p in core_positions) + cash_balance

    by_sector: dict[str, float] = {}
    for p in core_positions:
        by_sector[p.sector or "unassigned"] = by_sector.get(p.sector or "unassigned", 0.0) + (p.market_value or 0.0)
    by_sector["cash_gold_reserve"] = by_sector.get("cash_gold_reserve", 0.0) + cash_balance

    sectors = list(dict.fromkeys(list(targets.keys()) + list(by_sector.keys())))
    weights: list[SectorWeight] = []
    for sec in sectors:
        mv = by_sector.get(sec, 0.0)
        actual = (mv / book_value * 100.0) if book_value > 0 else 0.0
        target = float(targets.get(sec, 0.0))
        delta = actual - target
        if mv == 0 and target > 0:
            status = "missing"
        elif delta < -band:
            status = "underweight"
        elif delta > band:
            status = "overweight"
        else:
            status = "on_target"
        weights.append(
            SectorWeight(
                sector=sec,
                target_pct=round(target, 2),
                actual_pct=round(actual, 2),
                market_value=round(mv, 2),
                delta=round(delta, 2),
                status=status,
            )
        )
    # sort by biggest underweight first (most actionable), then by target size
    weights.sort(key=lambda w: (w.delta, -w.target_pct))
    return weights, book_value


def build_state(
    holdings: Iterable[dict],
    quotes: dict[str, Any],
    targets: dict[str, float],
    band: float = BAND_DEFAULT,
    cash_balance: float = 0.0,
) -> PortfolioState:
    positions = build_positions(holdings, quotes)
    sector_weights, book_value = compute_sector_weights(positions, targets, band, cash_balance)

    core = [p for p in positions if p.mode == "core"]
    opportunity = [p for p in positions if p.mode == "opportunity"]
    spec = [p for p in positions if p.is_speculative]

    total_cost_core = sum(p.cost_basis for p in core)
    priced_core = [p for p in core if p.priced]
    total_pnl_core = sum((p.unrealized_pnl or 0.0) for p in priced_core)
    total_pnl_pct_core = (
        (total_pnl_core / total_cost_core * 100.0) if total_cost_core > 0 else 0.0
    )
    spec_value = sum((p.market_value or 0.0) for p in spec if p.priced)
    opportunity_value = sum((p.market_value or 0.0) for p in opportunity if p.priced)
    long_term_value = book_value + opportunity_value
    unpriced = [p.ticker for p in positions if not p.priced]

    return PortfolioState(
        positions=positions,
        sector_weights=sector_weights,
        long_term_book_value=round(long_term_value, 2),
        speculative_value=round(spec_value, 2),
        total_cost_core=round(total_cost_core, 2),
        total_pnl_core=round(total_pnl_core, 2),
        total_pnl_pct_core=round(total_pnl_pct_core, 2),
        unpriced=unpriced,
        core_nav=round(book_value, 2),
        opportunity_value=round(opportunity_value, 2),
        total_portfolio_value=round(long_term_value + spec_value, 2),
    )
