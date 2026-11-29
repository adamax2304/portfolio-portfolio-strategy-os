"""Deterministic portfolio-manager experience for CORE accumulation.

The existing pacing engine decides how much capital a sector is due.  This
module decides how much of that tranche is sensible *now*, keeps the deferred
remainder visible, and prepares compact product copy for Telegram.  It never
places orders and has no effect on Opportunity or Speculative lanes.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from typing import Any

from services import core_ai_cycle, core_capital_safety, core_strategy, db


SECTOR_PRESENTATION: dict[str, dict[str, Any]] = {
    "healthcare_medtech_pharma": {
        "label": "Healthcare",
        "emoji": "\U0001fa7a",
        "cluster": "Healthcare",
        "thesis": ["Durable medical demand", "Scientific innovation", "Defensive cash flows"],
        "preferred_upgrade": "TMO",
    },
    "energy_nuclear_grid_datacenters": {
        "label": "Energy, Nuclear & Grid",
        "emoji": "\u26a1",
        "cluster": "AI Physical Infrastructure",
        "thesis": ["Power scarcity and electrification", "Grid and nuclear investment", "Dual-use infrastructure beyond AI datacenters"],
        "preferred_upgrade": "GEV",
    },
    "defense_aerospace": {
        "label": "Defense & Aerospace",
        "emoji": "\U0001f6e1\ufe0f",
        "cluster": "Defense",
        "thesis": ["Long-cycle government demand", "Aerospace replacement cycle", "National-security spending"],
        "preferred_upgrade": "LMT",
    },
    "ai_semiconductors": {
        "label": "AI Compute, Semis & Packaging",
        "emoji": "\U0001f9e0",
        "cluster": "AI Compute",
        "thesis": ["Compute and packaging remain bottlenecks", "Own the supply chain through an ETF", "Limit correlated single-stock overlap"],
        "preferred_upgrade": "ASML",
    },
    "cybersecurity": {
        "label": "Cybersecurity",
        "emoji": "\U0001f510",
        "cluster": "Cybersecurity",
        "thesis": ["Security spend is mandatory", "Attack surface grows with AI", "Recurring software demand"],
        "preferred_upgrade": "PANW",
    },
    "critical_minerals_copper_uranium": {
        "label": "Critical Minerals & Materials",
        "emoji": "\U0001faa8",
        "cluster": "Mining & Materials",
        "thesis": ["Copper for grids and datacenters", "Aluminium, uranium and rare-earth inputs", "Diversifies away from software"],
        "preferred_upgrade": "RIO",
    },
    "robotics_physical_automation": {
        "label": "Robotics, Automation & Industrial AI",
        "emoji": "\U0001f916",
        "cluster": "Automation",
        "thesis": ["Physical productivity gains", "ETF-first while leaders emerge", "Machine vision and precision motion remain watch themes"],
        "preferred_upgrade": None,
    },
    "emerging_markets": {
        "label": "Emerging Markets",
        "emoji": "\U0001f30d",
        "cluster": "Emerging Markets",
        "thesis": ["Geographic diversification", "Broad EM is the anchor", "China remains a bounded satellite"],
        "preferred_upgrade": "INFY",
    },
    "financials_banks": {
        "label": "Financials (Legacy / No Add)",
        "emoji": "\U0001f3e6",
        "cluster": "Financials",
        "thesis": ["Cash-flow diversification", "Benefits from healthy credit creation", "Low AI-capex overlap"],
        "preferred_upgrade": "JPM",
    },
    "broad_index": {
        "label": "Broad Index (Legacy / No Add)",
        "emoji": "\U0001f4ca",
        "cluster": "Broad Market",
        "thesis": ["Portfolio anchor", "Broad earnings exposure", "Diversification insurance"],
        "preferred_upgrade": None,
    },
    "cash_gold_reserve": {
        "label": "Cash & Gold Reserve",
        "emoji": "\U0001f6e1\ufe0f",
        "cluster": "Liquidity & Gold",
        "thesis": ["Preserve dry powder", "Short-duration liquidity", "Gold shock hedge"],
        "preferred_upgrade": None,
    },
    "ai_productivity_tier_c": {
        "label": "AI Productivity / Digital Platforms",
        "emoji": "\U0001f9e0",
        "cluster": "AI Productivity Tier C",
        "thesis": ["Cheaper inference and workflow automation", "Proprietary data and distribution", "Lower dependence on the AI-capex buildout"],
        "preferred_upgrade": "TRI",
    },
    "technology_users_outside_software": {
        "label": "Technology Users Outside Software",
        "emoji": "\U0001f3ed",
        "cluster": "AI Productivity Tier C",
        "thesis": ["Measurable automation economics", "Traditional-industry productivity", "Discovery-first and evidence-gated"],
        "preferred_upgrade": None,
    },
}


# These are representative holdings/exposures, not live weights.  That keeps
# the daily message useful without presenting stale percentages as current.
ETF_CONTEXT: dict[str, dict[str, list[str]]] = {
    "XLV": {"holdings": ["LLY", "JNJ", "ABBV"], "exposures": ["Pharma", "Medtech", "Managed care"]},
    "VHT": {"holdings": ["LLY", "UNH", "JNJ"], "exposures": ["Broad US healthcare", "Biotech", "Medtech"]},
    "GRID": {"holdings": ["ABB", "Schneider", "Eaton"], "exposures": ["Grid equipment", "Electrification", "Utilities"]},
    "URA": {"holdings": ["Cameco", "NexGen", "Kazatomprom"], "exposures": ["Uranium miners", "Nuclear fuel", "Nuclear equipment"]},
    "PAVE": {"holdings": ["Eaton", "Trane", "Sempra"], "exposures": ["US infrastructure", "Grid", "Industrial equipment"]},
    "ITA": {"holdings": ["RTX", "Boeing", "Lockheed Martin"], "exposures": ["Defense", "Aerospace", "Systems"]},
    "XAR": {"holdings": ["Rocket Lab", "AeroVironment", "L3Harris"], "exposures": ["Equal-weight defense", "Aerospace", "Space"]},
    "SOXQ": {"holdings": ["NVIDIA", "Broadcom", "AMD"], "exposures": ["Chip design", "Foundries", "Equipment"]},
    "SMH": {"holdings": ["NVIDIA", "TSMC", "Broadcom"], "exposures": ["AI accelerators", "Foundries", "Equipment"]},
    "CIBR": {"holdings": ["Broadcom", "Cisco", "Palo Alto"], "exposures": ["Network security", "Cloud security", "Identity"]},
    "COPX": {"holdings": ["Freeport-McMoRan", "BHP", "Southern Copper"], "exposures": ["Copper miners", "Diversified mining", "Smelting"]},
    "PICK": {"holdings": ["BHP", "Rio Tinto", "Freeport-McMoRan"], "exposures": ["Copper", "Iron ore", "Diversified metals"]},
    "BOTZ": {"holdings": ["NVIDIA", "ABB", "Intuitive Surgical"], "exposures": ["Industrial automation", "Robotics", "Machine vision"]},
    "ROBO": {"holdings": ["Industrial automation", "Sensors", "Robotics"], "exposures": ["Automation", "Logistics", "Healthcare robotics"]},
    "EEM": {"holdings": ["TSMC", "Tencent", "Samsung"], "exposures": ["Asia", "Technology", "Financials"]},
    "VWO": {"holdings": ["TSMC", "Tencent", "Alibaba"], "exposures": ["Broad emerging markets", "Asia", "Financials"]},
    "XLF": {"holdings": ["Berkshire Hathaway", "JPMorgan", "Visa"], "exposures": ["Banks", "Insurance", "Payments"]},
    "KBE": {"holdings": ["US banks", "Regional banks", "Capital markets"], "exposures": ["Equal-weight banks", "Credit", "Rates"]},
    "VOO": {"holdings": ["NVIDIA", "Microsoft", "Apple"], "exposures": ["US large cap", "All major sectors", "Broad earnings"]},
    "IVV": {"holdings": ["NVIDIA", "Microsoft", "Apple"], "exposures": ["US large cap", "All major sectors", "Broad earnings"]},
    "SGOV": {"holdings": ["0-3 month US Treasury bills"], "exposures": ["Cash reserve", "Short duration", "Treasury bills"]},
    "GLDM": {"holdings": ["Physical gold bullion"], "exposures": ["Gold", "Crisis hedge", "Inflation hedge"]},
    "GLD": {"holdings": ["Physical gold bullion"], "exposures": ["Gold", "Crisis hedge", "Inflation hedge"]},
    "BIL": {"holdings": ["1-3 month US Treasury bills"], "exposures": ["Cash reserve", "Short duration", "Treasury bills"]},
    "IAU": {"holdings": ["Physical gold bullion"], "exposures": ["Gold", "Crisis hedge", "Inflation hedge"]},
}


# Reference metadata is deliberately slow-moving. Holdings are illustrative,
# never presented as live weights, and missing facts remain unavailable.
ETF_METADATA: dict[str, dict[str, Any]] = {
    "PAVE": {"name": "Global X U.S. Infrastructure Development ETF", "issuer_url": "https://www.globalxetfs.com/", "expense_ratio": None, "top_holdings": ["ETN", "URI", "PWR"], "top10_concentration": None, "role": "Infrastructure, grid and industrial-equipment anchor", "updated_at": "2026-08-10"},
    "URA": {"name": "Global X Uranium ETF", "issuer_url": "https://www.globalxetfs.com/", "expense_ratio": None, "top_holdings": ["CCJ", "Kazatomprom", "NXE"], "top10_concentration": None, "role": "Nuclear-fuel and uranium supply-chain anchor", "updated_at": "2026-08-10"},
    "PICK": {"name": "iShares MSCI Global Metals & Mining Producers ETF", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["BHP", "RIO", "FCX"], "top10_concentration": None, "role": "Diversified global mining anchor", "updated_at": "2026-08-04"},
    "COPX": {"name": "Global X Copper Miners ETF", "issuer_url": "https://www.globalxetfs.com/", "expense_ratio": None, "top_holdings": ["FCX", "BHP", "SCCO"], "top10_concentration": None, "role": "Focused copper-miner exposure", "updated_at": "2026-08-04"},
    "SOXQ": {"name": "Invesco PHLX Semiconductor ETF", "issuer_url": "https://www.invesco.com/", "expense_ratio": None, "top_holdings": ["NVDA", "AVGO", "AMD"], "top10_concentration": None, "role": "Default semiconductor anchor", "updated_at": "2026-08-04"},
    "GRID": {"name": "First Trust NASDAQ Clean Edge Smart Grid Infrastructure Index Fund", "issuer_url": "https://www.ftportfolios.com/", "expense_ratio": None, "top_holdings": ["ETN", "ABB", "PWR"], "top10_concentration": None, "role": "Grid and electrification anchor", "updated_at": "2026-08-04"},
    "BOTZ": {"name": "Global X Robotics & Artificial Intelligence ETF", "issuer_url": "https://www.globalxetfs.com/", "expense_ratio": None, "top_holdings": ["NVDA", "ABB", "ISRG"], "top10_concentration": None, "role": "ETF-first robotics and industrial-automation anchor", "updated_at": "2026-08-10"},
    "XLV": {"name": "Health Care Select Sector SPDR Fund", "issuer_url": "https://www.ssga.com/", "expense_ratio": None, "top_holdings": ["LLY", "JNJ", "ABBV"], "top10_concentration": None, "role": "Diversified US healthcare anchor", "updated_at": "2026-08-04"},
    "CIBR": {"name": "First Trust NASDAQ Cybersecurity ETF", "issuer_url": "https://www.ftportfolios.com/", "expense_ratio": None, "top_holdings": ["CRWD", "PANW", "AVGO"], "top10_concentration": None, "role": "Diversified cybersecurity anchor", "updated_at": "2026-08-04"},
    "ITA": {"name": "iShares U.S. Aerospace & Defense ETF", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["GE", "RTX", "BA"], "top10_concentration": None, "role": "US defense and aerospace anchor", "updated_at": "2026-08-04"},
    "VWO": {"name": "Vanguard FTSE Emerging Markets ETF", "issuer_url": "https://investor.vanguard.com/", "expense_ratio": None, "top_holdings": ["TSM", "Tencent", "Alibaba"], "top10_concentration": None, "role": "Broad emerging-markets anchor", "updated_at": "2026-08-04"},
    "EEM": {"name": "iShares MSCI Emerging Markets ETF", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["TSM", "Tencent", "Samsung"], "top10_concentration": None, "role": "Broad emerging-markets anchor", "updated_at": "2026-08-10"},
    "XLF": {"name": "Financial Select Sector SPDR Fund", "issuer_url": "https://www.ssga.com/", "expense_ratio": None, "top_holdings": ["BRK.B", "JPM", "V"], "top10_concentration": None, "role": "Diversified financial-sector anchor", "updated_at": "2026-08-10"},
    "VOO": {"name": "Vanguard S&P 500 ETF", "issuer_url": "https://investor.vanguard.com/", "expense_ratio": None, "top_holdings": ["NVDA", "MSFT", "AAPL"], "top10_concentration": None, "role": "Broad-market anchor", "updated_at": "2026-08-10"},
    "IVV": {"name": "iShares Core S&P 500 ETF", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["NVDA", "MSFT", "AAPL"], "top10_concentration": None, "role": "Broad-market anchor", "updated_at": "2026-08-04"},
    "SGOV": {"name": "iShares 0-3 Month Treasury Bond ETF", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["US Treasury bills"], "top10_concentration": None, "role": "Short-duration cash-reserve anchor", "updated_at": "2026-08-10"},
    "GLDM": {"name": "SPDR Gold MiniShares Trust", "issuer_url": "https://www.ssga.com/", "expense_ratio": None, "top_holdings": ["Physical gold bullion"], "top10_concentration": None, "role": "Gold-reserve anchor", "updated_at": "2026-08-10"},
    "GLD": {"name": "SPDR Gold Shares", "issuer_url": "https://www.ssga.com/", "expense_ratio": None, "top_holdings": ["Physical gold bullion"], "top10_concentration": None, "role": "Approved legacy gold-reserve alternative", "updated_at": "2026-09-24"},
    "BIL": {"name": "SPDR Bloomberg 1-3 Month T-Bill ETF", "issuer_url": "https://www.ssga.com/", "expense_ratio": None, "top_holdings": ["US Treasury bills"], "top10_concentration": None, "role": "Short-duration cash-reserve alternative", "updated_at": "2026-08-10"},
    "IAU": {"name": "iShares Gold Trust", "issuer_url": "https://www.ishares.com/", "expense_ratio": None, "top_holdings": ["Physical gold bullion"], "top10_concentration": None, "role": "Gold-reserve alternative", "updated_at": "2026-08-10"},
}


COMPANY_PROFILES: dict[str, list[str]] = {
    "MDT": ["Global medtech leader across cardiovascular, surgical and diabetes care.", "A diversified healthcare conviction candidate."],
    "ETN": ["Electrical equipment leader for grids, buildings and datacenters.", "A direct beneficiary of electrification and AI power demand."],
    "GEV": ["Power-generation and grid-infrastructure company spanning turbines, electrification and transmission.", "A conviction candidate in the power bottleneck theme."],
    "ABBNY": ["Electrification and industrial-automation leader with grid and factory exposure.", "Its themes are tracked separately while allocation is counted once."],
    "SBGSY": ["Energy-management and industrial-automation specialist with datacenter exposure.", "A valuation-sensitive grid conviction candidate."],
    "HPS-A.TO": ["Canadian manufacturer of dry-type transformers and power-quality equipment.", "A strategic transformer-bottleneck watch, not a default CORE purchase."],
    "MOD": ["Thermal-management company serving datacenter and industrial cooling markets.", "A strategic cooling watch, not a default CORE purchase."],
    "VRT": ["Provides power and cooling infrastructure for datacenters.", "Its earnings are closely linked to physical AI deployment."],
    "BWXT": ["Nuclear-components and fuel-services supplier with long-cycle government and utility customers.", "Monitoring-only nuclear supply-chain research candidate; it is not a mechanical CORE purchase."],
    "LMT": ["Major defense prime in aircraft, missiles, space and mission systems.", "Backlog and long government programs support the thesis."],
    "ASML": ["Sole scaled supplier of EUV lithography systems.", "A critical bottleneck in advanced semiconductor manufacturing."],
    "TSM": ["Largest independent advanced-node semiconductor foundry.", "Manufactures chips for many leading AI designers."],
    "AMKR": ["Semiconductor assembly and test provider with advanced-packaging exposure.", "A conviction candidate if packaging becomes the next compute bottleneck."],
    "KLAC": ["Semiconductor process-control supplier serving advanced-node manufacturing.", "Monitoring-only because the deliberately small semiconductor sleeve is already constrained."],
    "PANW": ["Large cybersecurity platform spanning network, cloud and operations.", "A potential concentrated upgrade over a diversified ETF."],
    "SPGI": ["Professional financial-data, ratings and workflow company.", "Monitoring-only Tier-C research candidate alongside, not in addition to, the existing professional-data sleeve."],
    "RIO": ["One of the world's largest diversified mining companies.", "Produces iron ore, copper, aluminium and other critical materials."],
    "BHP": ["Global diversified miner with major copper and iron-ore exposure.", "Links portfolio returns to physical infrastructure demand."],
    "FCX": ["Large listed copper producer with material operating leverage.", "A focused conviction alternative to a diversified mining ETF."],
    "UUUU": ["Uranium and rare-earth processing satellite with execution risk.", "Monitoring-only and capped at 1% of CORE until execution is proven."],
    "NEO.TO": ["Specialty-materials company exposed to permanent-magnet and rare-metal inputs.", "A strategic-materials watch inside the existing minerals allocation."],
    "CGNX": ["Machine-vision specialist for industrial inspection and automation.", "Monitoring-only while automation leadership remains unsettled."],
    "ROK": ["Industrial automation and control-systems specialist.", "Provides direct exposure to factory digitisation and productivity."],
    "INFY": ["Global IT-services company with broad enterprise exposure.", "A selective conviction position inside Emerging Markets."],
    "JPM": ["Diversified global bank across consumer, corporate and markets.", "A quality-focused upgrade within financials."],
}


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _elapsed_since(now: datetime, value: str) -> timedelta:
    """Compare persisted timestamps without mixing naive and aware values."""
    stamp = datetime.fromisoformat(value)
    if now.tzinfo is None and stamp.tzinfo is None:
        return now - stamp
    aware_now = now if now.tzinfo is not None else now.astimezone()
    aware_stamp = stamp if stamp.tzinfo is not None else stamp.replace(
        tzinfo=aware_now.tzinfo
    )
    return aware_now.astimezone(timezone.utc) - aware_stamp.astimezone(timezone.utc)


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def settings(cfg) -> dict[str, Any]:
    return core_strategy.settings(cfg).get("portfolio_manager", {}) or {}


def timing_score(
    candidate: dict[str, Any], cfg=None, global_policy: dict[str, Any] | None = None
) -> tuple[float, list[str]]:
    """Score whether now is a sensible entry, independently of sector need."""
    if candidate.get("timing_model") == "short_duration_reserve":
        freshness = str(candidate.get("data_freshness") or "UNAVAILABLE").upper()
        if candidate.get("price_ok") is False or freshness != "FRESH":
            return 0.0, ["fresh short-duration reserve price is unavailable"]
        return 65.0, [
            "short-duration reserve uses fund eligibility and freshness, not equity momentum"
        ]
    score = 50.0
    reasons: list[str] = []
    rsi = candidate.get("rsi")
    if rsi is not None:
        rsi = _number(rsi)
        if rsi < 32:
            score += 8
            reasons.append("daily RSI is oversold; thesis confirmation still matters")
        elif rsi < 45:
            score += 16
            reasons.append("daily RSI offers a constructive accumulation window")
        elif rsi <= 60:
            score += 6
            reasons.append("daily momentum is neutral")
        elif rsi <= 68:
            score -= 5
            reasons.append("daily momentum is mildly extended")
        elif rsi <= 75:
            score -= 18
            reasons.append("daily RSI is strongly extended")
        else:
            score -= 35
            reasons.append("daily RSI is severely extended")

    weekly_rsi = candidate.get("weekly_rsi")
    if weekly_rsi is not None:
        weekly_rsi = _number(weekly_rsi)
        if weekly_rsi > 72:
            score -= 8
            reasons.append("weekly momentum is extended")
        elif 38 <= weekly_rsi < 50:
            score += 5

    price = _number(candidate.get("price"))
    ma20 = _number(candidate.get("ma20"))
    ma50 = _number(candidate.get("ma50"))
    ma200 = _number(candidate.get("ma200"))
    if price > 0 and ma200 > 0:
        if price >= ma200:
            score += 7
            reasons.append("long-term trend is intact")
        else:
            score -= 8
            reasons.append("price is below the 200-day trend")
    if price > 0 and ma50 > 0:
        distance = (price / ma50 - 1.0) * 100.0
        if -5 <= distance <= 4:
            score += 8
            reasons.append("price is near the 50-day trend")
        elif distance > 12:
            score -= 18
            reasons.append("price is stretched above the 50-day trend")
        elif distance > 8:
            score -= 10
            reasons.append("price is more than 8% above the 50-day trend")
    if price > 0 and ma20 > 0:
        distance20 = (price / ma20 - 1.0) * 100.0
        if distance20 > 10:
            score -= 8
            reasons.append("price is stretched above the 20-day trend")

    drawdown = candidate.get("drawdown_pct")
    if drawdown is not None:
        drawdown = _number(drawdown)
        if -25 <= drawdown <= -8:
            score += 13
            reasons.append("drawdown improves long-term entry economics")
        elif drawdown < -25:
            score += 6
            reasons.append("deep drawdown is attractive but needs thesis confirmation")
        elif drawdown > -2:
            score -= 6
            reasons.append("price remains close to its 52-week high")

    return_20d = candidate.get("return_20d_pct")
    if return_20d is not None:
        return_20d = _number(return_20d)
        if return_20d > 15:
            score -= 10
            reasons.append("recent momentum raises chase risk")
        elif -10 <= return_20d < 0:
            score += 5

    volume_ratio = candidate.get("volume_ratio")
    if volume_ratio is not None and _number(volume_ratio) >= 1.0:
        score += 3
    valuation = str(candidate.get("valuation") or "neutral").lower()
    if valuation == "passed":
        score += 8
        reasons.append("valuation evidence supports accumulation")
    elif valuation == "failed":
        score = min(score, 20)
        reasons.append("valuation gate failed")

    atr = _number(candidate.get("atr"))
    base = _number(candidate.get("recent_base") or candidate.get("ma20"))
    atr_extension = candidate.get("atr_extension")
    if atr_extension is None and price > 0 and atr > 0 and base > 0:
        atr_extension = (price - base) / atr
    if atr_extension is not None:
        extension = _number(atr_extension)
        if extension > 2:
            score -= 18
            reasons.append("price is more than two ATR above its recent base")
        elif extension > 1.25:
            score -= 8

    event_days = candidate.get("event_days")
    event_block = bool(candidate.get("event_block"))
    if event_days is not None:
        days = int(_number(event_days, 999))
        if days <= 1:
            score = min(score, 20)
            event_block = True
        elif days <= 3:
            score = min(score, 35)
            event_block = True
        elif days <= 5:
            score = min(score, 50)
    if event_block:
        reasons.append("nearby binary event blocks an ordinary CORE entry")

    freshness = str(candidate.get("data_freshness") or "FRESH").upper()
    if candidate.get("price_ok") is False or freshness in {"STALE", "UNAVAILABLE", "CONFLICT"}:
        score = min(score, 20)
        reasons.append("fresh market data is unavailable")

    snapshot = global_policy or {}
    tactical = str(snapshot.get("tactical_regime") or snapshot.get("market_regime") or "").upper()
    if tactical in {"CORRECTION_RISK", "CRISIS_WATCH", "CRISIS"}:
        score -= {"CORRECTION_RISK": 6, "CRISIS_WATCH": 12, "CRISIS": 20}[tactical]
        reasons.append(f"tactical global regime is {tactical}")
    # OVERHEATED is structural context, not a blanket sizing cut. Technical
    # extension above already captures whether this particular asset is hot.
    confidence = core_capital_safety.timing_confidence(candidate)
    if confidence["level"] == "LOW":
        score -= 7
        reasons.append("timing confidence is LOW because important indicators are missing")
    elif confidence["level"] == "MEDIUM":
        score -= 2
    return round(_clamp(score), 1), reasons


def timing_multiplier(cfg, score: float) -> float:
    bands = settings(cfg).get("timing_bands", [
        {"min_score": 81, "multiplier": 1.25},
        {"min_score": 61, "multiplier": 1.0},
        {"min_score": 41, "multiplier": 0.65},
        {"min_score": 21, "multiplier": 0.35},
        {"min_score": 0, "multiplier": 0.0},
    ])
    for band in sorted(bands, key=lambda row: -_number(row.get("min_score"))):
        if score >= _number(band.get("min_score")):
            return round(_clamp(_number(band.get("multiplier")), 0.0, 1.4), 2)
    return 0.0


def strategic_need_score(
    candidate: dict[str, Any], plan: dict[str, Any], queued_amount_usd: float = 0.0
) -> float:
    target = max(_number(plan.get("target_pct")), 0.01)
    actual = max(_number(candidate.get("actual_pct")), 0.0)
    if actual >= target:
        return 0.0
    allocation_gap = _clamp((target - actual) / target, 0.0, 1.0)
    nominal = max(_number(plan.get("nominal_monthly_tranche_usd")), 0.01)
    path_pressure = _clamp(max(_number(plan.get("required_topup_usd")), 0.0) / nominal / 2.0, 0.0, 1.0)
    months_pressure = _clamp(_number(plan.get("months_behind")) / 6.0, 0.0, 1.0)
    tier = int(plan.get("strategic_tier") or 4)
    tier_bonus = {1: 10.0, 2: 7.0, 3: 4.0, 4: 0.0}.get(tier, 0.0)
    missing_bonus = 8.0 if actual <= 0 else 0.0
    remaining = max(_number(plan.get("required_topup_usd")), 0.0)
    queue_coverage = _clamp(queued_amount_usd / remaining, 0.0, 1.0) if remaining > 0 else 0.0
    budget = max(_number(plan.get("monthly_remaining_budget_usd"), 1.0), 0.0)
    budget_factor = 1.0 if budget > 0 else 0.0
    value = (25 + allocation_gap * 35 + path_pressure * 15
             + months_pressure * 7 + tier_bonus + missing_bonus
             - queue_coverage * 12) * budget_factor
    return round(_clamp(value), 1)


def strategic_entry_quality(
    cfg, candidate: dict[str, Any], plan: dict[str, Any],
    thesis_status: str | None = None,
) -> float:
    """Long-term instrument suitability; intentionally excludes sector need."""
    raw = _number(candidate.get("pacing_rank_score") or candidate.get("score"))
    idea = _clamp(raw if raw > 10 else raw * 10)
    role = str(candidate.get("core_policy_role") or core_strategy.asset_role(
        cfg, str(candidate.get("ticker") or ""), candidate.get("sector"),
        candidate.get("asset_kind"),
    ))
    score = idea * 0.65
    score += {
        core_strategy.CORE_DEFAULT: 22,
        core_strategy.DEFAULT_ALTERNATIVE: 16,
        core_strategy.CONVICTION_UPGRADE: 12,
        core_strategy.STRATEGIC_SATELLITE: 8,
    }.get(role, 0)
    score -= min(max(_number(candidate.get("core_overlap_penalty")), 0.0) * 3, 25)
    valuation = str(candidate.get("valuation") or "neutral").lower()
    if valuation == "passed":
        score += 8
    elif valuation == "failed":
        score = min(score, 45)
    if str(thesis_status or candidate.get("thesis_status") or "").upper() in {"RISK", "BROKEN"}:
        score = min(score, 30)
    ticker = str(candidate.get("ticker") or "").upper()
    if str(candidate.get("asset_kind") or "").lower() == "etf" and ticker in ETF_METADATA:
        score += 5
    return round(_clamp(score), 1)


def diversification(candidate: dict[str, Any], plan: dict[str, Any], guardrail: Any = None) -> dict[str, Any]:
    target = max(_number(plan.get("target_pct")), 0.01)
    actual = max(_number(candidate.get("actual_pct")), 0.0)
    gap_ratio = _clamp((target - actual) / target, 0.0, 1.0)
    score = 55 + gap_ratio * 30
    role = str(candidate.get("core_policy_role") or "")
    if role in {core_strategy.CORE_DEFAULT, core_strategy.DEFAULT_ALTERNATIVE}:
        score += 7
    overlap = max(_number(candidate.get("core_overlap_penalty")), 0.0)
    score -= overlap * 3
    # Do not use a broad sector bucket as a substitute for economic AI-capex
    # sensitivity.  The penalty applies only to a high-sensitivity candidate
    # when the sensitivity-weighted overlay itself calls for review.
    overlay = candidate.get("ai_cycle_overlay") or {}
    sensitivity = _number(candidate.get("ai_capex_sensitivity"))
    if sensitivity >= 60 and str(overlay.get("status") or "") == "HARD_REVIEW":
        score -= 15
    elif sensitivity >= 60 and str(overlay.get("status") or "") == "SOFT_REVIEW":
        score -= 8
    score = round(_clamp(score), 1)
    if actual >= target:
        score = min(score, 25)
    if score >= 75:
        level, stars = "HIGH", 5
        reason = "Fills an underweight sleeve and improves portfolio balance"
    elif score >= 55:
        level, stars = "MEDIUM", 4
        reason = "Improves sector balance with some correlation overlap"
    elif score >= 35:
        level, stars = "LOW", 2
        reason = "Adds concentration or duplicates an existing exposure"
    else:
        level, stars = "NEGATIVE", 1
        reason = "Would worsen an overweight or highly duplicated exposure"
    return {
        "score": score,
        "level": level,
        "stars": stars,
        "reason": reason,
        "cluster_impact": "Positive" if score >= 75 else "Neutral" if score >= 50 else "Negative",
    }


def _band_multiplier(value: float, bands: list[dict[str, Any]], maximum: float = 1.4) -> float:
    for band in sorted(bands, key=lambda row: -_number(row.get("min_score"))):
        if value >= _number(band.get("min_score")):
            return round(_clamp(_number(band.get("multiplier")), 0.0, maximum), 3)
    return 0.0


def need_multiplier(cfg, score: float) -> float:
    return _band_multiplier(score, settings(cfg).get("need_bands", [
        {"min_score": 85, "multiplier": 1.1},
        {"min_score": 65, "multiplier": 1.0},
        {"min_score": 40, "multiplier": 0.75},
        {"min_score": 1, "multiplier": 0.5},
        {"min_score": 0, "multiplier": 0.0},
    ]))


def diversification_multiplier(cfg, level: str) -> float:
    configured = settings(cfg).get("diversification_multipliers", {}) or {}
    defaults = {"HIGH": 1.1, "MEDIUM": 1.0, "LOW": 0.8, "NEGATIVE": 0.0}
    return round(_clamp(_number(configured.get(level), defaults.get(level, 0.0)), 0, 1.2), 3)


def consistency_errors(context: dict[str, Any]) -> list[str]:
    """Block contradictory portfolio advice before persistence or Telegram."""
    errors: list[str] = []
    recommended = _number(context.get("executed_tranche_usd"))
    queued = _number(context.get("queued_tranche_usd"))
    planned = _number(context.get("planned_tranche_usd"))
    if recommended < 0 or queued < 0:
        errors.append("negative recommendation or queue amount")
    if recommended + queued > planned + 0.011:
        errors.append("recommended plus queued exceeds planned tranche")
    monthly_remaining = context.get("monthly_remaining_budget_usd")
    if monthly_remaining is not None and recommended > _number(monthly_remaining) + 0.011:
        errors.append("recommendation exceeds monthly remaining budget")
    if _number(context.get("strategic_need_score")) <= 0 and recommended > 0:
        errors.append("sector is at or above target")
    if str(context.get("diversification", {}).get("level")) == "NEGATIVE" and recommended > 0:
        errors.append("negative diversification impact")
    if (context.get("timing_model") != "short_duration_reserve"
            and _number(context.get("rsi")) > 75
            and recommended >= planned - 0.011 and planned > 0):
        errors.append("full tranche forbidden while RSI is above 75")
    if _number(context.get("global_multiplier"), 1.0) <= 0 and recommended > 0:
        errors.append("global policy multiplier is zero")
    if context.get("event_block") and recommended > 0:
        errors.append("nearby binary event blocks entry")
    thesis = core_capital_safety.canonical_thesis_status(context.get("thesis_status"))
    role = str(context.get("asset_role") or "")
    if thesis == "BROKEN" and recommended > 0:
        errors.append("BROKEN thesis cannot create a CORE BUY")
    if (thesis == "UNKNOWN" and role in {
            core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}
            and recommended > 0):
        errors.append("UNKNOWN critical thesis cannot create a conviction BUY")
    deterministic_max = context.get("deterministic_max_amount_usd")
    if deterministic_max is not None and recommended > _number(deterministic_max) + 0.011:
        errors.append("recommendation exceeds deterministic capital-safety maximum")
    projected = context.get("projected_exposure") or {}
    if (recommended > 0
            and not context.get("starter_position_constraint")
            and _number(projected.get("sector_weight_after_pct"))
            > _number(context.get("target_allocation_pct")) + 0.011):
        errors.append("projected sector cap exceeded")
    for key in ("projected_position_cap_exceeded", "projected_cluster_cap_exceeded",
                "projected_conviction_cap_exceeded"):
        if recommended > 0 and context.get(key):
            errors.append(key.replace("_", " "))
    freshness = str(context.get("data_freshness") or "FRESH").upper()
    if freshness in {"STALE", "UNAVAILABLE", "CONFLICT"} and recommended > 0:
        errors.append("critical price data is not fresh")
    reserve = context.get("cash_reserve") or {}
    if not bool(reserve.get("capital_permitted", True)) and recommended > 0:
        errors.append("cash reserve must be synchronized and compliant before new CORE capital")
    return errors


def level_quality(candidate: dict[str, Any]) -> float:
    score = 45.0
    if _number(candidate.get("price")) > 0:
        score += 20
    for key, points in (("ma20", 10), ("ma50", 10), ("ma200", 5)):
        if _number(candidate.get(key)) > 0:
            score += points
    if candidate.get("rsi") is not None and candidate.get("drawdown_pct") is not None:
        score += 5
    return round(_clamp(score), 1)


def build_context(
    cfg, candidate: dict[str, Any], plan: dict[str, Any], guardrail: Any = None,
    *, queued_amount_usd: float = 0.0,
    global_policy: dict[str, Any] | None = None,
    thesis_status: str | None = None,
    apply_global_sizing: bool = True,
) -> dict[str, Any]:
    sector = str(candidate.get("sector") or plan.get("sector") or "")
    ticker = str(candidate.get("ticker") or plan.get("ticker") or "").upper()
    presentation = deepcopy(SECTOR_PRESENTATION.get(sector, {
        "label": sector.replace("_", " ").title(), "emoji": "\U0001f4bc",
        "cluster": sector.replace("_", " ").title(), "thesis": [],
        "preferred_upgrade": None,
    }))
    role = str(candidate.get("core_policy_role") or core_strategy.asset_role(
        cfg, ticker, sector, candidate.get("asset_kind")
    ))
    if core_strategy.suballocation_group(cfg, sector, ticker) == "cash_short_duration":
        candidate["timing_model"] = "short_duration_reserve"
    assessment = dict(candidate.get("thesis_assessment") or {})
    canonical_thesis = core_capital_safety.canonical_thesis_status(
        thesis_status or assessment.get("status") or candidate.get("thesis_status")
    )
    thesis_policy = core_capital_safety.thesis_gate(canonical_thesis, role, cfg)
    need = strategic_need_score(candidate, plan, queued_amount_usd)
    timing, timing_reasons = timing_score(candidate, cfg, global_policy)
    timing_factor = timing_multiplier(cfg, timing)
    div = diversification(candidate, plan, guardrail)
    raw_idea = _number(candidate.get("pacing_rank_score") or candidate.get("score"))
    # Digest scores use a compact feature-point scale while trade pacing
    # passes the already-normalised 0-100 CORE score.
    idea = round(_clamp(raw_idea if raw_idea > 10 else raw_idea * 10), 1)
    strategic_entry = strategic_entry_quality(cfg, candidate, plan, thesis_status)
    levels = level_quality(candidate)
    post_activation = round(_clamp(idea * 0.4 + strategic_entry * 0.4 + levels * 0.2), 1)
    planned = max(_number(plan.get("cycle_tranche_usd")), 0.0)
    need_factor = need_multiplier(cfg, need)
    div_factor = diversification_multiplier(cfg, div["level"])
    cycle_overlay = dict(candidate.get("ai_cycle_overlay") or plan.get("ai_cycle_overlay") or {})
    candidate_ai_cycle = dict(candidate.get("candidate_ai_cycle") or {})
    candidate_sensitivity = _number(
        candidate.get("ai_capex_sensitivity"),
        _number(candidate_ai_cycle.get("ai_capex_sensitivity")),
    )
    ai_priority = dict(candidate.get("ai_cycle_new_capital_priority") or
                       core_ai_cycle.new_capital_priority(
                           cfg, sector, cycle_overlay,
                           actual_pct=_number(candidate.get("actual_pct")),
                           target_pct=_number(plan.get("target_pct")),
                       ))
    ai_priority_factor = _number(ai_priority.get("multiplier"), 1.0)
    caps = core_capital_safety.projected_caps(cfg, candidate, plan, guardrail)
    raw_recommended = planned * need_factor * timing_factor * div_factor * ai_priority_factor
    monthly_remaining = _number(
        plan.get("monthly_remaining_budget_usd"),
        _number(plan.get("remaining_core_budget_usd"), planned),
    )
    sector_gap = max(_number(plan.get("required_topup_usd"), planned), 0.0)
    thesis_cap = planned * _number(thesis_policy.get("multiplier"), 0.0)
    recommended_cap = min(
        planned, thesis_cap, monthly_remaining, sector_gap, caps.max_safe_amount_usd
    )
    local_recommended = round(min(raw_recommended, recommended_cap), 2)
    envelope = core_capital_safety.global_risk_envelope(local_recommended, global_policy, cfg)
    sizing_global_factor = envelope["multiplier"] if apply_global_sizing else 1.0
    timing_adjusted = (
        min(local_recommended, envelope["maximum_amount_usd"])
        if apply_global_sizing else local_recommended
    )
    timing_adjusted = round(timing_adjusted, 2)
    manager_cfg = settings(cfg)
    minimum = max(_number(manager_cfg.get("minimum_executed_tranche_usd"), 5.0), 0.0)
    if manager_cfg.get("fractional_orders_supported", False):
        minimum = min(minimum, max(_number(manager_cfg.get("minimum_fractional_order_usd"), 1.0), 0.0))
    recommended = timing_adjusted if timing_adjusted + 0.001 >= minimum else 0.0
    cash_reserve = dict(candidate.get("cash_reserve") or {
        "status": "NOT_CONFIGURED", "capital_permitted": True,
        "reason": "cash reserve was not evaluated for this legacy context",
    })
    if need <= 0:
        recommended = 0.0
        decision = "NO_ADD"
    elif not thesis_policy["allowed"]:
        recommended = 0.0
        decision = thesis_policy["decision"]
    elif candidate.get("event_block"):
        recommended = 0.0
        decision = "WAIT"
    elif candidate.get("price_ok") is False or str(candidate.get("data_freshness") or "FRESH").upper() in {
            "STALE", "UNAVAILABLE", "CONFLICT"}:
        recommended = 0.0
        decision = "SAFETY_REVIEW"
    elif not bool(cash_reserve.get("capital_permitted")):
        recommended = 0.0
        decision = "CASH_RESERVE_REVIEW"
    else:
        decision = "PARTIAL_BUY" if 0 < recommended < planned else "BUY_TODAY" if recommended > 0 else "WAIT"
    queued = round(max(planned - recommended, 0.0), 2)
    required = max(_number(plan.get("required_topup_usd")), 0.0)
    final_target = max(_number(plan.get("final_target_value_usd")), 0.0)
    current_sector = max(_number(plan.get("current_market_value_usd")), 0.0)
    current_ticker = max(_number(candidate.get("core_ticker_market_value")), 0.0)
    book = max(_number(candidate.get("core_book_market_value")), 0.0)
    after_pct = ((current_sector + recommended) / (book + recommended) * 100.0) if book + recommended > 0 else 0.0
    sector_policy = core_strategy.sector_policy(cfg, sector)
    default_etfs = [str(value).upper() for value in sector_policy.get("core_default", [])]
    attribution = core_strategy.theme_attribution(cfg, ticker, sector)
    replacement_pct = max(_number(settings(cfg).get("conviction_replacement_max_pct"), 30.0), 0.0)
    asset_target = final_target * replacement_pct / 100.0 if role == core_strategy.CONVICTION_UPGRADE else final_target
    completion = min(current_ticker / asset_target * 100.0, 999.0) if asset_target > 0 else 0.0
    decision_reasons = [
        "Strategic need is high" if need >= 70 else "Strategic need is moderate",
        "Timing supports a full tranche" if timing_factor >= 0.95 else "Timing keeps part of the tranche queued",
        f"Diversification is {div['level'].lower()}",
        str(ai_priority.get("reason") or "AI-cycle priority unchanged"),
    ]
    if decision == "WAIT":
        decision_reasons[1] = "Current timing is not strong enough for the minimum tranche"
    elif decision == "CASH_RESERVE_REVIEW":
        decision_reasons[1] = str(cash_reserve.get("reason") or "cash reserve requires review")
    projected = core_capital_safety.projected_state(candidate, plan, recommended, guardrail)
    timing_quality = core_capital_safety.timing_confidence(candidate)
    context = {
        "version": "capital-safety-3.1",
        "sector": sector,
        "sector_label": presentation["label"],
        "sector_emoji": presentation["emoji"],
        "sector_tier": int(plan.get("strategic_tier") or 4),
        "sector_thesis": list(presentation.get("thesis") or [])[:3],
        "ticker": ticker,
        "asset_kind": str(candidate.get("asset_kind") or "stock"),
        "asset_role": role,
        "thesis_status": canonical_thesis,
        "thesis_reason": assessment.get("reason") or thesis_policy["reason"],
        "thesis_source": assessment.get("source") or "candidate",
        "thesis_freshness": assessment.get("freshness") or "UNKNOWN",
        "thesis_multiplier": thesis_policy["multiplier"],
        "default_etfs": default_etfs,
        "strategic_need_score": need,
        "idea_quality_score": idea,
        "strategic_entry_quality_score": strategic_entry,
        "current_entry_timing_score": timing,
        "level_quality_score": levels,
        "post_activation_potential_score": post_activation,
        "need_multiplier": need_factor,
        "timing_multiplier": timing_factor,
        "diversification_multiplier": div_factor,
        "ai_cycle_priority_multiplier": ai_priority_factor,
        "ai_cycle_priority_action": ai_priority.get("action"),
        "ai_cycle_priority_reason": ai_priority.get("reason"),
        "ai_cycle_overlay": cycle_overlay,
        "candidate_ai_cycle": candidate_ai_cycle,
        "candidate_ai_capex_sensitivity": round(candidate_sensitivity, 1),
        "tier_c_role": core_strategy.candidate_role(cfg, ticker, sector),
        "tier_c_research_overlay": core_strategy.research_overlay(cfg, ticker, sector),
        "timing_reasons": timing_reasons,
        "timing_confidence": timing_quality,
        "timing_model": candidate.get("timing_model") or "equity_multi_factor",
        "planned_tranche_usd": round(planned, 2),
        "timing_adjusted_tranche_usd": timing_adjusted,
        "executed_tranche_usd": round(recommended, 2),
        "queued_tranche_usd": queued,
        "required_remaining_usd": round(required, 2),
        "remaining_after_recommendation_usd": round(max(required - recommended, 0.0), 2),
        "current_position_usd": round(current_ticker, 2),
        "current_sector_value_usd": round(current_sector, 2),
        "core_book_market_value_usd": round(book, 2),
        "target_position_usd": round(asset_target, 2),
        "target_sector_value_usd": round(final_target, 2),
        "completion_pct": round(completion, 1),
        "current_allocation_pct": round(_number(candidate.get("actual_pct")), 1),
        "target_allocation_pct": round(_number(plan.get("target_pct")), 1),
        "after_buy_allocation_pct": round(after_pct, 1),
        "projected_exposure": projected,
        "projected_caps": {
            "max_safe_amount_usd": caps.max_safe_amount_usd,
            "sector_cap_amount_usd": caps.sector_cap_amount_usd,
            "position_cap_amount_usd": caps.position_cap_amount_usd,
            "cluster_cap_amount_usd": caps.cluster_cap_amount_usd,
            "asset_cluster_cap_amount_usd": caps.asset_cluster_cap_amount_usd,
            "conviction_cap_amount_usd": caps.conviction_cap_amount_usd,
            "binding_cap": caps.binding_cap,
        },
        "starter_position_constraint": caps.starter_constraint,
        "temporary_overweight_due_to_portfolio_size": bool(
            caps.starter_constraint and projected["sector_weight_after_pct"] > _number(plan.get("target_pct"))
        ),
        "diversification": div,
        "correlation_cluster": presentation.get("cluster"),
        "legacy_broad_cluster_allocation_pct": _number(getattr(guardrail, "combined_weight", 0.0)),
        "legacy_broad_cluster_note": "diagnostic only; it is not a capital-cap input",
        "adds_to_legacy_broad_cluster": sector in set(getattr(guardrail, "cluster", []) or []),
        "primary_allocation_sector": attribution["primary_sector"],
        "theme_attribution": attribution["themes"],
        "allocation_counted_once": attribution["allocation_counted_once"],
        "automatic_sales": 0,
        "conviction_upgrade": presentation.get("preferred_upgrade"),
        "conviction_replacement_max_pct": replacement_pct,
        "etf_context": deepcopy(ETF_CONTEXT.get(ticker, {})),
        "etf_metadata": deepcopy(ETF_METADATA.get(ticker, {})),
        "company_profile": list(COMPANY_PROFILES.get(ticker, []))[:2],
        "rsi": candidate.get("rsi"),
        "weekly_rsi": candidate.get("weekly_rsi"),
        "price": candidate.get("price"),
        "ma20": candidate.get("ma20"),
        "ma50": candidate.get("ma50"),
        "ma200": candidate.get("ma200"),
        "atr": candidate.get("atr"),
        "drawdown_pct": candidate.get("drawdown_pct"),
        "valuation_status": candidate.get("valuation") or "UNAVAILABLE",
        "event_block": bool(candidate.get("event_block")),
        "data_freshness": candidate.get("data_freshness") or "FRESH",
        "monthly_remaining_budget_usd": round(monthly_remaining, 2),
        "existing_queued_amount_usd": round(max(queued_amount_usd, 0.0), 2),
        "cash_reserve": cash_reserve,
        "trigger_conditions": {
            "timing_score_min": _number(settings(cfg).get("queue_ready_timing_score"), 70),
            "rsi_below": _number(settings(cfg).get("queue_ready_rsi_below"), 50),
            "drawdown_pct_at_most": _number(settings(cfg).get("queue_ready_drawdown_pct"), -8),
            "near_ma50_pct": _number(settings(cfg).get("queue_near_ma50_pct"), 3),
        },
        "decision": decision,
        "decision_reasons": decision_reasons,
        "recommendation_status": "RECOMMENDED",
        "local_amount_before_global_risk_usd": local_recommended,
        "deterministic_global_risk_max_usd": envelope["maximum_amount_usd"],
        "deterministic_max_amount_usd": envelope["maximum_amount_usd"],
        "global_regime": envelope["regime"],
        "global_multiplier": envelope["multiplier"],
        "global_data_status": envelope["data_status"],
        "global_impact": "No downgrade" if envelope["multiplier"] >= 1 else f"CORE size x{envelope['multiplier']:.2f}",
    }
    errors = consistency_errors(context)
    context["consistency_errors"] = errors
    if errors:
        context["executed_tranche_usd"] = 0.0
        context["queued_tranche_usd"] = round(planned, 2)
        context["decision"] = "REVIEW"
    capital_permitted = bool(cash_reserve.get("capital_permitted")) and \
        caps.max_safe_amount_usd > 0 and not errors
    if not cash_reserve.get("capital_permitted"):
        capital_block_reason = str(cash_reserve.get("reason") or "cash reserve requires review")
    elif caps.max_safe_amount_usd <= 0:
        capital_block_reason = f"no projected capacity remains under {caps.binding_cap}"
    elif errors:
        capital_block_reason = "; ".join(errors)
    else:
        capital_block_reason = None
    context["capital_permitted"] = capital_permitted
    context["capital_block_reason"] = capital_block_reason
    return context


def _pending_recommendation_is_current(cfg, row: Any) -> bool:
    """Only a current v3.1 recommendation may reserve a sector."""
    try:
        details = json.loads(row["details_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return False
    ticker = str(row["ticker"] or "").upper()
    sector = str(row["sector"] or "")
    role = core_strategy.asset_role(cfg, ticker, sector)
    amount = _number(row["recommended_amount_usd"])
    deterministic_max = _number(details.get("deterministic_max_amount_usd"), -1.0)
    cash_reserve = details.get("cash_reserve") or {}
    return bool(
        details.get("version") == "capital-safety-3.1"
        and amount > 0
        and role not in {core_strategy.MONITORING_ONLY, core_strategy.UNCONFIGURED}
        and deterministic_max >= 0
        and amount <= deterministic_max + 0.005
        and not details.get("consistency_errors")
        and bool(cash_reserve.get("capital_permitted"))
        and str(details.get("thesis_status") or "UNKNOWN") != "BROKEN"
        and str(details.get("data_freshness") or "UNAVAILABLE").upper() == "FRESH"
    )


def prepare_plans(cfg, conn, plans: list[dict[str, Any]], candidates: list[dict[str, Any]], guardrail: Any = None) -> list[dict[str, Any]]:
    by_ticker = {str(row.get("ticker") or "").upper(): row for row in candidates}
    expiry_days = max(int(_number(settings(cfg).get("recommendation_expiry_days"), 7)), 1)
    db.expire_core_recommendations_before(
        conn, (datetime.now() - timedelta(days=expiry_days)).isoformat(timespec="seconds")
    )
    existing = {str(row["sector"]): row for row in db.get_core_accumulation_queue(conn)}
    pending_recommendations = {
        str(row["sector"]): row for row in conn.execute(
            """SELECT r.* FROM core_recommendations r
               JOIN (SELECT sector,MAX(id) AS id FROM core_recommendations
                     WHERE status='RECOMMENDED' GROUP BY sector) latest
                 ON latest.id=r.id"""
        ).fetchall()
    }
    try:
        from services import global_market_risk
        global_policy = global_market_risk.latest_policy(conn, cfg)
    except Exception:
        global_policy = None
    month_start = datetime.now().date().replace(day=1).isoformat()
    monthly_budget = _number(getattr(cfg, "trade_budgets_cfg", {}).get("core_monthly_usd"),
                             _number(getattr(cfg, "budgeting_cfg", {}).get("monthly_core_budget_usd")))
    monthly_remaining = max(monthly_budget - db.core_buy_total_since(conn, month_start), 0.0)
    reserve_pct = ((global_policy or {}).get("policy") or {}).get("minimum_cash_reserve_pct")
    for plan in plans:
        candidate = by_ticker.get(str(plan.get("ticker") or "").upper())
        if candidate is None:
            continue
        target_for_nav = _number(plan.get("target_pct"))
        inferred_nav = _number(candidate.get("core_book_market_value"))
        if inferred_nav <= 0 and target_for_nav > 0:
            inferred_nav = _number(plan.get("final_target_value_usd")) * 100.0 / target_for_nav
        candidate["core_book_market_value"] = inferred_nav
        candidate_cycle = core_ai_cycle.candidate_context(
            cfg, str(candidate.get("ticker") or ""), str(candidate.get("sector") or ""), conn
        )
        candidate["candidate_ai_cycle"] = candidate_cycle
        candidate["ai_capex_sensitivity"] = candidate_cycle["ai_capex_sensitivity"]
        candidate["cash_reserve"] = core_capital_safety.cash_reserve_status(
            cash_balance_usd=db.cash_balance(conn), core_nav_usd=inferred_nav,
            minimum_cash_reserve_pct=(None if reserve_pct is None else _number(reserve_pct)),
            ledger_configured=bool(db.cash_ledger_recent(conn, limit=1)),
        )
        row = existing.get(str(plan.get("sector") or ""))
        target_pct = _number(plan.get("target_pct"))
        actual_pct = _number(candidate.get("actual_pct"))
        if (_number(plan.get("required_topup_usd")) <= 0
                or target_pct <= 0 or actual_pct >= target_pct):
            if row is not None and str(row["status"] or "") not in {
                    "COMPLETED", "CANCELLED"}:
                db.update_core_queue_status(
                    conn, str(plan.get("sector") or ""), "COMPLETED",
                    checked_at=datetime.now().isoformat(timespec="seconds"),
                )
            continue
        pending_recommendation = pending_recommendations.get(str(plan.get("sector") or ""))
        if pending_recommendation is not None:
            pending_is_actionable = _pending_recommendation_is_current(
                cfg, pending_recommendation
            )
            if not pending_is_actionable:
                conn.execute(
                    "UPDATE core_recommendations SET status='EXPIRED' WHERE id=?",
                    (pending_recommendation["id"],),
                )
                conn.commit()
                pending_recommendation = None
        active_queue = 0.0
        if row is not None and str(row["status"] or "WAITING") in {"WAITING", "READY"}:
            active_queue = max(_number(row["queued_amount_usd"] or row["queued_tranche_usd"]), 0.0)
        plan["monthly_remaining_budget_usd"] = monthly_remaining
        if pending_recommendation is not None:
            try:
                context = json.loads(pending_recommendation["details_json"] or "{}")
            except (TypeError, ValueError, json.JSONDecodeError):
                context = {}
            context.update({
                "planned_tranche_usd": 0.0,
                "executed_tranche_usd": 0.0,
                "decision": "RECOMMENDATION_PENDING",
                "recommendation_status": "RECOMMENDED",
            })
            plan["portfolio_manager"] = context
            continue
        # A queue is sector capital intent, not an old ticker order. It lowers
        # Strategic Need but never prevents a fresh eligible instrument from
        # winning today's comparison.
        if active_queue > 0:
            plan["cycle_tranche_usd"] = min(
                max(active_queue, _number(plan.get("cycle_tranche_usd"))),
                max(_number(plan.get("required_topup_usd")), 0.0),
                monthly_remaining,
            )
        context = build_context(
            cfg, candidate, plan, guardrail,
            queued_amount_usd=active_queue,
            global_policy=global_policy,
            apply_global_sizing=True,
        )
        policy = core_strategy.sector_policy(cfg, str(plan.get("sector") or ""))
        context["preferred_universe"] = list(dict.fromkeys(
            str(value).upper() for key in (
                "core_default", "default_alternatives", "conviction_upgrades",
                "strategic_satellites",
            ) for value in (policy.get(key) or [])
        ))
        context["capital_intent_usd"] = round(
            max(active_queue, _number(context.get("planned_tranche_usd"))), 2
        )
        context["intent_reason"] = "sector remains under target; instrument is reselected from fresh data"
        context["previous_preferred_ticker"] = (
            str(row["ticker"]).upper() if row is not None and row["ticker"] else None
        )
        plan["portfolio_manager"] = context
        # The pacing pool can contain candidates that are later removed by a
        # hard gate or final ranking. Persist them as queued until an actual
        # final recommendation calls reconcile_signal().
        queued_context = deepcopy(context)
        queued_context["executed_tranche_usd"] = 0.0
        queued_context["queued_tranche_usd"] = queued_context["planned_tranche_usd"]
        queued_context["decision"] = "WAIT"
        queued_context["status"] = "WAITING"
        db.upsert_core_accumulation_queue(conn, queued_context)
    return plans


def reconcile_signal(
    conn, signal: Any, *, persist_recommendation: bool = False
) -> dict[str, Any] | None:
    """Make the queue reflect the final post-agent/global-policy decision."""
    context = getattr(signal, "core_portfolio_context", None)
    if not context:
        return None
    context = deepcopy(context)
    planned = max(_number(context.get("planned_tranche_usd")), 0.0)
    is_buy = str(getattr(signal, "action", "buy")) == "buy"
    final_amount = min(max(_number(getattr(signal, "amount_usd", 0.0)), 0.0), planned) if is_buy else 0.0
    deterministic_max = context.get("deterministic_max_amount_usd")
    if deterministic_max is not None:
        final_amount = min(final_amount, max(_number(deterministic_max), 0.0))
    if context.get("capital_permitted") is False:
        final_amount = 0.0
    context["executed_tranche_usd"] = round(final_amount, 2)
    context["queued_tranche_usd"] = round(max(planned - final_amount, 0.0), 2)
    required = max(_number(context.get("required_remaining_usd")), 0.0)
    context["remaining_after_recommendation_usd"] = round(max(required - final_amount, 0.0), 2)
    current_sector = max(_number(context.get("current_sector_value_usd")), 0.0)
    book = max(_number(context.get("core_book_market_value_usd")), 0.0)
    context["after_buy_allocation_pct"] = round(
        (current_sector + final_amount) / (book + final_amount) * 100.0
        if book + final_amount > 0 else 0.0,
        1,
    )
    current_ticker = max(_number(context.get("current_position_usd")), 0.0)
    denominator = book + final_amount
    legacy_cluster_pct = max(_number(context.get("legacy_broad_cluster_allocation_pct")), 0.0)
    projected_cluster_value = legacy_cluster_pct / 100 * book
    if bool(context.get("adds_to_legacy_broad_cluster")):
        projected_cluster_value += final_amount
    overlay = context.get("ai_cycle_overlay") or {}
    effective_before_pct = max(_number(overlay.get("effective_ai_capex_pct")), 0.0)
    candidate_sensitivity = max(min(_number(context.get("candidate_ai_capex_sensitivity")), 100.0), 0.0)
    effective_after_value = effective_before_pct / 100 * book + final_amount * candidate_sensitivity / 100
    context["projected_exposure"] = {
        "core_nav_after_usd": round(denominator, 2),
        "sector_weight_after_pct": round((current_sector + final_amount) / denominator * 100, 2) if denominator else 0.0,
        "position_weight_after_pct": round((current_ticker + final_amount) / denominator * 100, 2) if denominator else 0.0,
        "legacy_broad_cluster_weight_after_pct": round(projected_cluster_value / denominator * 100, 2)
        if denominator else 0.0,
        "cluster_weight_after_pct": round(projected_cluster_value / denominator * 100, 2)
        if denominator else 0.0,
        "effective_ai_capex_before_pct": round(effective_before_pct, 2),
        "candidate_ai_capex_sensitivity": round(candidate_sensitivity, 1),
        "candidate_incremental_effective_ai_capex_usd": round(
            final_amount * candidate_sensitivity / 100, 2
        ),
        "effective_ai_capex_after_pct": round(effective_after_value / denominator * 100, 2)
        if denominator else 0.0,
    }
    context["decision"] = (
        "PARTIAL_BUY" if 0 < final_amount < planned
        else "BUY_TODAY" if final_amount > 0 else "WAIT"
    )
    # A later agent or formatter must never retain a pre-gate amount after
    # deterministic reconciliation has reduced it.  The signal object and its
    # persisted CORE context advance together.
    setattr(signal, "amount_usd", round(final_amount, 2))
    if is_buy and final_amount <= 0:
        setattr(signal, "action", "watch")
    signal_regime = getattr(signal, "global_risk_regime", None)
    if signal_regime is not None:
        context["global_regime"] = signal_regime
    signal_multiplier = getattr(signal, "global_risk_multiplier", None)
    if signal_multiplier is not None:
        context["global_multiplier"] = _number(signal_multiplier, 0.0)
    context["global_impact"] = (
        getattr(signal, "global_policy_impact", None)
        or context.get("global_impact") or "No downgrade"
    )
    errors = consistency_errors(context)
    context["consistency_errors"] = errors
    if errors:
        context["executed_tranche_usd"] = 0.0
        context["queued_tranche_usd"] = planned
        context["decision"] = "REVIEW"
        setattr(signal, "action", "watch")
        setattr(signal, "amount_usd", 0.0)
    setattr(signal, "core_portfolio_context", context)
    if conn is not None:
        if persist_recommendation:
            recommendation_id = db.save_core_recommendation(conn, context)
            context["source_recommendation_id"] = recommendation_id
        db.upsert_core_accumulation_queue(conn, context)
    return context


def _row_payload(row: Any) -> dict[str, Any]:
    try:
        return json.loads(row["payload_json"] or "{}")
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _quote_candidate(payload: dict[str, Any], quote: Any,
                     max_age_hours: float = 96.0) -> dict[str, Any]:
    candidate = dict(payload)
    for key in ("price", "rsi", "weekly_rsi", "ma20", "ma50", "ma200", "atr",
                "drawdown_pct", "return_20d_pct", "volume_ratio", "forward_pe"):
        candidate[key] = getattr(quote, key, None)
    candidate["price_ok"] = bool(quote is not None and getattr(quote, "ok", False))
    candidate["data_freshness"] = (
        "FRESH" if candidate["price_ok"]
        and getattr(quote, "data_age_minutes", None) is not None
        and float(getattr(quote, "data_age_minutes")) <= max_age_hours * 60
        else "UNAVAILABLE" if candidate["price_ok"]
        and getattr(quote, "data_age_minutes", None) is None
        else "STALE"
    )
    candidate["data_age_minutes"] = getattr(quote, "data_age_minutes", None)
    return candidate


def _event_days(conn, ticker: str, now: datetime) -> int | None:
    row = conn.execute(
        """SELECT event_date FROM corporate_calendar_events
           WHERE ticker=? AND event_type='earnings' AND event_date>=?
           ORDER BY event_date LIMIT 1""",
        (ticker.upper(), now.date().isoformat()),
    ).fetchone()
    if row is None:
        return None
    try:
        return max((datetime.fromisoformat(str(row["event_date"])[:10]).date() - now.date()).days, 0)
    except ValueError:
        return None


def _queue_ready(context: dict[str, Any]) -> tuple[bool, str]:
    triggers = context.get("trigger_conditions") or {}
    timing = _number(context.get("current_entry_timing_score"))
    rsi = context.get("rsi")
    drawdown = context.get("drawdown_pct")
    price, ma50 = _number(context.get("price")), _number(context.get("ma50"))
    if timing >= _number(triggers.get("timing_score_min"), 70):
        return True, f"Timing improved to {timing:.0f}"
    if rsi is not None and _number(rsi) < _number(triggers.get("rsi_below"), 50):
        return True, f"RSI fell to {_number(rsi):.0f}"
    if drawdown is not None and _number(drawdown) <= _number(triggers.get("drawdown_pct_at_most"), -8):
        return True, f"Drawdown reached {_number(drawdown):.1f}%"
    near = _number(triggers.get("near_ma50_pct"), 3)
    if price > 0 and ma50 > 0 and abs(price / ma50 - 1) * 100 <= near:
        return True, "Price returned near the 50-day trend"
    return False, "No queue trigger is active"


def review_queue(
    cfg, conn, state: Any, quotes: dict[str, Any], global_policy: dict[str, Any],
    *, thesis_by_ticker: dict[str, str] | None = None,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Rebuild deferred sector intent from current data; never reuse an old trade."""
    from services import risk_manager

    now = now or datetime.now()
    expiry_days = max(int(_number(settings(cfg).get("recommendation_expiry_days"), 7)), 1)
    db.expire_core_recommendations_before(
        conn, (now - timedelta(days=expiry_days)).isoformat(timespec="seconds")
    )
    pending_recommendations: dict[str, Any] = {}
    for pending in conn.execute(
        """SELECT r.* FROM core_recommendations r
           JOIN (SELECT sector,MAX(id) AS id FROM core_recommendations
                 WHERE status='RECOMMENDED' GROUP BY sector) latest
             ON latest.id=r.id"""
    ).fetchall():
        if _pending_recommendation_is_current(cfg, pending):
            pending_recommendations[str(pending["sector"] or "")] = pending
        else:
            conn.execute(
                "UPDATE core_recommendations SET status='EXPIRED' WHERE id=?",
                (pending["id"],),
            )
    conn.commit()
    thesis_by_ticker = thesis_by_ticker or {}
    sector_map = state.sector_map()
    global_policy = global_policy if isinstance(global_policy, dict) else None
    correlation_cfg = getattr(cfg, "correlation_guardrail", None)
    if not isinstance(correlation_cfg, dict):
        correlation_cfg = (getattr(cfg, "strategy", {}) or {}).get("correlation_guardrail", {})
    guardrail = risk_manager.correlation_guardrail(state.sector_weights, correlation_cfg)
    core_nav = _number(getattr(state, "core_nav", None))
    if core_nav <= 0:
        # Compatibility for snapshots created before CORE NAV was split from
        # the total long-term book. Production PortfolioState supplies it.
        core_nav = max(_number(getattr(state, "long_term_book_value", 0.0)), 0.0)
    month_start = now.date().replace(day=1).isoformat()
    monthly_budget = _number(getattr(cfg, "trade_budgets_cfg", {}).get("core_monthly_usd"),
                             _number(getattr(cfg, "budgeting_cfg", {}).get("monthly_core_budget_usd")))
    monthly_remaining = max(monthly_budget - db.core_buy_total_since(conn, month_start), 0.0)
    core_positions = [position for position in state.positions if position.mode == "core" and position.priced]
    ai_cycle_overlay = core_ai_cycle.portfolio_overlay(cfg, state, conn)
    reserve_policy = (global_policy or {}).get("policy") or {}
    reserve_pct = reserve_policy.get("minimum_cash_reserve_pct")
    cash_reserve = core_capital_safety.cash_reserve_status(
        cash_balance_usd=db.cash_balance(conn),
        core_nav_usd=core_nav,
        minimum_cash_reserve_pct=(None if reserve_pct is None else _number(reserve_pct)),
        ledger_configured=bool(db.cash_ledger_recent(conn, limit=1)),
    )
    events: list[dict[str, Any]] = []

    for row in db.get_core_accumulation_queue(conn):
        old_status = str(row["status"] or "WAITING")
        if old_status in {"COMPLETED", "CANCELLED"}:
            continue
        sector = str(row["sector"] or "")
        old_ticker = str(row["ticker"] or "").upper()
        payload = _row_payload(row)
        sw = sector_map.get(sector)
        policy = core_strategy.sector_policy(cfg, sector)
        universe = list(dict.fromkeys(
            str(value).upper() for key in (
                "core_default", "default_alternatives", "conviction_upgrades",
                "strategic_satellites",
            ) for value in (policy.get(key) or [])
        ))
        if sw is None or not universe:
            db.update_core_queue_status(conn, sector, "CANCELLED", checked_at=now.isoformat())
            continue
        if sw.actual_pct >= sw.target_pct:
            db.update_core_queue_status(conn, sector, "COMPLETED", checked_at=now.isoformat())
            continue
        if sector in pending_recommendations:
            db.update_core_queue_status(
                conn, sector, old_status if old_status in {"WAITING", "READY"} else "WAITING",
                checked_at=now.isoformat(),
            )
            pending = pending_recommendations[sector]
            ticker = str(pending["ticker"] or "").upper()
            quote = quotes.get(ticker)
            quote_state = _quote_candidate(
                {}, quote, _number(settings(cfg).get("max_core_daily_bar_age_hours"), 96),
            )
            role = core_strategy.asset_role(cfg, ticker, sector)
            thesis = core_capital_safety.resolve_thesis_status(
                conn, cfg, ticker, sector=sector,
                asset_kind="etf" if ticker in cfg.etf_tickers() else "stock",
                role=role, now=now,
            )
            thesis_status = core_capital_safety.canonical_thesis_status(thesis["status"])
            cooldown_hours = max(_number(settings(cfg).get("queue_alert_cooldown_hours"), 72), 0)
            cooldown_ok = not row["last_alerted_at"]
            if row["last_alerted_at"]:
                try:
                    cooldown_ok = _elapsed_since(
                        now, str(row["last_alerted_at"])
                    ) >= timedelta(hours=cooldown_hours)
                except ValueError:
                    cooldown_ok = True
            unsent_ready = conn.execute(
                """SELECT 1 FROM portfolio_alerts
                   WHERE category IN ('QUEUE_READY','QUEUE_PENDING_REVIEW')
                     AND sector=? AND ticker=?
                     AND status='OPEN' AND sent_to_telegram=0 LIMIT 1""",
                (sector, ticker),
            ).fetchone() is not None
            event_days = _event_days(conn, ticker, now)
            if (old_status == "READY" and (cooldown_ok or unsent_ready)
                    and sw.actual_pct < sw.target_pct and monthly_remaining > 0
                    and cash_reserve["capital_permitted"]
                    and _number(reserve_policy.get("core_dca_multiplier"), 1) > 0
                    and quote_state["data_freshness"] == "FRESH"
                    and thesis_status != "BROKEN"
                    and not (thesis_status == "UNKNOWN" and role in {
                        core_strategy.CONVICTION_UPGRADE,
                        core_strategy.STRATEGIC_SATELLITE,
                    })
                    and core_strategy.suballocation_allows_add(
                        cfg, sector, ticker, core_positions,
                    )
                    and (event_days is None or event_days > 3)):
                events.append({
                    "kind": "QUEUE_PENDING_REVIEW", "ticker": ticker, "sector": sector,
                    "fingerprint": f"core_queue_pending:{sector}:{ticker}:{now.date().isoformat()}",
                    "message": (
                        f"CORE queue review due\nSector: {sector}\nTicker: {ticker}\n"
                        "A prior recommendation is still awaiting manual confirmation. "
                        "The quote, thesis, cash reserve and sector gap were rechecked, "
                        "but this is not a new buy instruction. Review the current "
                        "price and size before deciding. No order was placed."
                    ),
                })
                db.update_core_queue_status(
                    conn, sector, "READY", checked_at=now.isoformat(timespec="seconds"),
                    alerted_at=now.isoformat(timespec="seconds"),
                )
            continue

        current_by_ticker = {
            position.ticker: float(position.market_value or 0.0) for position in core_positions
        }
        current_conviction = sum(
            float(position.market_value or 0.0) for position in core_positions
            if position.sector == sector and core_strategy.asset_role(
                cfg, position.ticker, sector
            ) == core_strategy.CONVICTION_UPGRADE
        )
        cluster_values = {
            str(name): sum(
                float(position.market_value or 0.0) for position in core_positions
                if position.ticker in {str(value).upper() for value in cluster.get("members", [])}
            )
            for name, cluster in correlation_cfg.get("asset_clusters", {}).items()
        }
        candidate_rows: list[dict[str, Any]] = []
        for ticker in universe:
            quote = quotes.get(ticker)
            if quote is None or not getattr(quote, "ok", False):
                continue
            role = core_strategy.asset_role(cfg, ticker, sector)
            assessment = core_capital_safety.resolve_thesis_status(
                conn, cfg, ticker, sector=sector,
                asset_kind="etf" if ticker in cfg.etf_tickers() else "stock", role=role,
                now=now,
            )
            thesis = core_capital_safety.canonical_thesis_status(
                thesis_by_ticker.get(ticker) or assessment["status"]
            )
            if thesis == "BROKEN" or (thesis == "UNKNOWN" and role in {
                    core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}):
                continue
            candidate = _quote_candidate(
                {}, quote,
                _number(settings(cfg).get("max_core_daily_bar_age_hours"), 96),
            )
            candidate_ai_cycle = core_ai_cycle.candidate_context(cfg, ticker, sector, conn)
            candidate.update({
                "ticker": ticker, "sector": sector,
                "asset_kind": "etf" if (
                    callable(getattr(cfg, "etf_tickers", None)) and ticker in cfg.etf_tickers()
                ) else "stock",
                "core_policy_role": role, "thesis_status": thesis,
                "thesis_assessment": assessment, "actual_pct": sw.actual_pct,
                "core_ticker_market_value": current_by_ticker.get(ticker, 0.0),
                "core_book_market_value": core_nav,
                "core_conviction_sector_market_value": current_conviction,
                "core_asset_cluster_market_values": cluster_values,
                "valuation": "neutral" if (
                    callable(getattr(cfg, "etf_tickers", None)) and ticker in cfg.etf_tickers()
                ) else "unavailable",
                "event_days": _event_days(conn, ticker, now),
                "score": 8 if role == core_strategy.CORE_DEFAULT else 7,
                "ai_cycle_overlay": ai_cycle_overlay,
                "candidate_ai_cycle": candidate_ai_cycle,
                "ai_capex_sensitivity": candidate_ai_cycle["ai_capex_sensitivity"],
                "cash_reserve": cash_reserve,
                "ai_cycle_new_capital_priority": core_ai_cycle.new_capital_priority(
                    cfg, sector, ai_cycle_overlay,
                    actual_pct=sw.actual_pct, target_pct=sw.target_pct,
                ),
            })
            candidate["event_block"] = (
                candidate["event_days"] is not None and candidate["event_days"] <= 3
            )
            timing, _ = timing_score(candidate, cfg, global_policy)
            # ETF-first: an individual with unavailable fresh valuation cannot
            # replace a fund merely because its chart looks better.
            if role in {core_strategy.CONVICTION_UPGRADE, core_strategy.STRATEGIC_SATELLITE}:
                timing -= 30
            role_rank = 2 if role == core_strategy.CORE_DEFAULT else 1 if role == core_strategy.DEFAULT_ALTERNATIVE else 0
            suballocation_gap = core_strategy.suballocation_gap_score(
                cfg, sector, ticker, core_positions
            )
            candidate["core_suballocation_gap_score"] = suballocation_gap
            if not core_strategy.suballocation_allows_add(
                    cfg, sector, ticker, core_positions):
                continue
            candidate_rows.append({
                "candidate": candidate,
                "rank": (float(suballocation_gap or 0.0), timing, role_rank),
            })
        if not candidate_rows:
            db.update_core_queue_status(conn, sector, "WAITING", checked_at=now.isoformat())
            continue
        selected = max(candidate_rows, key=lambda item: item["rank"])["candidate"]
        ticker = selected["ticker"]
        previous_intent = max(_number(row["capital_intent_usd"]),
                              _number(row["queued_amount_usd"] or row["queued_tranche_usd"]))
        current_target_value = core_nav * sw.target_pct / 100.0
        current_gap = max(current_target_value - sw.market_value, 0.0)
        # A queue stores current sector intent, not an old order amount. Any
        # NAV, target or budget change shrinks it before eligibility is tested.
        capital_intent = min(previous_intent, current_gap, monthly_remaining)
        planned = min(capital_intent, current_gap, monthly_remaining)
        plan = {
            "sector": sector, "ticker": ticker,
            "strategic_tier": core_strategy.strategic_tier(cfg, sector) or 4,
            "target_pct": sw.target_pct, "final_target_value_usd": current_target_value,
            "current_market_value_usd": sw.market_value,
            "required_topup_usd": current_gap,
            "nominal_monthly_tranche_usd": monthly_budget * sw.target_pct / 100.0,
            "months_behind": 0, "cycle_tranche_usd": planned,
            "monthly_remaining_budget_usd": monthly_remaining,
        }
        context = build_context(
            cfg, selected, plan, guardrail, queued_amount_usd=capital_intent,
            global_policy=global_policy, thesis_status=selected["thesis_status"],
            apply_global_sizing=True,
        )
        ready, reason = _queue_ready(context)
        if (context.get("event_block") or context.get("consistency_errors")
                or _number(context.get("executed_tranche_usd")) <= 0):
            ready = False
        new_status = "READY" if ready else "WAITING"
        context.update({
            "status": new_status, "queue_trigger_reason": reason,
            "queued_amount_usd": capital_intent, "capital_intent_usd": capital_intent,
            "preferred_universe": universe,
            "previous_preferred_ticker": old_ticker if old_ticker != ticker else None,
            "intent_reason": "sector underweight; fresh instrument selection completed",
            "last_checked_at": now.isoformat(timespec="seconds"),
        })
        fingerprint = hashlib.sha256(
            f"{sector}|{ticker}|{new_status}|{round(_number(context.get('current_entry_timing_score'))/5)*5}|{round(_number(context.get('executed_tranche_usd')),2)}".encode()
        ).hexdigest()[:20]
        context["last_ready_fingerprint"] = fingerprint
        db.upsert_core_accumulation_queue(conn, context)
        cooldown_hours = max(_number(settings(cfg).get("queue_alert_cooldown_hours"), 72), 0)
        cooldown_ok = True
        if row["last_alerted_at"]:
            try:
                cooldown_ok = _elapsed_since(
                    now, str(row["last_alerted_at"])
                ) >= timedelta(hours=cooldown_hours)
            except ValueError:
                pass
        changed_instrument = bool(old_ticker and old_ticker != ticker)
        if new_status == "READY" and (old_status != "READY" or changed_instrument) and cooldown_ok:
            recommendation_id = db.save_core_recommendation(conn, context)
            context["source_recommendation_id"] = recommendation_id
            db.upsert_core_accumulation_queue(conn, context)
            db.update_core_queue_status(
                conn, sector, "READY", timing_score=context["current_entry_timing_score"],
                checked_at=now.isoformat(timespec="seconds"),
                alerted_at=now.isoformat(timespec="seconds"), fingerprint=fingerprint,
            )
            events.append({
                "kind": "QUEUE_READY", "ticker": ticker, "sector": sector,
                "fingerprint": f"core_queue_ready:{fingerprint}",
                "message": render_queue_ready(context), "context": context,
            })
    return events


def position_action(
    *, sector_status: str, thesis_status: str, fundamental_status: str,
    event_days: int | None, timing: float, rsi: float | None,
    queue_status: str | None, global_multiplier: float,
) -> str:
    thesis = str(thesis_status or "UNKNOWN").upper()
    if thesis in {"RISK", "DAMAGED", "BROKEN"} or str(fundamental_status).upper() == "DETERIORATING":
        return "THESIS_REVIEW"
    if sector_status == "overweight":
        return "REBALANCE_REVIEW"
    if event_days is not None and event_days <= 3:
        return "PAUSE_DCA"
    if rsi is not None and float(rsi) > 75:
        return "PAUSE_DCA"
    if global_multiplier <= 0:
        return "PAUSE_DCA"
    if queue_status == "READY":
        return "ADD_FROM_QUEUE"
    if sector_status in {"underweight", "missing"} and thesis == "ALIVE" and timing >= 60:
        return "ADD_REVIEW"
    return "HOLD"


def render_queue_ready(context: dict[str, Any]) -> str:
    """Describe fresh sector-intent activation, including instrument changes."""
    lines = [
        "🎯 CORE QUEUE READY",
        f"Sector: {context.get('sector_label')}",
        f"Queued capital: ${_number(context.get('capital_intent_usd')):.2f}",
    ]
    previous = context.get("previous_preferred_ticker")
    if previous:
        lines.append(f"Previous preferred: {previous}")
    lines.extend([
        f"Fresh best eligible: {context.get('ticker')}",
        f"Reason: {context.get('queue_trigger_reason')}",
        f"Current Timing: {_number(context.get('current_entry_timing_score')):.0f}/100",
        f"Fresh recommended amount: ${_number(context.get('executed_tranche_usd')):.2f}",
        f"Queued after recommendation: ${_number(context.get('queued_tranche_usd')):.2f}",
        f"Global regime: {context.get('global_regime') or 'UNKNOWN'}",
        "Nothing executed automatically. Manual confirmation required.",
    ])
    return "\n".join(lines)


def render_queue(conn) -> str:
    rows = db.get_core_accumulation_queue(conn)
    lines = ["💼 CORE ACCUMULATION QUEUE"]
    active = [row for row in rows if str(row["status"]) in {"WAITING", "READY"}]
    if not active:
        return "\n".join(lines + ["No deferred CORE tranches."])
    for row in active:
        # queued_amount_usd is the sector's deferred capital intent, not an
        # instruction that can necessarily be executed today.  The payload
        # carries the output of the full capital-safety gate, including the
        # cash-reserve gate.  Keeping those two values distinct prevents the
        # compact CLI/Telegram view from advertising a stale planned tranche.
        payload = _row_payload(row)
        reserve = payload.get("cash_reserve") or {}
        executable = max(_number(payload.get("executed_tranche_usd")), 0.0)
        deferred = max(_number(row["queued_amount_usd"] or row["queued_tranche_usd"]), 0.0)
        reserve_state = str(reserve.get("status") or "").upper()
        suffix = f" · deferred ${deferred:.2f}"
        if reserve_state and not bool(reserve.get("capital_permitted")):
            suffix += f" · cash {reserve_state}"
        lines.append(
            f"{row['ticker']} · {row['status']} · executable ${executable:.2f}"
            f"{suffix} · Timing {_number(row['last_timing_score']):.0f}"
        )
    lines.append("Deferred capital is not counted as invested or approved to trade.")
    return "\n".join(lines)


def render_detail(conn, ticker: str) -> str:
    ticker = ticker.upper()
    # An expired/rejected record is historical audit data, not an active
    # capital instruction.  The current queue snapshot remains authoritative.
    recommendation = db.latest_core_recommendation(conn, ticker, active_only=True)
    row = conn.execute(
        "SELECT * FROM core_accumulation_queue WHERE ticker=? ORDER BY updated_at DESC LIMIT 1",
        (ticker,),
    ).fetchone()
    if recommendation is None and row is None:
        return f"No CORE manager data for {ticker}."
    payload = _row_payload(row) if row is not None else {}
    if recommendation is not None:
        try:
            payload.update(json.loads(recommendation["details_json"] or "{}"))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
    div = payload.get("diversification") or {}
    meta = payload.get("etf_metadata") or {}
    caps = payload.get("projected_caps") or {}
    reserve = payload.get("cash_reserve") or {
        "status": "UNVERIFIED", "capital_permitted": False,
        "reason": "this saved recommendation predates cash-reserve verification",
    }
    safe_max = _number(
        payload.get("deterministic_max_amount_usd"),
        _number(caps.get("max_safe_amount_usd")),
    )
    executable = min(_number(payload.get("executed_tranche_usd")), safe_max)
    if not bool(reserve.get("capital_permitted")):
        executable = 0.0
    lines = [
        f"💼 CORE DETAIL · {ticker}",
        f"Sector: {payload.get('sector_label') or payload.get('sector')}",
        f"Role: {str(payload.get('asset_role') or 'UNAVAILABLE').replace('_', ' ').title()}",
        f"Strategic Need: {_number(payload.get('strategic_need_score')):.0f}/100",
        f"Strategic Entry: {_number(payload.get('strategic_entry_quality_score')):.0f}/100",
        f"Current Timing: {_number(payload.get('current_entry_timing_score')):.0f}/100",
        f"Diversification: {div.get('level') or 'UNAVAILABLE'}",
        f"RSI: {payload.get('rsi') if payload.get('rsi') is not None else 'UNAVAILABLE'}",
        f"MA20/50/200: {payload.get('ma20') or 'NA'} / {payload.get('ma50') or 'NA'} / {payload.get('ma200') or 'NA'}",
        f"Base / capital-safety max / executable / deferred: ${_number(payload.get('planned_tranche_usd')):.2f} / ${safe_max:.2f} / ${executable:.2f} / ${_number(payload.get('queued_tranche_usd')):.2f}",
        f"Global: {payload.get('global_regime') or 'UNKNOWN'} x{_number(payload.get('global_multiplier'),1):.2f}",
    ]
    reserve_pct = reserve.get("minimum_cash_reserve_pct")
    if reserve_pct is not None:
        lines.append(
            f"Cash reserve: {reserve.get('status') or 'UNAVAILABLE'} · "
            f"${_number(reserve.get('tracked_cash_usd')):.2f} / "
            f"${_number(reserve.get('required_cash_usd')):.2f} required ({_number(reserve_pct):.1f}%)"
        )
    if not bool(reserve.get("capital_permitted")):
        lines.append(f"Capital held: {reserve.get('reason') or 'cash reserve requires review'}")
    if meta:
        lines.append(f"ETF: {meta.get('name') or ticker}")
        lines.append("Reference holdings: " + " · ".join(meta.get("top_holdings") or []) if meta.get("top_holdings") else "ETF composition: UNAVAILABLE")
        lines.append(f"Metadata updated: {meta.get('updated_at') or 'UNAVAILABLE'}")
    lines.append("Recommendation only. No automatic trade.")
    return "\n".join(lines)


def render_plan(cfg, conn) -> str:
    from services import core_ig_qs
    if core_ig_qs.enabled(cfg):
        return "Legacy CORE plan is deprecated for new buys. Use core-ig-qs --shadow."
    rows = db.get_core_accumulation_queue(conn)
    queue_by_sector = {str(row["sector"]): _number(row["queued_amount_usd"] or row["queued_tranche_usd"]) for row in rows if str(row["status"]) in {"WAITING", "READY"}}
    lines = ["💼 CORE PLAN"]
    for sector, target in sorted(cfg.target_allocations.items(), key=lambda item: -float(item[1] or 0)):
        label = SECTOR_PRESENTATION.get(sector, {}).get("label", sector.replace("_", " ").title())
        lines.append(f"{label}: {float(target):.1f}% · queued ${queue_by_sector.get(sector, 0):.2f}")
    lines.append("Actual holdings, not recommendations, determine completion.")
    return "\n".join(lines)
