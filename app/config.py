"""Config loader: strategy.yaml + watchlist.yaml + .env (ТЗ Phase 0).

Single source of truth for paths, secrets and strategy parameters. Everything
downstream (db, prices, scoring, bot) receives a Config instance rather than
re-reading files or env vars on its own.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

try:  # optional, but recommended
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv is a soft dependency
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
REPORTS_DIR = PROJECT_ROOT / "reports" / "daily"


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


class Config:
    """Loaded strategy + watchlist + environment."""

    def __init__(self, load_env: bool = True) -> None:
        if load_env and load_dotenv is not None:
            load_dotenv(PROJECT_ROOT / ".env")
            # Local provider credentials can be added without touching a
            # shared .env. It is intentionally ignored by version control.
            load_dotenv(PROJECT_ROOT / ".env.local", override=True)

        self.root = PROJECT_ROOT
        self.strategy: dict[str, Any] = _load_yaml(DATA_DIR / "strategy.yaml")
        _watchlist_yaml = _load_yaml(DATA_DIR / "watchlist.yaml")
        self.watchlist: dict[str, Any] = _watchlist_yaml.get("watchlist", {})
        # Explicit disambiguation for tickers that appear in 2+ sector pools
        # below (e.g. URA in both energy_nuclear_grid_datacenters and
        # critical_minerals_copper_uranium) — see `sector_of` / `resolve_sector`.
        self.preferred_sectors: dict[str, str] = {
            str(k).upper(): v for k, v in (_watchlist_yaml.get("preferred_sectors") or {}).items()
        }
        self.dynamic_sectors: dict[str, str] = {}

        # secrets / env
        self.db_path = os.getenv("PORTFOLIO_DB_PATH", str(DATA_DIR / "portfolio.db"))
        self.telegram_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        self.alpha_vantage_key = os.getenv("ALPHA_VANTAGE_KEY", "").strip()
        self.finnhub_api_key = os.getenv("FINNHUB_API_KEY", "").strip()
        self.fmp_api_key = os.getenv("FMP_API_KEY", "").strip()
        self.benzinga_api_key = os.getenv("BENZINGA_API_KEY", "").strip()
        self.twelve_data_api_key = (
            os.getenv("TWELVE_DATA_API_KEY", "").strip()
            or os.getenv("TWELVEDATA_API_KEY", "").strip()
        )
        self.alpaca_api_key = (
            os.getenv("APCA_API_KEY_ID", "").strip()
            or os.getenv("ALPACA_API_KEY", "").strip()
        )
        self.alpaca_api_secret = (
            os.getenv("APCA_API_SECRET_KEY", "").strip()
            or os.getenv("ALPACA_API_SECRET", "").strip()
        )
        self.alpaca_feed = os.getenv("ALPACA_DATA_FEED", "iex").strip().lower() or "iex"
        # Market data is read-only and deliberately separate from the supplied
        # paper-trading host. No execution code reads these settings.
        self.alpaca_data_base_url = (
            os.getenv("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets").strip().rstrip("/")
        )
        self.alpaca_trading_base_url = (
            os.getenv("ALPACA_TRADING_BASE_URL", "https://paper-api.alpaca.markets").strip().rstrip("/")
        )
        self.openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        self.llm_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        self.sec_contact_email = os.getenv("SEC_CONTACT_EMAIL", "portfolio-os@example.com").strip()
        self.digest_hour = int(os.getenv("DIGEST_HOUR", "8"))

        # Macro watch (Telegram MTProto userbot — separate identity from the bot token)
        tg_api_id = os.getenv("TG_API_ID", "").strip()
        self.tg_api_id: int | None = int(tg_api_id) if tg_api_id.isdigit() else None
        self.tg_api_hash = os.getenv("TG_API_HASH", "").strip()
        self.tg_phone = os.getenv("TG_PHONE", "").strip()

        # Social watch (Reddit — narrative_acceleration, speculative mode only)
        self.reddit_client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
        self.reddit_client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        self.reddit_user_agent = os.getenv("REDDIT_USER_AGENT", "portfolio-strategy-os/0.1").strip()

        chat = os.getenv("ALLOWED_CHAT_ID", "").strip()
        self.allowed_chat_id: int | None = (
            int(chat) if chat.lstrip("-").isdigit() else None
        )

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- convenience accessors into strategy.yaml --------------------------
    @property
    def target_allocations(self) -> dict[str, float]:
        return self.strategy.get("target_allocations", {})

    @property
    def core_strategy_cfg(self) -> dict[str, Any]:
        return self.strategy.get("core_strategy", {})

    @property
    def correlation_guardrail(self) -> dict[str, Any]:
        return self.strategy.get("correlation_guardrail", {})

    @property
    def risk_rules(self) -> dict[str, Any]:
        return self.strategy.get("risk_rules", {})

    @property
    def technical_thresholds(self) -> dict[str, Any]:
        return self.strategy.get("technical_thresholds", {})

    @property
    def scoring(self) -> dict[str, Any]:
        return self.strategy.get("scoring", {})

    @property
    def data_resilience(self) -> dict[str, Any]:
        return self.strategy.get("data_source_resilience", {})

    @property
    def cache_ttl_hours(self) -> float:
        return float(self.data_resilience.get("cache_ttl_hours", 12))

    # --- Phase 2 sections --------------------------------------------------
    @property
    def news_cfg(self) -> dict[str, Any]:
        return self.strategy.get("news", {})

    @property
    def whale_cfg(self) -> dict[str, Any]:
        return self.strategy.get("whale", {})

    @property
    def llm_cfg(self) -> dict[str, Any]:
        return self.strategy.get("llm", {})

    @property
    def sell_trim_rules(self) -> dict[str, Any]:
        return self.strategy.get("sell_trim_rules", {})

    @property
    def valuation_cfg(self) -> dict[str, Any]:
        return self.strategy.get("valuation_gate", {})

    @property
    def speculative_cfg(self) -> dict[str, Any]:
        return self.strategy.get("speculative_sleeve", {})

    @property
    def crypto_armed_watch_cfg(self) -> dict[str, Any]:
        return self.strategy.get("crypto_armed_watch", {})

    @property
    def manual_equity_armed_watch_cfg(self) -> dict[str, Any]:
        """Explicit, chat-researched equity plans monitored without an LLM."""
        value = self.strategy.get("manual_equity_armed_watch", {})
        return value if isinstance(value, dict) else {}

    @property
    def event_monitor_cfg(self) -> dict[str, Any]:
        return self.strategy.get("event_monitor", {})

    @property
    def reports_cfg(self) -> dict[str, Any]:
        return self.strategy.get("reports", {})

    @property
    def budgeting_cfg(self) -> dict[str, Any]:
        return self.strategy.get("budgeting", {})

    @property
    def macro_watch_cfg(self) -> dict[str, Any]:
        return self.strategy.get("macro_watch", {})

    @property
    def social_watch_cfg(self) -> dict[str, Any]:
        return self.strategy.get("social_watch", {})

    @property
    def public_narrative_cfg(self) -> dict[str, Any]:
        return self.strategy.get("public_narrative", {})

    @property
    def official_catalysts_cfg(self) -> dict[str, Any]:
        return self.strategy.get("official_catalysts", {})

    @property
    def event_calendar_cfg(self) -> dict[str, Any]:
        return self.strategy.get("event_calendar", {})

    @property
    def sector_discovery_cfg(self) -> dict[str, Any]:
        return self.strategy.get("sector_discovery", {})

    @property
    def intraday_data_cfg(self) -> dict[str, Any]:
        return self.strategy.get("intraday_data", {})

    @property
    def freshness_guard_cfg(self) -> dict[str, Any]:
        return self.strategy.get("freshness_guard", {})

    @property
    def sec_companyfacts_cfg(self) -> dict[str, Any]:
        return self.strategy.get("sec_companyfacts", {})

    @property
    def trade_signals_cfg(self) -> dict[str, Any]:
        return self.strategy.get("trade_signals", {})

    @property
    def opportunity_v2_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("opportunity_v2", {})
        return value if isinstance(value, dict) else {}

    @property
    def opportunity_discovery_v3_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("opportunity_discovery_v3", {})
        return value if isinstance(value, dict) else {}

    @property
    def emerging_discovery_cfg(self) -> dict[str, Any]:
        """Research-only small/mid-cap business-inflection discovery settings."""
        value = self.strategy.get("emerging_discovery", {})
        return value if isinstance(value, dict) else {}

    @property
    def emerging_inflection_trading_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("emerging_inflection_trading", {})
        return value if isinstance(value, dict) else {}

    @property
    def speculative_v2_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("speculative_v2", {})
        return value if isinstance(value, dict) else {}

    @property
    def armed_watch_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("armed_watch", {})
        return value if isinstance(value, dict) else {}

    @property
    def mexc_spec_routine_cfg(self) -> dict[str, Any]:
        """Read-only MEXC full-universe premarket/opening job settings."""
        value = self.strategy.get("mexc_spec_routine", {})
        return value if isinstance(value, dict) else {}

    @property
    def speculative_swing_cfg(self) -> dict[str, Any]:
        """Autonomous multi-day speculative swing settings."""
        value = self.strategy.get("speculative_swing", {})
        return value if isinstance(value, dict) else {}

    @property
    def mode_lifecycle_cfg(self) -> dict[str, Any]:
        """Operational lifecycle for top-level research modes.

        An archived mode keeps its historical data and implementation for
        audit/recovery, but must not schedule work or call an agent.
        """
        value = self.strategy.get("mode_lifecycle", {})
        return value if isinstance(value, dict) else {}

    def mode_status(self, mode: str) -> str:
        normalized = str(mode or "").strip().lower()
        if normalized == "speculative":
            normalized = "momentum"
        value = self.mode_lifecycle_cfg.get(normalized, {})
        if isinstance(value, str):
            return value.strip().upper() or "ACTIVE"
        if isinstance(value, dict):
            return str(value.get("status") or "ACTIVE").strip().upper()
        return "ACTIVE"

    def is_mode_archived(self, mode: str) -> bool:
        return self.mode_status(mode) == "ARCHIVED"

    @property
    def portfolio_guardian_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("portfolio_guardian", {})
        return value if isinstance(value, dict) else {}

    @property
    def global_market_risk_cfg(self) -> dict[str, Any]:
        """Deterministic global market risk monitor and conditional LLM review."""
        value = self.strategy.get("global_market_risk", {})
        return value if isinstance(value, dict) else {}

    @property
    def accumulation_phase_cfg(self) -> dict[str, Any]:
        return self.strategy.get("accumulation_phase", {})

    @property
    def trade_budgets_cfg(self) -> dict[str, Any]:
        return self.strategy.get("trade_budgets", {})

    @property
    def routine_jobs_cfg(self) -> dict[str, Any]:
        return self.strategy.get("routine_jobs", {})

    @property
    def ai_reasoning_cfg(self) -> dict[str, Any]:
        return self.strategy.get("ai_reasoning", {})

    @property
    def llm_router_cfg(self) -> dict[str, Any]:
        return self.strategy.get("llm_router", {})

    @property
    def llm_budget_cfg(self) -> dict[str, Any]:
        return self.strategy.get("llm_budget", {})

    @property
    def agent_system_cfg(self) -> dict[str, Any]:
        return self.strategy.get("agent_system", {})

    @property
    def quality_oversight_cfg(self) -> dict[str, Any]:
        """Advisory-only outcome auditing and human improvement workflow."""
        value = self.strategy.get("quality_oversight", {})
        return value if isinstance(value, dict) else {}

    @property
    def tokenized_commodities_cfg(self) -> dict[str, Any]:
        """Explicitly-whitelisted RWA/tokenized commodity instruments only."""
        value = self.strategy.get("tokenized_commodities", {})
        return value if isinstance(value, dict) else {}

    @property
    def speculative_risk_monitor_cfg(self) -> dict[str, Any]:
        value = self.strategy.get("speculative_risk_monitor", {})
        return value if isinstance(value, dict) else {}

    @property
    def trade_replay_cfg(self) -> dict[str, Any]:
        """Trade Replay Engine (v3.0) — services/trade_replay.py."""
        value = self.strategy.get("trade_replay", {})
        return value if isinstance(value, dict) else {}

    @property
    def spec_consult_replay_cfg(self) -> dict[str, Any]:
        """Manual-consult Replay Engine (Batch 23) — services/spec_consult_replay.py."""
        value = self.strategy.get("spec_consult_replay", {})
        return value if isinstance(value, dict) else {}

    @property
    def speculative_market_instruments_cfg(self) -> dict[str, Any]:
        """Manual-only market references eligible for the speculative lane.

        These are distinct from tokenized assets: a quote such as ``CL=F`` is
        only the common price reference shown in a signal.  The user chooses
        the actual venue/instrument and executes manually.
        """
        value = self.strategy.get("speculative_market_instruments", {})
        return value if isinstance(value, dict) else {}

    @property
    def mexc_stock_futures_cfg(self) -> dict[str, Any]:
        """Read-only MEXC Stock Futures discovery/scanning settings."""
        value = self.strategy.get("mexc_stock_futures", {})
        return value if isinstance(value, dict) else {}

    def is_mexc_stock_future(self, ticker: str) -> bool:
        return str(ticker or "").upper().startswith("MEXC:")

    def speculative_market_instrument(self, ticker: str) -> dict[str, Any] | None:
        target = str(ticker).upper()
        for item in self.speculative_market_instruments_cfg.get("instruments", []):
            if not isinstance(item, dict):
                continue
            if str(item.get("signal_ticker") or "").upper() == target:
                return item
        return None

    def speculative_market_signal_tickers(self) -> list[str]:
        out: list[str] = []
        for item in self.speculative_market_instruments_cfg.get("instruments", []):
            if not isinstance(item, dict) or not item.get("enabled", False):
                continue
            ticker = str(item.get("signal_ticker") or "").upper()
            if ticker:
                out.append(ticker)
        return list(dict.fromkeys(out))

    def speculative_market_confirmation_tickers(self) -> list[str]:
        out: list[str] = []
        for item in self.speculative_market_instruments_cfg.get("instruments", []):
            if not isinstance(item, dict) or not item.get("enabled", False):
                continue
            ticker = str(item.get("confirmation_ticker") or "").upper()
            if ticker:
                out.append(ticker)
        return list(dict.fromkeys(out))

    def speculative_market_sector(self, ticker: str) -> str | None:
        item = self.speculative_market_instrument(ticker)
        sector = item.get("sector") if item else None
        return str(sector) if sector else None

    def speculative_market_mode(self, ticker: str) -> str | None:
        item = self.speculative_market_instrument(ticker)
        mode = str(item.get("mode") or "") if item else ""
        return mode if mode in {"core", "opportunity", "speculative"} else None

    @property
    def llm_price_estimates(self) -> dict[str, Any]:
        return self.strategy.get("llm_price_estimates_per_1m", {})

    def agent_operating_mode(self) -> str:
        mode = str(self.agent_system_cfg.get("operating_mode", "ultra_budget")).lower()
        return mode if mode in {"ultra_budget", "normal", "heavy"} else "ultra_budget"

    def independent_review_enabled(self) -> bool:
        return bool(self.llm_router_cfg.get("independent_review", {}).get("enabled", True))

    def is_trade_signals_enabled(self) -> bool:
        return bool(self.trade_signals_cfg.get("enabled", False))

    def is_llm_ready(self) -> bool:
        return self.is_openrouter_ready()

    def is_openrouter_ready(self) -> bool:
        provider = self.llm_provider or str(self.llm_router_cfg.get("provider", "openrouter")).lower()
        return (bool(self.agent_system_cfg.get("enabled", False))
                and bool(self.llm_router_cfg.get("enabled", True))
                and provider == "openrouter"
                and bool(self.openrouter_api_key))

    def is_sec_ready(self) -> bool:
        from services.sec_filings import contact_is_configured
        return contact_is_configured(self.sec_contact_email)

    def is_macro_watch_configured(self) -> bool:
        """Credentials present — does NOT mean a session/login exists yet."""
        return bool(self.tg_api_id and self.tg_api_hash and self.tg_phone)

    def is_reddit_configured(self) -> bool:
        return bool(self.reddit_client_id and self.reddit_client_secret)

    def sectors_of(self, ticker: str) -> list[str]:
        """All static-watchlist sectors whose etf/stock pool contains this
        ticker (declaration order in watchlist.yaml). Empty = unknown ticker;
        2+ = genuinely ambiguous (e.g. TSM, URA, CCJ each appear twice) — see
        `sector_of` / `resolve_sector`, which decide what to do about that."""
        t = ticker.upper()
        market_sector = self.speculative_market_sector(t)
        if market_sector:
            return [market_sector]
        out: list[str] = []
        for sector, entry in self.watchlist.items():
            if not isinstance(entry, dict):
                continue
            pool = (list(entry.get("etfs", []) or [])
                    + list(entry.get("stocks", []) or [])
                    + list(entry.get("monitoring", []) or []))
            if t in {str(x).upper() for x in pool}:
                out.append(sector)
        return out

    def sector_of(self, ticker: str) -> str | None:
        """Best-effort reverse lookup ticker -> sector from the static
        watchlist. Returns None — rather than silently guessing — when the
        ticker is unknown OR genuinely ambiguous (2+ sectors), unless
        `preferred_sectors` has an explicit override (data/watchlist.yaml).
        For actions that must get this right (recording a holding), use
        `resolve_sector` instead: it also checks dynamic /watch overrides and
        returns the candidate list so the caller can ask the user to pick."""
        t = ticker.upper()
        market_sector = self.speculative_market_sector(t)
        if market_sector:
            return market_sector
        if t in self.preferred_sectors:
            return self.preferred_sectors[t]
        candidates = self.sectors_of(t)
        if len(candidates) == 1:
            return candidates[0]
        if len(candidates) > 1:
            return None
        return self.dynamic_sectors.get(t)

    def register_dynamic_sector(self, ticker: str, sector: str) -> None:
        """Register discovery metadata for this process only.

        Static ambiguity and explicit watchlist preferences remain authoritative.
        """
        ticker = ticker.upper()
        if not self.sectors_of(ticker) and sector in self.target_allocations:
            self.dynamic_sectors[ticker] = sector

    def resolve_sector(self, ticker: str, conn=None) -> tuple[str | None, list[str]]:
        """Resolve a ticker's sector for actions that must get it right (e.g.
        recording a holding via /bought). Order: dynamic /watch override (if
        `conn` given) -> preferred_sectors override -> unambiguous static-
        watchlist match. Returns (sector_or_None, candidate_sectors) —
        candidates lets the caller build a "which one did you mean?" message
        when sector is None because of genuine ambiguity (2+ candidates)
        rather than an unknown ticker (0 candidates)."""
        t = ticker.upper()
        market_sector = self.speculative_market_sector(t)
        if market_sector:
            return market_sector, [market_sector]
        if conn is not None:
            from services import db
            row = db.get_watch_item(conn, t)
            if row is not None and row["sector"]:
                return row["sector"], [row["sector"]]
        if t in self.preferred_sectors:
            return self.preferred_sectors[t], self.sectors_of(t) or [self.preferred_sectors[t]]
        candidates = self.sectors_of(t)
        if len(candidates) == 1:
            return candidates[0], candidates
        return None, candidates

    def etf_tickers(self) -> set[str]:
        """All ETF tickers across the static watchlist (diversified baskets)."""
        out: set[str] = set()
        for entry in self.watchlist.values():
            if isinstance(entry, dict):
                for t in entry.get("etfs", []) or []:
                    out.add(str(t).upper())
        return out

    def sector_lead_ticker(self, sector: str) -> str | None:
        """First ETF (or stock) that represents a sector — used as its price proxy."""
        policy = self.core_strategy_cfg.get("sector_policies", {}).get(sector, {})
        configured_defaults = policy.get("core_default") or []
        if configured_defaults:
            return str(configured_defaults[0]).upper()
        entry = self.watchlist.get(sector)
        if not isinstance(entry, dict):
            return None
        etfs = entry.get("etfs") or []
        stocks = entry.get("stocks") or []
        if etfs:
            return str(etfs[0]).upper()
        if stocks:
            return str(stocks[0]).upper()
        return None

    def is_telegram_ready(self) -> bool:
        return bool(self.telegram_token) and self.allowed_chat_id is not None
