"""Whitelisted tokenized-commodity metadata and public read-only market data.

This module deliberately supports only assets declared in ``strategy.yaml``.
It never discovers contracts, submits orders, or treats a ticker symbol as an
asset identity.  That is important for tokenized assets, where a familiar
symbol can refer to unrelated contracts on different networks.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from app.config import CACHE_DIR
from services import technicals

log = logging.getLogger("tokenized_assets")


def config(cfg) -> dict[str, Any]:
    value = getattr(cfg, "tokenized_commodities_cfg", {})
    return value if isinstance(value, dict) else {}


def asset_config(cfg, ticker: str) -> dict[str, Any] | None:
    assets = config(cfg).get("assets", {})
    if not isinstance(assets, dict):
        return None
    value = assets.get(str(ticker).upper())
    return value if isinstance(value, dict) else None


def is_configured_asset(cfg, ticker: str) -> bool:
    return asset_config(cfg, ticker) is not None


def is_enabled_asset(cfg, ticker: str) -> bool:
    asset = asset_config(cfg, ticker)
    return bool(config(cfg).get("enabled", False) and asset and asset.get("enabled", False))


def enabled_tickers(cfg) -> list[str]:
    assets = config(cfg).get("assets", {})
    if not config(cfg).get("enabled", False) or not isinstance(assets, dict):
        return []
    return [str(ticker).upper() for ticker, value in assets.items()
            if isinstance(value, dict) and value.get("enabled", False)]


def sector_for(cfg, ticker: str) -> str | None:
    asset = asset_config(cfg, ticker)
    return str(asset.get("sector") or "").strip() if asset else None


def mode_for(cfg, ticker: str) -> str | None:
    asset = asset_config(cfg, ticker)
    return str(asset.get("mode") or "").strip().lower() if asset else None


def manual_trade_error(cfg, ticker: str) -> str | None:
    """Return a user-facing block reason, never an execution decision."""
    asset = asset_config(cfg, ticker)
    if asset is None:
        return None
    if not is_enabled_asset(cfg, ticker):
        reason = str(asset.get("disabled_reason") or "asset is not configured for live monitoring")
        return f"{str(ticker).upper()} is disabled: {reason}."
    if not asset.get("manual_trading_enabled", False):
        return f"{str(ticker).upper()} is monitoring-only and cannot be journaled as a trade yet."
    return None


def signal_rollout(cfg, ticker: str) -> str:
    asset = asset_config(cfg, ticker) or {}
    return str(asset.get("signal_rollout", "disabled")).lower()


def signal_allowed(cfg, ticker: str) -> bool:
    return signal_rollout(cfg, ticker) == "live"


def risk_overrides(cfg, ticker: str) -> dict[str, Any]:
    asset = asset_config(cfg, ticker) or {}
    value = asset.get("risk", {})
    return value if isinstance(value, dict) else {}


class TokenizedMarketData:
    """CoinGecko-backed, read-only price adapter for approved tokenized assets.

    CoinGecko gives a useful public reference price for monitoring, but not a
    venue-specific order book.  Consequently an asset in ``dry_run`` never
    becomes a live BUY signal merely because this adapter has a price.
    """

    def __init__(self, cfg, *, session=requests, cache_dir: Path = CACHE_DIR):
        self.cfg = cfg
        self.session = session
        self.cache_dir = Path(cache_dir) / "tokenized"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def supports(self, ticker: str) -> bool:
        return is_configured_asset(self.cfg, ticker)

    def get_quote(self, ticker: str, *, use_cache: bool = True):
        from services.prices import Quote

        ticker = ticker.upper()
        asset = asset_config(self.cfg, ticker)
        if asset is None:
            return None
        if not is_enabled_asset(self.cfg, ticker):
            return Quote(ticker=ticker, ok=False, source="tokenized_asset_disabled")
        market = asset.get("market_data", {}) if isinstance(asset.get("market_data"), dict) else {}
        if str(market.get("provider", "coingecko")).lower() != "coingecko":
            return Quote(ticker=ticker, ok=False, source="unsupported_tokenized_market_provider")
        coin_id = str(market.get("coingecko_id") or "").strip()
        if not coin_id:
            return Quote(ticker=ticker, ok=False, source="tokenized_asset_missing_market_id")

        try:
            spot = self._spot(coin_id, ticker, market, use_cache=use_cache)
            history = self._history(coin_id, ticker, market, use_cache=use_cache)
        except Exception as exc:
            log.info("tokenized market data failed for %s: %s", ticker, exc)
            return Quote(ticker=ticker, ok=False, source="coingecko")
        if spot is None:
            return Quote(ticker=ticker, ok=False, source="coingecko")

        closes = pd.Series(history.get("closes", {}), dtype="float64") if history else pd.Series(dtype="float64")
        if not closes.empty:
            closes.index = pd.to_datetime(closes.index)
            closes = closes.sort_index()
            ind = technicals.compute_all(closes)
        else:
            ind = {"price": None, "high_52w": None, "low_52w": None, "rsi": None,
                   "ma20": None, "ma50": None, "ma200": None, "drawdown_pct": None}

        price = float(spot["price"])
        high = ind.get("high_52w")
        drawdown = round((price / high - 1.0) * 100.0, 3) if high else None
        max_age = float(market.get("max_price_age_minutes", 5))
        age = spot["age_minutes"]
        return Quote(
            ticker=ticker, ok=True, source="coingecko", as_of=spot["fetched_at"],
            market_as_of=spot["market_as_of"], source_checked_at=spot["fetched_at"],
            feed="coingecko_spot", is_realtime=age is not None and age <= max_age,
            data_age_minutes=age, price=price, high_52w=high, low_52w=ind.get("low_52w"),
            rsi=ind.get("rsi"), ma20=ind.get("ma20"), ma50=ind.get("ma50"),
            ma200=ind.get("ma200"), drawdown_pct=drawdown, forward_pe=None, beta=None,
            volume=None, avg_volume_20d=None, volume_ratio=None, avg_dollar_volume=None,
        )

    def _spot(self, coin_id: str, ticker: str, market: dict[str, Any], *, use_cache: bool) -> dict[str, Any] | None:
        path = self.cache_dir / f"{ticker}_spot.json"
        ttl = timedelta(seconds=max(int(market.get("spot_cache_seconds", 60)), 0))
        cached = self._load(path, ttl) if use_cache else None
        if cached:
            return cached
        response = self.session.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": coin_id, "vs_currencies": "usd", "include_last_updated_at": "true"},
            timeout=15,
        )
        response.raise_for_status()
        item = response.json().get(coin_id) or {}
        price = item.get("usd")
        if price is None:
            return None
        now = datetime.now(timezone.utc)
        updated = item.get("last_updated_at")
        market_at = (datetime.fromtimestamp(float(updated), tz=timezone.utc)
                     if updated else now)
        payload = {"price": float(price), "fetched_at": now.isoformat(timespec="seconds"),
                   "market_as_of": market_at.isoformat(timespec="seconds"),
                   "age_minutes": max((now - market_at).total_seconds() / 60.0, 0.0)}
        self._save(path, payload)
        return payload

    def _history(self, coin_id: str, ticker: str, market: dict[str, Any], *, use_cache: bool) -> dict[str, Any] | None:
        path = self.cache_dir / f"{ticker}_history.json"
        ttl = timedelta(hours=max(float(market.get("history_cache_hours", 6)), 0.0))
        cached = self._load(path, ttl) if use_cache else None
        if cached:
            return cached
        days = max(int(market.get("history_days", 365)), 30)
        response = self.session.get(
            f"https://api.coingecko.com/api/v3/coins/{coin_id}/market_chart",
            params={"vs_currency": "usd", "days": days, "interval": "daily"}, timeout=20,
        )
        response.raise_for_status()
        prices = response.json().get("prices") or []
        closes: dict[str, float] = {}
        for timestamp, value in prices:
            day = datetime.fromtimestamp(float(timestamp) / 1000.0, tz=timezone.utc).date().isoformat()
            closes[day] = float(value)
        payload = {"fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "closes": closes}
        self._save(path, payload)
        return payload

    @staticmethod
    def _load(path: Path, ttl: timedelta) -> dict[str, Any] | None:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            fetched = datetime.fromisoformat(payload["fetched_at"])
            if fetched.tzinfo is None:
                fetched = fetched.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) - fetched <= ttl:
                return payload
        except Exception:
            return None
        return None

    @staticmethod
    def _save(path: Path, payload: dict[str, Any]) -> None:
        try:
            path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError as exc:
            log.info("tokenized market cache write failed: %s", exc)
