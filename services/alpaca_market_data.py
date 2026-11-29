"""Small, read-only Alpaca Market Data client shared by data pipelines.

The paper trading endpoint is intentionally *not* used here.  This module
only reaches Alpaca's market-data host and makes provider failures explicit to
callers so that their existing independent fallbacks can take over.
"""
from __future__ import annotations

from typing import Any

import requests


DEFAULT_DATA_BASE_URL = "https://data.alpaca.markets"


def configured(cfg: Any) -> bool:
    return bool(
        getattr(cfg, "alpaca_api_key", "")
        and getattr(cfg, "alpaca_api_secret", "")
    )


def data_base_url(cfg: Any) -> str:
    return str(
        getattr(cfg, "alpaca_data_base_url", "") or DEFAULT_DATA_BASE_URL
    ).rstrip("/")


def feed(cfg: Any, settings: dict[str, Any] | None = None) -> str:
    settings = settings or {}
    return str(
        settings.get("alpaca_feed")
        or getattr(cfg, "alpaca_feed", "")
        or "iex"
    ).strip().lower()


def headers(cfg: Any) -> dict[str, str]:
    """Authentication headers only; callers must never log their values."""
    return {
        "APCA-API-KEY-ID": str(getattr(cfg, "alpaca_api_key", "")),
        "APCA-API-SECRET-KEY": str(getattr(cfg, "alpaca_api_secret", "")),
    }


def get_json(
    cfg: Any,
    path: str,
    *,
    params: dict[str, Any] | None = None,
    session: Any = requests,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Perform one authenticated, read-only Market Data request.

    Errors deliberately propagate to the provider adapter, which records a
    safe health status and uses its configured fallback.  Keeping that choice
    outside this client avoids silently treating unavailable data as fresh.
    """
    if not configured(cfg):
        raise RuntimeError("Alpaca market-data credentials are not configured")
    response = session.get(
        f"{data_base_url(cfg)}/{path.lstrip('/')}",
        headers=headers(cfg),
        params=params or {},
        timeout=max(float(timeout), 1.0),
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Alpaca returned a non-object JSON payload")
    return payload
