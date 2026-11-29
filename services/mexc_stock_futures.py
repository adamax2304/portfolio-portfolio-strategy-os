"""MEXC stock-futures execution-universe and execution-quality adapter.

Analytical price levels and confirmations come from external underlying-equity
data. MEXC data is used only to check manual execution conditions. Legacy
contract-OHLC setup helpers fail closed under the production source policy.
No account credentials or order endpoints are used here.
"""
from __future__ import annotations

from copy import copy
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from services import db
from services.prices import Quote

log = logging.getLogger("mexc_stock_futures")

PREFIX = "MEXC:"
LEGACY_BASE_URL = "https://contract.mexc.com/api/v1/contract"
DEFAULT_BASE_URL = "https://api.mexc.com/api/v1/contract"
ANALYSIS_SOURCE_POLICY = "external_underlying_only"
OFFSESSION_ANALYSIS_POLICY = "mexc_offsession_15m_1h_only"

# MEXC sometimes publishes a brand/product name rather than the symbol used
# by the external market-data providers. These defaults keep the source of
# truth explicit and can be extended in strategy.yaml without a code change.
DEFAULT_EXTERNAL_SYMBOL_ALIASES = {
    "TSMC": "TSM",
    "ABB": "ABBN.SW",
    "ADVANTEST": "6857.T",
    "BRKB": "BRK-B",
    # MEXC uses company abbreviations for several Asian listings.  External
    # analysis must use the actual Yahoo/exchange symbol, never the venue
    # marketing label as though it were a US ticker.
    "AVC": "3017.TW",
    "ASE": "3711.TW",
    "TUC": "6274.TWO",
    "YAGEO": "2327.TW",
    "FANUC": "6954.T",
    "MELCO": "6503.T",
    "SMIC": "0981.HK",
    "AKESO": "9926.HK",
    "SAMSUNG": "005930.KS",
    "SKHYNIX": "000660.KS",
    "HYUNDAI": "005380.KS",
    "XIAOMI": "1810.HK",
    "ZHIPU": "2513.HK",
    "GIGADEV": "603986.SS",
    "HANMI": "042700.KS",
    "HITACHI": "6501.T",
    "KIOXIA": "285A.T",
    "KUAISHOU": "1024.HK",
    "LASERTEC": "6920.T",
    "MEITUAN": "3690.HK",
    "MINIMAX": "0100.HK",
    "MURATA": "6981.T",
    "FUJIKURA": "5803.T",
    "FURUKAWA": "5801.T",
    "DISCO": "6146.T",
    "IBIDEN": "4062.T",
    "KEYENCE": "6861.T",
    "NEC": "6701.T",
    "NAVER": "035420.KS",
    "NINTENDO": "7974.T",
    "PANASONIC": "6752.T",
    "POPMART": "9992.HK",
    "RECRUIT": "6098.T",
    "RENESAS": "6723.T",
    "SAMSUNGEM": "009150.KS",
    "SKSQUARE": "402340.KS",
    "SOFTBANK": "9984.T",
    "SUMIELEC": "5802.T",
    "TENCENT": "0700.HK",
    "TOKYOEL": "8035.T",
    "TOYOTA": "7203.T",
    "ZHONGJI": "300308.SZ",
}
DEFAULT_UNSUPPORTED_EXTERNAL_UNDERLYINGS = {
    "CYBR", "CXMT", "ENFLAME", "MOONSHOT", "MITSUBISHI", "SHEIN",
    "OURA", "YMTC",
}


def is_mexc_stock_future(ticker: str) -> bool:
    return str(ticker or "").upper().startswith(PREFIX)


def symbol_from_ticker(ticker: str) -> str:
    value = str(ticker or "").upper()
    return value[len(PREFIX):] if value.startswith(PREFIX) else value


def ticker_from_symbol(symbol: str) -> str:
    return f"{PREFIX}{str(symbol).upper()}"


def underlying_from_symbol(symbol: str) -> str:
    """Best-effort equity symbol used exclusively with external providers."""
    base = str(symbol or "").upper().split("_", 1)[0]
    return base[:-5] if base.endswith("STOCK") else base


def _external_symbol_aliases(cfg=None) -> dict[str, str]:
    aliases = dict(DEFAULT_EXTERNAL_SYMBOL_ALIASES)
    if cfg is not None:
        configured = _cfg(cfg).get("external_symbol_aliases", {}) or {}
        aliases.update({
            str(source).upper(): str(target).upper()
            for source, target in configured.items()
            if source and target
        })
    return aliases


def _normalize_underlying(value: Any, symbol: str, *, cfg=None) -> str:
    candidate = str(value or "").upper()
    if candidate.endswith("STOCK"):
        candidate = candidate[:-5]
    candidate = candidate or underlying_from_symbol(symbol)
    return _external_symbol_aliases(cfg).get(candidate, candidate)


def _is_individual_equity_contract(item: dict[str, Any]) -> bool:
    """Reject ETF/index and pre-IPO products despite MEXC's STOCK label."""
    plates = {str(value).lower() for value in (item.get("conceptPlate") or [])}
    return not any(
        "stockindex" in plate or "-etf" in plate or "preipo" in plate
        for plate in plates
    )


def underlying_from_ticker(ticker: str) -> str:
    return _normalize_underlying(None, symbol_from_ticker(ticker))


def calendar_ticker_for_ticker(ticker: str) -> str | None:
    """Return a conservative US-style symbol for external calendar research."""
    underlying = underlying_from_ticker(ticker)
    return underlying if underlying.isalpha() and 1 <= len(underlying) <= 5 else None


def _cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "mexc_stock_futures_cfg", {})
    return value if isinstance(value, dict) else {}


def _base_url(cfg) -> str:
    configured = str(_cfg(cfg).get("base_url") or DEFAULT_BASE_URL).rstrip("/")
    if configured == LEGACY_BASE_URL:
        log.warning("Replacing retired MEXC contract API domain with %s", DEFAULT_BASE_URL)
        return DEFAULT_BASE_URL
    return configured


def _offsession_base_urls(cfg) -> list[str]:
    """Return bounded public endpoints for the off-session monitor.

    MEXC's two public contract hostnames have had intermittent regional
    availability.  The regular execution policy remains unchanged; only this
    explicit off-session market-data lane retries once on the alternative
    public hostname.
    """
    settings = _cfg(cfg).get("offsession_spec", {}) or {}
    configured = settings.get("base_urls") or [_base_url(cfg), LEGACY_BASE_URL]
    urls: list[str] = []
    for value in configured:
        url = str(value or "").rstrip("/")
        if url and url not in urls:
            urls.append(url)
    return urls or [DEFAULT_BASE_URL, LEGACY_BASE_URL]


def _get_json(url: str, *, session=requests, timeout: int = 20) -> dict[str, Any]:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not payload.get("success", False):
        raise RuntimeError(f"MEXC returned code={payload.get('code')}")
    return payload


def _get_json_with_fallback(cfg, path: str, *, session=requests,
                            timeout: int = 5) -> tuple[dict[str, Any], str]:
    """Fetch one public MEXC resource with one bounded hostname fallback."""
    failures: list[str] = []
    for base_url in _offsession_base_urls(cfg):
        try:
            return _get_json(f"{base_url}{path}", session=session, timeout=timeout), base_url
        except Exception as exc:  # network/provider failures are diagnostic data
            failures.append(f"{base_url}: {exc}")
    raise RuntimeError("MEXC public endpoints unavailable: " + " | ".join(failures))


def _positive(value: Any, *, allow_zero: bool = False) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 or (allow_zero and result == 0) else None


def _finite(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _market_data(payload: dict[str, Any]) -> dict[str, Any]:
    value = payload.get("data", payload)
    if isinstance(value, list):
        return value[0] if value and isinstance(value[0], dict) else {}
    return value if isinstance(value, dict) else {}


def fetch_execution_quality(cfg, ticker: str, underlying_price: float | None, *,
                            position_usd: float = 0.0, contract_size: float | None = None,
                            session=requests, now: datetime | None = None) -> dict[str, Any]:
    """Return the configured manual-execution preflight for a stock contract.

    No API key is used and no order endpoint exists in this path. The result is
    deliberately excluded from analytical scoring.

    ``external_underlying`` is intentionally a separate policy, rather than a
    silent fallback after a failed MEXC request.  It is for small, manual stock
    futures trades where MEXC is the execution venue only and the public
    contract endpoint is regionally unavailable.  Price levels and activation
    then remain tied to the fresh, liquid underlying market; the Telegram
    action makes the required manual MEXC price check explicit.
    """
    symbol = symbol_from_ticker(ticker)
    settings = _cfg(cfg).get("execution_quality", {}) or {}
    if not is_mexc_stock_future(ticker):
        return {"status": "NOT_APPLICABLE", "activation_allowed": True, "reasons": []}
    if not settings.get("enabled", True):
        return {
            "status": "UNAVAILABLE", "activation_allowed": False,
            "reasons": ["MEXC execution-quality checks are disabled"],
        }
    checked = now or datetime.now(timezone.utc)
    if checked.tzinfo is None:
        checked = checked.replace(tzinfo=timezone.utc)
    underlying = _positive(underlying_price)
    activation_price_source = str(
        settings.get("activation_price_source", "contract_verified")
    ).strip().lower()
    if activation_price_source == "external_underlying":
        reason = (
            "fresh external underlying price unavailable"
            if underlying is None else None
        )
        return {
            "status": "EXTERNAL_UNDERLYING" if reason is None else "UNAVAILABLE",
            "activation_allowed": reason is None,
            "symbol": symbol,
            "checked_at": checked.isoformat(timespec="seconds"),
            "timestamp": None,
            "age_seconds": None,
            "last": None,
            "mark": None,
            "index": None,
            "bid": None,
            "ask": None,
            "spread_pct": None,
            "basis_pct": None,
            "mark_last_divergence_pct": None,
            "volume24": None,
            "open_interest": None,
            "funding_rate": None,
            "depth_checked": False,
            "bid_depth_usd": None,
            "ask_depth_usd": None,
            "contract_size": _positive(contract_size) or 1.0,
            "reasons": [reason] if reason else [],
            "warnings": [
                "MEXC contract quote is not used for activation; "
                "confirm the displayed contract price manually before ordering"
            ],
            "price_source": "external_underlying",
            "reference_price": underlying,
            "analysis_policy": ANALYSIS_SOURCE_POLICY,
        }
    check_depth = bool(settings.get("check_depth", False))
    try:
        ticker_payload = _get_json(
            f"{_base_url(cfg)}/ticker?symbol={symbol}", session=session,
            timeout=int(settings.get("timeout_seconds", 10)),
        )
        depth_payload = (
            _get_json(
                f"{_base_url(cfg)}/depth/{symbol}?limit={int(settings.get('depth_levels', 20))}",
                session=session, timeout=int(settings.get("timeout_seconds", 10)),
            )
            if check_depth else {"data": {}}
        )
        ticker_data = _market_data(ticker_payload)
        depth_data = _market_data(depth_payload)
    except Exception as exc:
        return {
            "status": "UNAVAILABLE", "activation_allowed": False,
            "symbol": symbol, "checked_at": checked.isoformat(timespec="seconds"),
            "reasons": [f"MEXC execution data unavailable: {exc}"],
        }

    last = _positive(ticker_data.get("lastPrice"))
    mark = _positive(ticker_data.get("fairPrice"))
    index = _positive(ticker_data.get("indexPrice"))
    bid = _positive(ticker_data.get("bid1"))
    ask = _positive(ticker_data.get("ask1"))
    volume24 = _positive(ticker_data.get("volume24"), allow_zero=True)
    open_interest = _positive(ticker_data.get("holdVol"), allow_zero=True)
    funding = _finite(ticker_data.get("fundingRate"))
    timestamp_ms = _positive(ticker_data.get("timestamp"))
    age_seconds = (
        max(0.0, checked.timestamp() - timestamp_ms / 1000.0)
        if timestamp_ms is not None else None
    )
    midpoint = (bid + ask) / 2.0 if bid is not None and ask is not None else None
    spread_pct = (
        (ask - bid) / midpoint * 100.0
        if midpoint is not None and midpoint > 0 and ask >= bid else None
    )
    reference = mark or index or last
    basis_pct = (
        (reference / underlying - 1.0) * 100.0
        if reference is not None and underlying is not None else None
    )
    mark_last_divergence_pct = (
        abs(mark / last - 1.0) * 100.0
        if mark is not None and last is not None else None
    )
    size = _positive(contract_size) or 1.0
    depth_band_pct = float(settings.get("depth_band_pct", 1.0))
    bid_depth_usd: float | None = 0.0 if check_depth else None
    ask_depth_usd: float | None = 0.0 if check_depth else None
    if check_depth:
        for side_name, side in (("bid", depth_data.get("bids")), ("ask", depth_data.get("asks"))):
            for level in side or []:
                if not isinstance(level, (list, tuple)) or len(level) < 2:
                    continue
                price, quantity = _positive(level[0]), _positive(level[1], allow_zero=True)
                if price is None or quantity is None or reference is None:
                    continue
                distance = abs(price / reference - 1.0) * 100.0
                if distance <= depth_band_pct:
                    notional = price * quantity * size
                    if side_name == "bid":
                        bid_depth_usd += notional
                    else:
                        ask_depth_usd += notional
    reasons: list[str] = []
    warnings: list[str] = []
    max_age = float(settings.get("max_age_seconds", 30))
    if age_seconds is None:
        reasons.append("contract timestamp unavailable")
    elif age_seconds > max_age:
        reasons.append(f"contract quote is stale ({age_seconds:.0f}s > {max_age:g}s)")
    if underlying is None:
        reasons.append("fresh underlying price unavailable")
    if basis_pct is None:
        reasons.append("underlying-contract basis unavailable")
    elif abs(basis_pct) > float(settings.get("max_abs_basis_pct", 2.0)):
        reasons.append(f"basis {basis_pct:+.2f}% exceeds limit")
    max_spread = float(settings.get("max_spread_pct", 0.75))
    activation_reasons: list[str] = []
    if spread_pct is None:
        activation_reasons.append("contract spread unavailable")
    elif max_spread > 0 and spread_pct > max_spread:
        activation_reasons.append(f"spread {spread_pct:.2f}% exceeds limit {max_spread:.2f}%")
    if mark_last_divergence_pct is None:
        reasons.append("mark/last divergence unavailable")
    elif mark_last_divergence_pct > float(settings.get("max_mark_last_divergence_pct", 1.0)):
        reasons.append(f"mark/last divergence {mark_last_divergence_pct:.2f}% exceeds limit")
    if check_depth:
        minimum = max(
            float(settings.get("min_depth_usd", 0.0)),
            max(float(position_usd or 0.0), 0.0)
            * float(settings.get("position_depth_multiple", 0.0)),
        )
        if bid_depth_usd < minimum or ask_depth_usd < minimum:
            warnings.append(
                f"depth informational only (bid ${bid_depth_usd:.0f}, ask ${ask_depth_usd:.0f}, "
                f"reference ${minimum:.0f})"
            )
    else:
        warnings.append("order-book depth check disabled for small manual orders")
    # A sparse public order book should not delete a valid technical idea.
    # Last/mark and the independent basis/age checks are the hard execution
    # integrity inputs; bid/ask are displayed as manual-review context.
    required = {"last": last, "mark": mark}
    for name, value in required.items():
        if value is None:
            reasons.append(f"{name} unavailable")
    for name, value in {
        "volume24": volume24, "open_interest": open_interest, "funding_rate": funding,
    }.items():
        if value is None:
            warnings.append(f"{name} unavailable (informational only)")
    status = "PASS" if not reasons else ("UNAVAILABLE" if any(
        "unavailable" in reason for reason in reasons
    ) else "BLOCKED")
    return {
        "status": status,
        # Quote usability keeps discovery/research observable. Delivery and
        # activation additionally require a two-sided spread inside the
        # configured limit. Volume, turnover, OI and depth remain informational.
        "quote_usable": status == "PASS",
        "delivery_allowed": status == "PASS" and not activation_reasons,
        "activation_allowed": status == "PASS" and not activation_reasons,
        "symbol": symbol, "checked_at": checked.isoformat(timespec="seconds"),
        "timestamp": int(timestamp_ms) if timestamp_ms is not None else None,
        "age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
        "last": last, "mark": mark, "index": index, "bid": bid, "ask": ask,
        "spread_pct": round(spread_pct, 4) if spread_pct is not None else None,
        "basis_pct": round(basis_pct, 4) if basis_pct is not None else None,
        "mark_last_divergence_pct": (
            round(mark_last_divergence_pct, 4)
            if mark_last_divergence_pct is not None else None
        ),
        "volume24": volume24, "open_interest": open_interest,
        "funding_rate": funding,
        "depth_checked": check_depth,
        "bid_depth_usd": round(bid_depth_usd, 2) if bid_depth_usd is not None else None,
        "ask_depth_usd": round(ask_depth_usd, 2) if ask_depth_usd is not None else None,
        "contract_size": size,
        "reasons": list(dict.fromkeys(reasons)),
        "activation_reasons": list(dict.fromkeys(activation_reasons)),
        "warnings": list(dict.fromkeys(warnings)),
        "analysis_policy": ANALYSIS_SOURCE_POLICY,
    }


def _offsession_settings(cfg) -> dict[str, Any]:
    settings = _cfg(cfg).get("offsession_spec", {}) or {}
    return settings if isinstance(settings, dict) else {}


def _timestamp_index(values: Any) -> pd.DatetimeIndex:
    raw = pd.to_numeric(pd.Series(values or []), errors="coerce").dropna()
    if raw.empty:
        return pd.DatetimeIndex([], tz="UTC")
    unit = "ms" if float(raw.abs().max()) > 10_000_000_000 else "s"
    return pd.DatetimeIndex(pd.to_datetime(raw.astype("int64"), unit=unit, utc=True))


def kline_frame_from_payload(payload: dict[str, Any]) -> pd.DataFrame:
    """Normalize the public MEXC kline response without inferring metrics.

    MEXC's public contract endpoint has returned both named arrays and a list
    of rows across deployments.  We accept those documented shapes only and
    reject malformed/misaligned arrays rather than manufacturing bars.
    """
    data = payload.get("data", payload)
    if isinstance(data, dict):
        timestamps = data.get("time") or data.get("timestamp") or data.get("timestamps")
        required_fields = {
            "Open": data.get("open"), "High": data.get("high"),
            "Low": data.get("low"), "Close": data.get("close"),
        }
        index = _timestamp_index(timestamps)
        if not len(index) or any(len(value or []) != len(index) for value in required_fields.values()):
            return pd.DataFrame()
        fields = dict(required_fields)
        # Volume/turnover are intentionally not an entry gate in this lane.
        # Preserve them if supplied, otherwise retain an explicit empty column.
        for field, value in {
            "Volume": data.get("vol") or data.get("volume"),
            "Amount": data.get("amount"),
        }.items():
            fields[field] = value if len(value or []) == len(index) else [None] * len(index)
        frame = pd.DataFrame(fields, index=index)
    elif isinstance(data, list):
        rows: list[dict[str, Any]] = []
        for value in data:
            if isinstance(value, dict):
                rows.append({
                    "time": value.get("time", value.get("timestamp")),
                    "Open": value.get("open"), "High": value.get("high"),
                    "Low": value.get("low"), "Close": value.get("close"),
                    "Volume": value.get("vol", value.get("volume")),
                    "Amount": value.get("amount"),
                })
            elif isinstance(value, (list, tuple)) and len(value) >= 6:
                rows.append({
                    "time": value[0], "Open": value[1], "High": value[2],
                    "Low": value[3], "Close": value[4], "Volume": value[5],
                    "Amount": value[6] if len(value) > 6 else None,
                })
        if not rows:
            return pd.DataFrame()
        index = _timestamp_index([row.pop("time", None) for row in rows])
        if len(index) != len(rows):
            return pd.DataFrame()
        frame = pd.DataFrame(rows, index=index)
    else:
        return pd.DataFrame()
    for field in ("Open", "High", "Low", "Close", "Volume", "Amount"):
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
    frame = frame[(frame["High"] >= frame["Low"]) & (frame["Close"] > 0)]
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def fetch_offsession_ohlcv(cfg, ticker: str, interval: str, *,
                           now: datetime | None = None,
                           session=requests) -> dict[str, Any]:
    """Fetch a bounded MEXC chart solely for off-session confirmation."""
    if not is_mexc_stock_future(ticker):
        return {"status": "NOT_APPLICABLE", "frame": pd.DataFrame()}
    settings = _offsession_settings(cfg)
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    point = point.astimezone(timezone.utc)
    lookback_hours = max(int(settings.get("kline_lookback_hours", 48)), 4)
    timeout = max(int(settings.get("timeout_seconds", 5)), 1)
    symbol = symbol_from_ticker(ticker)
    path = (
        f"/kline/{symbol}?interval={interval}"
        f"&start={int((point - timedelta(hours=lookback_hours)).timestamp())}"
        f"&end={int(point.timestamp())}"
    )
    try:
        payload, base_url = _get_json_with_fallback(
            cfg, path, session=session, timeout=timeout
        )
        frame = kline_frame_from_payload(payload)
        if frame.empty:
            return {
                "status": "UNAVAILABLE", "frame": frame, "symbol": symbol,
                "interval": interval, "reasons": ["MEXC kline response had no valid bars"],
            }
        return {
            "status": "PASS", "frame": frame, "symbol": symbol,
            "interval": interval, "source_url": base_url + path,
            "analysis_policy": OFFSESSION_ANALYSIS_POLICY,
        }
    except Exception as exc:
        return {
            "status": "UNAVAILABLE", "frame": pd.DataFrame(), "symbol": symbol,
            "interval": interval, "reasons": [f"MEXC {interval} bars unavailable: {exc}"],
        }


def fetch_offsession_market_quality(cfg, ticker: str, *,
                                    now: datetime | None = None,
                                    session=requests) -> dict[str, Any]:
    """Validate MEXC's current quote without any volume/depth gate.

    The underlying equity may be closed, so underlying basis is intentionally
    not measured here.  A fresh two-sided contract quote and a bounded
    fair-price/last divergence are the required execution checks.
    """
    if not is_mexc_stock_future(ticker):
        return {"status": "NOT_APPLICABLE", "activation_allowed": False, "reasons": []}
    settings = _offsession_settings(cfg)
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    point = point.astimezone(timezone.utc)
    symbol = symbol_from_ticker(ticker)
    try:
        payload, base_url = _get_json_with_fallback(
            cfg, f"/ticker?symbol={symbol}", session=session,
            timeout=max(int(settings.get("timeout_seconds", 5)), 1),
        )
        data = _market_data(payload)
    except Exception as exc:
        return {
            "status": "UNAVAILABLE", "activation_allowed": False, "symbol": symbol,
            "checked_at": point.isoformat(timespec="seconds"),
            "reasons": [f"MEXC off-session quote unavailable: {exc}"],
        }
    last = _positive(data.get("lastPrice"))
    fair = _positive(data.get("fairPrice"))
    bid = _positive(data.get("bid1"))
    ask = _positive(data.get("ask1"))
    timestamp_ms = _positive(data.get("timestamp"))
    age_seconds = (
        max(0.0, point.timestamp() - timestamp_ms / 1000.0)
        if timestamp_ms is not None else None
    )
    midpoint = (bid + ask) / 2.0 if bid is not None and ask is not None else None
    spread_pct = (
        (ask - bid) / midpoint * 100.0
        if midpoint is not None and midpoint > 0 and ask >= bid else None
    )
    fair_last_divergence_pct = (
        abs(fair / last - 1.0) * 100.0
        if fair is not None and last is not None else None
    )
    reasons: list[str] = []
    warnings: list[str] = []
    # A two-sided book and its spread are useful execution context, but they
    # are not a discovery or WARM-WATCH veto. MEXC's public book is sometimes
    # sparse even when the contract keeps printing valid prices. Freshness and
    # fair-price coherence are the hard data-integrity checks here.
    for field, value in {"last": last, "fair price": fair}.items():
        if value is None:
            reasons.append(f"{field} unavailable")
    max_age = float(settings.get("max_quote_age_seconds", 45))
    if age_seconds is None:
        reasons.append("contract timestamp unavailable")
    elif age_seconds > max_age:
        reasons.append(f"contract quote is stale ({age_seconds:.0f}s > {max_age:g}s)")
    max_spread = float(settings.get("max_spread_pct", 0.75))
    activation_reasons: list[str] = []
    if spread_pct is None:
        activation_reasons.append("contract spread unavailable")
    elif max_spread > 0 and spread_pct > max_spread:
        activation_reasons.append(f"spread {spread_pct:.2f}% exceeds limit {max_spread:.2f}%")
    max_divergence = float(settings.get("max_fair_last_divergence_pct", 1.0))
    if fair_last_divergence_pct is None:
        reasons.append("fair-price/last divergence unavailable")
    elif fair_last_divergence_pct > max_divergence:
        reasons.append(
            f"fair-price/last divergence {fair_last_divergence_pct:.2f}% exceeds limit"
        )
    # Explicitly informational: the requested off-session lane does not reject
    # a contract because of volume, turnover, open interest, or depth.
    for name in ("amount24", "volume24", "holdVol"):
        if _positive(data.get(name), allow_zero=True) is None:
            warnings.append(f"{name} unavailable (informational only)")
    status = "PASS" if not reasons else (
        "UNAVAILABLE" if any("unavailable" in reason for reason in reasons) else "BLOCKED"
    )
    return {
        "status": status,
        "quote_usable": status == "PASS",
        "delivery_allowed": status == "PASS" and not activation_reasons,
        "activation_allowed": status == "PASS" and not activation_reasons,
        "symbol": symbol,
        "checked_at": point.isoformat(timespec="seconds"), "source_url": base_url,
        "timestamp": int(timestamp_ms) if timestamp_ms is not None else None,
        "age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
        "last": last, "fair": fair, "bid": bid, "ask": ask,
        "spread_pct": round(spread_pct, 4) if spread_pct is not None else None,
        "fair_last_divergence_pct": (
            round(fair_last_divergence_pct, 4)
            if fair_last_divergence_pct is not None else None
        ),
        "amount24": _positive(data.get("amount24"), allow_zero=True),
        "volume24": _positive(data.get("volume24"), allow_zero=True),
        "open_interest": _positive(data.get("holdVol"), allow_zero=True),
        "reasons": list(dict.fromkeys(reasons)),
        "activation_reasons": list(dict.fromkeys(activation_reasons)),
        "warnings": list(dict.fromkeys(warnings)),
        "analysis_policy": OFFSESSION_ANALYSIS_POLICY,
    }


def _closed_bars(frame: pd.DataFrame, *, now: datetime, interval_minutes: int) -> pd.DataFrame:
    if frame.empty:
        return frame
    point = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    closes_at = frame.index + pd.Timedelta(minutes=interval_minutes)
    return frame.loc[closes_at <= point].copy()


def build_offsession_breakout_setup(cfg, ticker: str, *, now: datetime | None = None,
                                    direction: str = "long", session=requests) -> dict[str, Any]:
    """Legacy contract-OHLC breakout helper, disabled by source policy.

    The direction is explicit rather than inferred from a stale prior signal.
    Longs require closed bars above a fresh range high; shorts require the
    mirror image below a fresh range low. Both remain conditional watches
    until their separate agent/event gates and live execution checks pass.
    """
    if _cfg(cfg).get("analysis_source_policy", ANALYSIS_SOURCE_POLICY) == ANALYSIS_SOURCE_POLICY:
        return {"status": "UNAVAILABLE", "ready": False,
                "reasons": ["MEXC contract OHLC cannot define underlying equity levels"]}
    settings = _offsession_settings(cfg)
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    point = point.astimezone(timezone.utc)
    fifteen = fetch_offsession_ohlcv(cfg, ticker, "Min15", now=point, session=session)
    hourly = fetch_offsession_ohlcv(cfg, ticker, "Min60", now=point, session=session)
    if fifteen.get("status") != "PASS" or hourly.get("status") != "PASS":
        reasons = list(fifteen.get("reasons") or []) + list(hourly.get("reasons") or [])
        return {"status": "UNAVAILABLE", "ready": False, "reasons": reasons}
    bars15 = _closed_bars(fifteen["frame"], now=point, interval_minutes=15)
    bars1h = _closed_bars(hourly["frame"], now=point, interval_minutes=60)
    direction = str(direction or "long").lower()
    if direction not in {"long", "short"}:
        return {"status": "UNAVAILABLE", "ready": False, "reasons": ["invalid off-session direction"]}
    confirmations = max(int(settings.get("confirmation_bars", 2)), 2)
    lookback = max(int(settings.get("breakout_lookback_15m_bars", 8)), 2)
    if len(bars15) < lookback + confirmations or len(bars1h) < 2:
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": ["insufficient closed MEXC 15m/1h bars for fresh levels"],
        }
    last_closed_at = bars15.index[-1] + pd.Timedelta(minutes=15)
    age_minutes = max(0.0, (point - last_closed_at).total_seconds() / 60.0)
    max_age = float(settings.get("max_bar_age_minutes", 20))
    if age_minutes > max_age:
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": [f"latest closed MEXC 15m bar is stale ({age_minutes:.1f}m > {max_age:g}m)"],
        }
    reference = bars15.iloc[-(lookback + confirmations):-confirmations]
    confirmed = bars15.tail(confirmations)
    breakout_level = float(reference["High"].max())
    breakdown_level = float(reference["Low"].min())
    confirmation_closes = [float(value) for value in confirmed["Close"].tolist()]
    held_through_trigger = (
        all(value > breakout_level for value in confirmation_closes)
        if direction == "long" else
        all(value < breakdown_level for value in confirmation_closes)
    )
    trigger_level = breakout_level if direction == "long" else breakdown_level
    current_price = confirmation_closes[-1]
    extension_pct = (
        (current_price / trigger_level - 1.0) * 100.0
        if direction == "long" else
        (trigger_level / current_price - 1.0) * 100.0
    )
    max_extension = float(settings.get("max_breakout_extension_pct", 4.0))
    last_two_hourly = bars1h.tail(2)["Close"].tolist()
    trend_1h = "up" if last_two_hourly[-1] > last_two_hourly[-2] else (
        "down" if last_two_hourly[-1] < last_two_hourly[-2] else "flat"
    )
    # The 1h range/trend is fresh context, not a default veto.  The actual
    # trigger remains the requested two closed 15m candles above the level.
    require_non_down = bool(settings.get("require_1h_non_down", False))
    reasons: list[str] = []
    if not held_through_trigger:
        verb = "above" if direction == "long" else "below"
        kind = "breakout" if direction == "long" else "breakdown"
        reasons.append(
            f"two closed MEXC 15m candles have not held {verb} the fresh {kind} level"
        )
    if extension_pct > max_extension:
        reasons.append(f"breakout extension {extension_pct:.2f}% exceeds limit")
    if require_non_down and (
            (direction == "long" and trend_1h == "down")
            or (direction == "short" and trend_1h == "up")):
        reasons.append(f"fresh MEXC 1h trend conflicts with {direction} direction")
    support_level = float(confirmed["Low"].min())
    resistance_level = float(confirmed["High"].max())
    hourly_range = bars1h.tail(min(len(bars1h), 4))
    return {
        "status": "PASS" if not reasons else "WAIT", "ready": not reasons,
        "direction": direction, "price": current_price,
        "trigger_level": trigger_level,
        "breakout_level": breakout_level, "breakdown_level": breakdown_level,
        "support_level": support_level, "resistance_level": resistance_level,
        "confirmation_closes": confirmation_closes,
        "confirmation_bars": confirmations, "trend_1h": trend_1h,
        "resistance_1h": float(hourly_range["High"].max()),
        "support_1h": float(hourly_range["Low"].min()),
        "extension_pct": round(extension_pct, 4), "last_closed_at": last_closed_at.isoformat(),
        "bar_age_minutes": round(age_minutes, 2), "reasons": reasons,
        "analysis_policy": OFFSESSION_ANALYSIS_POLICY,
    }


def build_offsession_trade_plan(cfg, setup: dict[str, Any], *,
                                entry_price: float | None = None,
                                direction: str | None = None) -> dict[str, Any]:
    """Build a structural plan from fresh MEXC off-session levels.

    This function only turns existing 15m/1h evidence into coherent levels.
    It does not rank contracts, validate an event, allocate capital, or submit
    an order. A pending breakout can use the breakout level as a planned entry;
    activation always rebuilds the plan from fresh bars.
    """
    price = _positive(entry_price) or _positive(setup.get("price"))
    direction = str(direction or setup.get("direction") or "long").lower()
    if direction not in {"long", "short"}:
        return {"valid": False, "reason": "fresh MEXC plan direction is unavailable"}
    anchors = (
        [
            value for value in (
                _positive(setup.get("support_level")),
                _positive(setup.get("breakout_level")),
                _positive(setup.get("support_1h")),
            ) if value is not None and price is not None and value < price
        ] if direction == "long" else
        [
            value for value in (
                _positive(setup.get("resistance_level")),
                _positive(setup.get("breakdown_level")),
                _positive(setup.get("resistance_1h")),
            ) if value is not None and price is not None and value > price
        ]
    )
    if price is None or not anchors:
        noun = "support" if direction == "long" else "resistance"
        return {"valid": False, "reason": f"fresh MEXC structural {noun} is unavailable"}
    anchor = max(anchors) if direction == "long" else min(anchors)
    v2 = getattr(cfg, "speculative_v2_cfg", {}) or {}
    settings = _offsession_settings(cfg)
    buffer_ratio = float(v2.get("stop_buffer_atr", 0.15))
    min_stop_pct = float(settings.get("min_structural_stop_pct", 0.75))
    risk = max(
        ((price - anchor) if direction == "long" else (anchor - price)) * (1.0 + buffer_ratio),
        price * min_stop_pct / 100.0,
    )
    stop = price - risk if direction == "long" else price + risk
    tp1 = price + risk * float(v2.get("tp1_r", 1.8)) if direction == "long" else price - risk * float(v2.get("tp1_r", 1.8))
    tp2 = price + risk * float(v2.get("tp2_r", 2.8)) if direction == "long" else price - risk * float(v2.get("tp2_r", 2.8))
    return {
        "valid": True, "entry": price, "stop": stop, "tp1": tp1, "tp2": tp2,
        "direction": direction, "risk_per_share": risk,
        "source": "fresh_mexc_15m_1h_structure",
    }


def build_swing_confirmation_setup(cfg, ticker: str, *, trigger_level: float | None,
                                   direction: str = "long",
                                   now: datetime | None = None,
                                   confirmation_bars: int = 2,
                                   max_extension_pct: float = 3.0,
                                   max_bar_age_minutes: float = 90.0,
                                   session=requests) -> dict[str, Any]:
    """Legacy contract-OHLC swing helper, disabled by source policy.

    This helper does not discover or rank contracts.  Volume, turnover and
    open interest remain informational; the separate market-quality check
    owns spread/fair-price/freshness validation at activation time.
    """
    if _cfg(cfg).get("analysis_source_policy", ANALYSIS_SOURCE_POLICY) == ANALYSIS_SOURCE_POLICY:
        return {"status": "UNAVAILABLE", "ready": False,
                "reasons": ["MEXC contract OHLC cannot confirm an underlying equity swing"]}
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    point = point.astimezone(timezone.utc)
    direction = str(direction or "long").lower()
    if direction not in {"long", "short"}:
        return {"status": "UNAVAILABLE", "ready": False, "reasons": ["invalid swing direction"]}
    trigger = _positive(trigger_level)
    if trigger is None:
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": ["stored daily swing trigger is unavailable"],
        }
    hourly = fetch_offsession_ohlcv(cfg, ticker, "Min60", now=point, session=session)
    if hourly.get("status") != "PASS":
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": list(hourly.get("reasons") or ["MEXC 1h bars unavailable"]),
        }
    bars = _closed_bars(hourly["frame"], now=point, interval_minutes=60)
    required = max(int(confirmation_bars), 2)
    if len(bars) < required + 2:
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": ["insufficient closed MEXC 1h bars for swing confirmation"],
        }
    last_closed_at = bars.index[-1] + pd.Timedelta(minutes=60)
    age_minutes = max(0.0, (point - last_closed_at).total_seconds() / 60.0)
    if age_minutes > float(max_bar_age_minutes):
        return {
            "status": "UNAVAILABLE", "ready": False,
            "reasons": [
                f"latest closed MEXC 1h bar is stale "
                f"({age_minutes:.1f}m > {float(max_bar_age_minutes):g}m)"
            ],
        }
    confirmed = bars.tail(required)
    closes = [float(value) for value in confirmed["Close"].tolist()]
    held_through_trigger = all(value > trigger for value in closes) if direction == "long" else all(value < trigger for value in closes)
    price = closes[-1]
    extension_pct = (price / trigger - 1.0) * 100.0 if direction == "long" else (trigger / price - 1.0) * 100.0
    trend_sample = bars.tail(min(len(bars), 4))
    trend_1h = "up" if float(trend_sample["Close"].iloc[-1]) > float(
        trend_sample["Close"].iloc[0]
    ) else "down" if float(trend_sample["Close"].iloc[-1]) < float(
        trend_sample["Close"].iloc[0]
    ) else "flat"
    reasons: list[str] = []
    if not held_through_trigger:
        verb = "above" if direction == "long" else "below"
        reasons.append(f"{required} closed MEXC 1h candles have not held {verb} the swing trigger")
    if (direction == "long" and trend_1h == "down") or (direction == "short" and trend_1h == "up"):
        reasons.append(f"fresh MEXC 1h trend conflicts with {direction} direction")
    if extension_pct > float(max_extension_pct):
        reasons.append(
            f"swing trigger extension {extension_pct:.2f}% exceeds "
            f"{float(max_extension_pct):g}%"
        )
    return {
        "status": "PASS" if not reasons else "WAIT",
        "ready": not reasons,
        "price": price,
        "direction": direction,
        "trigger_level": trigger,
        "confirmation_closes": closes,
        "confirmation_bars": required,
        "trend_1h": trend_1h,
        "support_1h": float(trend_sample["Low"].min()),
        "resistance_1h": float(trend_sample["High"].max()),
        "extension_pct": round(extension_pct, 4),
        "last_closed_at": last_closed_at.isoformat(),
        "bar_age_minutes": round(age_minutes, 2),
        "reasons": reasons,
        "volume_policy": "INFORMATIONAL_ONLY",
        "analysis_policy": "mexc_swing_1h_confirmation_only",
    }


def _stock_contracts(cfg, contracts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    allowed_quotes = {str(value).upper() for value in _cfg(cfg).get(
        "quote_coins", ["USDT", "USDC", "USD1"]
    )}
    rows: list[dict[str, Any]] = []
    for item in contracts:
        symbol = str(item.get("symbol") or "").upper()
        base = str(item.get("baseCoin") or "").upper()
        quote = str(item.get("quoteCoin") or "").upper()
        if (not symbol or not base.endswith("STOCK") or quote not in allowed_quotes
                or not _is_individual_equity_contract(item)):
            continue
        rows.append({
            "symbol": symbol,
            "ticker": ticker_from_symbol(symbol),
            "underlying_ticker": _normalize_underlying(
                item.get("baseCoinName"), symbol, cfg=cfg
            ),
            "quote_coin": quote,
            "active": int(item.get("state", 1) == 0 and not bool(item.get("isHidden", False))),
            "contract_size": item.get("contractSize"),
            "max_leverage": item.get("maxLeverage"),
            # Deliberately clear legacy market fields. They must never inform
            # selection, scoring, liquidity, or risk decisions.
            "last_price": None, "bid_price": None, "ask_price": None,
            "amount24": None, "volume24": None, "daily_change_pct": None,
            "funding_rate": None, "index_price": None, "fair_price": None,
            "market_timestamp": None,
        })
    return rows


def refresh_universe(cfg, conn, *, session=requests) -> dict[str, Any]:
    """Persist active listed contracts using only MEXC contract metadata.

    This intentionally calls ``/detail`` only. MEXC ticker/kline endpoints are
    never used for broad-universe scoring; the explicit off-session bridge is
    the sole bounded exception after external daily selection.
    """
    if not _cfg(cfg).get("enabled", False):
        return {"status": "disabled", "contracts": 0, "active": 0}
    try:
        payload, provider_url = _get_json_with_fallback(
            cfg, "/detail", session=session, timeout=20,
        )
        contracts = list(payload.get("data") or [])
        rows = _stock_contracts(cfg, contracts)
        excluded_symbols = [
            str(item.get("symbol") or "").upper() for item in contracts
            if str(item.get("baseCoin") or "").upper().endswith("STOCK")
            and not _is_individual_equity_contract(item)
        ]
        db.deactivate_mexc_stock_futures(conn, excluded_symbols)
        db.upsert_mexc_stock_futures(conn, rows)
        # Retire the old health key used when MEXC candles/quotes were an
        # analytical source, so operational status cannot imply that path is
        # still live.
        conn.execute("DELETE FROM source_health WHERE source='mexc_stock_futures_quotes'")
        conn.commit()
        active = sum(int(row["active"]) for row in rows)
        db.upsert_source_health(
            conn, source="mexc_stock_futures", status="ok",
            data_as_of=datetime.now(timezone.utc).isoformat(timespec="seconds"), age_minutes=0,
            metadata={"contracts": len(rows), "active": active,
                      "policy": ANALYSIS_SOURCE_POLICY,
                      "provider_url": provider_url},
        )
        return {"status": "ok", "contracts": len(rows), "active": active,
                "provider_url": provider_url, "rows": rows}
    except Exception as exc:
        log.exception("MEXC stock-futures universe refresh failed")
        db.upsert_source_health(
            conn, source="mexc_stock_futures", status="error", error=str(exc),
            metadata={"contracts": 0, "policy": ANALYSIS_SOURCE_POLICY},
        )
        return {"status": "error", "contracts": 0, "active": 0, "error": str(exc), "rows": []}


def _quote_priority(cfg, row: dict[str, Any]) -> tuple[int, str]:
    configured = [str(value).upper() for value in _cfg(cfg).get(
        "quote_coins", ["USDT", "USDC", "USD1"]
    )]
    try:
        rank = configured.index(str(row.get("quote_coin") or "").upper())
    except ValueError:
        rank = len(configured)
    return rank, str(row.get("symbol") or "")


def _canonical_rows(cfg, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select one deterministic executable contract per underlying.

    Contract quote currency is a usability preference only. No MEXC market
    metric is used to select it.
    """
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = str(row["underlying_ticker"]).upper()
        current = selected.get(key)
        if current is None or _quote_priority(cfg, row) < _quote_priority(cfg, current):
            selected[key] = row
    return sorted(selected.values(), key=lambda row: (str(row["underlying_ticker"]), str(row["symbol"])))


def _has_external_analysis_symbol(ticker: str) -> bool:
    """Reject venue product names until they have an explicit market alias."""
    symbol = str(ticker or "").upper()
    return bool(re.fullmatch(
        r"[A-Z]{1,5}(?:-[A-Z])?|[A-Z0-9-]{1,8}\.[A-Z]{1,3}", symbol,
    ))


def candidate_rows(cfg, conn, *, now: datetime | None = None) -> list[dict[str, Any]]:
    """Return a rotating execution-eligible batch for external analysis.

    The bounded batch controls external-provider cost only. It is never
    ranked by MEXC price, volume, change, spread, order book, or funding.
    """
    settings = _cfg(cfg)
    if not settings.get("enabled", False):
        return []
    unsupported = DEFAULT_UNSUPPORTED_EXTERNAL_UNDERLYINGS | {
        str(value).upper()
        for value in (_cfg(cfg).get("unsupported_external_underlyings", []) or [])
    }
    rows = [row for row in _canonical_rows(cfg, db.active_mexc_stock_futures(conn))
            if str(row.get("underlying_ticker") or "").upper() not in unsupported
            and _has_external_analysis_symbol(row.get("underlying_ticker"))]
    if not rows:
        return []
    limit = max(int(settings.get("external_scan_batch_size",
                                 settings.get("top_technical_candidates", 40)) or 40), 1)
    if len(rows) <= limit:
        return rows
    rotation_hours = max(int(settings.get("scan_rotation_hours", 4) or 4), 1)
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    slot = int(point.timestamp() // (rotation_hours * 3600))
    offset = (slot * limit) % len(rows)
    return (rows[offset:] + rows[:offset])[:limit]


def candidate_symbols(cfg, conn) -> list[str]:
    return [str(row["ticker"]).upper() for row in candidate_rows(cfg, conn)]


def full_universe_rows(cfg, conn) -> list[dict[str, Any]]:
    """Every active, canonical, individual-equity MEXC contract — no
    external_scan_batch_size/scan_rotation_hours slicing.

    For jobs that must genuinely cover the whole MEXC universe on a single
    run (the dedicated MEXC-spec premarket/opening jobs). Every other
    caller (spec-scan, manual-spec-research) keeps using candidate_rows/
    candidate_symbols's rotating bounded batch unchanged — this function
    does not alter that cost control for anyone else.
    """
    settings = _cfg(cfg)
    if not settings.get("enabled", False):
        return []
    unsupported = DEFAULT_UNSUPPORTED_EXTERNAL_UNDERLYINGS | {
        str(value).upper()
        for value in (_cfg(cfg).get("unsupported_external_underlyings", []) or [])
    }
    rows = [row for row in _canonical_rows(cfg, db.active_mexc_stock_futures(conn))
            if str(row.get("underlying_ticker") or "").upper() not in unsupported
            and _has_external_analysis_symbol(row.get("underlying_ticker"))]
    return rows


def full_universe_symbols(cfg, conn) -> list[str]:
    return [str(row["ticker"]).upper() for row in full_universe_rows(cfg, conn)]


def underlying_tickers_for(conn, tickers: list[str]) -> list[str]:
    requested = {symbol_from_ticker(value) for value in tickers if value}
    if not requested:
        return []
    rows = db.active_mexc_stock_futures(conn)
    return list(dict.fromkeys(
        str(row["underlying_ticker"]).upper()
        for row in rows if str(row["symbol"]).upper() in requested
    ))


def active_contract_for_ticker(conn, ticker: str) -> dict[str, Any] | None:
    symbol = symbol_from_ticker(ticker)
    for row in db.active_mexc_stock_futures(conn):
        if str(row.get("symbol") or "").upper() == symbol:
            return row
    return None


def execution_ticker_for_underlying(cfg, conn, underlying: str) -> str | None:
    target = str(underlying or "").upper()
    rows = [row for row in db.active_mexc_stock_futures(conn)
            if str(row.get("underlying_ticker") or "").upper() == target]
    canonical = _canonical_rows(cfg, rows)
    return str(canonical[0]["ticker"]).upper() if canonical else None


def _value(value: Any, name: str) -> Any:
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


def _external_execution_quote(row: dict[str, Any], underlying_quote: Any) -> Quote:
    ticker = str(row["ticker"]).upper()
    underlying = str(row["underlying_ticker"]).upper()
    if underlying_quote is None or not bool(_value(underlying_quote, "ok")):
        unavailable = Quote(ticker=ticker, ok=False, source="external_underlying")
        unavailable.underlying_ticker = underlying
        unavailable.execution_venue = "mexc"
        unavailable.quote_unavailable_reason = (
            f"external quote unavailable for MEXC contract underlying {underlying}"
        )
        return unavailable
    if isinstance(underlying_quote, dict):
        quote = Quote(
            ticker=ticker, ok=bool(underlying_quote.get("ok")),
            source=str(underlying_quote.get("source") or "external_underlying"),
            as_of=str(underlying_quote.get("as_of") or ""),
            market_as_of=str(underlying_quote.get("market_as_of") or ""),
            source_checked_at=str(underlying_quote.get("source_checked_at") or ""),
            feed=str(underlying_quote.get("feed") or ""),
            is_realtime=bool(underlying_quote.get("is_realtime", False)),
            data_age_minutes=underlying_quote.get("data_age_minutes"),
            price=underlying_quote.get("price"), high_52w=underlying_quote.get("high_52w"),
            low_52w=underlying_quote.get("low_52w"), rsi=underlying_quote.get("rsi"),
            ma20=underlying_quote.get("ma20"), ma50=underlying_quote.get("ma50"),
            ma200=underlying_quote.get("ma200"), drawdown_pct=underlying_quote.get("drawdown_pct"),
            return_20d_pct=underlying_quote.get("return_20d_pct"),
            forward_pe=underlying_quote.get("forward_pe"), beta=underlying_quote.get("beta"),
            volume=underlying_quote.get("volume"), avg_volume_20d=underlying_quote.get("avg_volume_20d"),
            volume_ratio=underlying_quote.get("volume_ratio"),
            avg_dollar_volume=underlying_quote.get("avg_dollar_volume"),
        )
    else:
        quote = copy(underlying_quote)
        quote.ticker = ticker
    quote.underlying_ticker = underlying
    quote.analysis_ticker = underlying
    quote.analysis_source = _value(underlying_quote, "source") or "external_underlying"
    quote.analysis_data_policy = ANALYSIS_SOURCE_POLICY
    quote.execution_venue = "mexc"
    quote.mexc_symbol = str(row["symbol"]).upper()
    quote.mexc_contract_active = True
    quote.mexc_contract_size = row.get("contract_size")
    quote.calendar_ticker = calendar_ticker_for_ticker(ticker)
    quote.calendar_supported = quote.calendar_ticker is not None
    quote.sector = "mexc_stock_futures"
    quote.asset_type = "mexc_stock_future"
    return quote


def execution_contract_quotes(cfg, conn, underlying_quotes: dict[str, Any], *,
                              symbols: list[str] | None = None) -> dict[str, Quote]:
    """Attach active MEXC contract identities to external underlying quotes.

    No MEXC market endpoint is read here. Missing external data fails closed.
    """
    requested = {symbol_from_ticker(value) for value in (symbols or []) if value}
    if requested:
        rows = [row for row in db.active_mexc_stock_futures(conn)
                if str(row.get("symbol") or "").upper() in requested]
    else:
        rows = candidate_rows(cfg, conn)
    quotes: dict[str, Quote] = {}
    for row in rows:
        underlying = str(row["underlying_ticker"]).upper()
        quote = _external_execution_quote(row, underlying_quotes.get(underlying))
        quotes[str(row["ticker"]).upper()] = quote
    unavailable = sum(not bool(quote.ok) for quote in quotes.values())
    db.upsert_source_health(
        conn, source="mexc_stock_futures_execution_universe",
        status="ok" if unavailable == 0 else "partial",
        data_as_of=datetime.now(timezone.utc).isoformat(timespec="seconds"), age_minutes=0,
        metadata={"requested": len(rows), "available": len(rows) - unavailable,
                  "unavailable": unavailable, "policy": ANALYSIS_SOURCE_POLICY},
    )
    return quotes


def execution_quote_for_contract(cfg, conn, ticker: str, underlying_quote: Any) -> Quote:
    row = active_contract_for_ticker(conn, ticker)
    if row is None:
        unavailable = Quote(ticker=str(ticker).upper(), ok=False, source="mexc_execution_universe")
        unavailable.quote_unavailable_reason = "MEXC contract is not listed and active"
        return unavailable
    return _external_execution_quote(row, underlying_quote)


def mirror_underlying_context(cfg, conn, contract_tickers: list[str],
                              context_by_ticker: dict[str, Any]) -> dict[str, Any]:
    """Expose already-fetched underlying research to its executable contract.

    This is an alias only: it neither fetches new data nor changes the source
    identity of the research item.
    """
    mirrored = dict(context_by_ticker or {})
    for ticker in contract_tickers:
        row = active_contract_for_ticker(conn, ticker)
        if row is None:
            continue
        underlying = str(row["underlying_ticker"]).upper()
        if underlying in context_by_ticker:
            mirrored[str(ticker).upper()] = context_by_ticker[underlying]
    return mirrored


def alias_underlying_news(cfg, conn, contract_tickers: list[str],
                          items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach classified external-underlying news to a MEXC contract locally."""
    aliases = {
        str(row["underlying_ticker"]).upper(): str(ticker).upper()
        for ticker in contract_tickers
        if (row := active_contract_for_ticker(conn, ticker)) is not None
    }
    result = list(items or [])
    for item in items or []:
        underlying = str(item.get("ticker") or "").upper()
        contract = aliases.get(underlying)
        if not contract:
            continue
        copied = dict(item)
        copied["ticker"] = contract
        copied["analysis_ticker"] = underlying
        copied["execution_venue"] = "mexc"
        copied["analysis_data_policy"] = ANALYSIS_SOURCE_POLICY
        result.append(copied)
    return result


def contract_snapshots_from_underlyings(cfg, conn, snapshots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map external underlying snapshots to executable MEXC contract events."""
    mapped: list[dict[str, Any]] = []
    for snapshot in snapshots:
        underlying = str(snapshot.get("ticker") or "").upper()
        contract = execution_ticker_for_underlying(cfg, conn, underlying)
        if not contract:
            continue
        item = dict(snapshot)
        item["ticker"] = contract
        item["analysis_ticker"] = underlying
        item["execution_venue"] = "mexc"
        item["analysis_data_policy"] = ANALYSIS_SOURCE_POLICY
        mapped.append(item)
    return mapped
