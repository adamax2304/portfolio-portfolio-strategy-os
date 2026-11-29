"""Deterministic global market risk monitor with conditional LLM escalation.

The deterministic snapshot is authoritative. The optional LLM review explains
high-risk combinations but never changes the regime or relaxes policy. This
module has no order-placement path.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from app.config import CACHE_DIR
from services import db

log = logging.getLogger("global_market_risk")

WARSAW_TZ = ZoneInfo("Europe/Warsaw")
UTC = ZoneInfo("UTC")

REGIMES = (
    "NORMAL", "ELEVATED", "OVERHEATED",
    "CORRECTION_RISK", "CRISIS_WATCH", "CRISIS",
)
REGIME_INDEX = {name: index for index, name in enumerate(REGIMES)}
ESCALATION_REGIMES = {"CORRECTION_RISK", "CRISIS_WATCH", "CRISIS"}

MARKET_TICKERS = {
    "SPY": "US broad market",
    "QQQ": "US technology",
    "RSP": "S&P 500 equal weight",
    "IWM": "US small caps",
    "SOXQ": "semiconductors",
    "VGK": "Europe",
    "FXI": "China/Hong Kong",
    "EWJ": "Japan",
    "EEM": "emerging markets",
    "^VIX": "VIX",
    "^VIX3M": "VIX 3-month",
    "^MOVE": "MOVE",
    "HYG": "US high yield proxy",
    "LQD": "US investment grade proxy",
    "UUP": "US dollar proxy",
    "TLT": "long Treasury proxy",
    "CL=F": "WTI",
    "BZ=F": "Brent",
    "GC=F": "gold",
    "HG=F": "copper",
    "DBC": "commodity index",
    "KBE": "US banks",
    "XLY": "US cyclicals",
    "XLP": "US defensives",
    "ES=F": "S&P 500 futures",
    "NQ=F": "Nasdaq futures",
    "RTY=F": "Russell 2000 futures",
    "NKD=F": "Nikkei futures",
    "^STOXX50E": "Euro Stoxx 50",
    "^GDAXI": "DAX",
    "^N225": "Nikkei 225",
    "^HSI": "Hang Seng",
    "DX-Y.NYB": "US Dollar Index",
}

FRED_SERIES = (
    "DGS2", "DGS10", "DGS30", "T10Y2Y", "T10Y3M", "DFII10",
    "BAMLH0A0HYM2", "BAMLC0A0CM", "BAMLH0A3HYC", "NFCI",
    "UNRATE", "ICSA", "SAHMREALTIME", "T10YIE",
)

CRITICAL_BLOCKS = {"credit", "volatility", "trend_momentum", "rates_liquidity"}

DEFAULT_WEIGHTS = {
    "valuation": 0.10,
    "credit": 0.16,
    "rates_liquidity": 0.11,
    "volatility": 0.13,
    "breadth": 0.11,
    "trend_momentum": 0.11,
    "macro_growth": 0.10,
    "inflation_commodities": 0.07,
    "global_markets": 0.05,
    "positioning_concentration": 0.03,
    "portfolio_vulnerability": 0.03,
}

# Structural heat can persist for years. It describes fragility and poor
# forward returns, not the timing of a correction. Tactical stress is the
# only component allowed to activate broad position-size reductions.
DEFAULT_STRUCTURAL_WEIGHTS = {
    "valuation": 0.65,
    "positioning_concentration": 0.20,
    "portfolio_vulnerability": 0.15,
}
DEFAULT_TACTICAL_WEIGHTS = {
    "credit": 0.24,
    "rates_liquidity": 0.15,
    "volatility": 0.20,
    "breadth": 0.10,
    "trend_momentum": 0.10,
    "macro_growth": 0.10,
    "inflation_commodities": 0.06,
    "global_markets": 0.05,
}


@dataclass
class BlockResult:
    score: float
    status: str
    comment: str
    metrics: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)
    freshness: str = "UNAVAILABLE"
    missing: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["score"] = round(float(self.score), 2)
        return value


def _cfg(cfg) -> dict[str, Any]:
    value = getattr(cfg, "global_market_risk_cfg", None)
    if isinstance(value, dict):
        return value
    value = (getattr(cfg, "strategy", {}) or {}).get("global_market_risk", {})
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, float(value)))


def _pct_change(series: pd.Series, periods: int) -> float | None:
    clean = series.dropna()
    if len(clean) <= periods:
        return None
    old = _number(clean.iloc[-periods - 1])
    new = _number(clean.iloc[-1])
    if old is None or new is None or old == 0:
        return None
    return round((new / old - 1.0) * 100.0, 3)


def _rsi(series: pd.Series, period: int = 14) -> float | None:
    clean = series.dropna()
    if len(clean) <= period:
        return None
    delta = clean.diff()
    gain = delta.clip(lower=0).rolling(period).mean().iloc[-1]
    loss = -delta.clip(upper=0).rolling(period).mean().iloc[-1]
    if pd.isna(gain) or pd.isna(loss):
        return None
    if loss == 0:
        return 100.0
    return round(float(100.0 - 100.0 / (1.0 + gain / loss)), 2)


def _market_record(series: pd.Series) -> dict[str, Any]:
    clean = series.dropna()
    if clean.empty:
        return {"status": "UNAVAILABLE"}
    latest = float(clean.iloc[-1])
    ma50 = float(clean.tail(50).mean()) if len(clean) >= 50 else None
    ma200 = float(clean.tail(200).mean()) if len(clean) >= 200 else None
    high = float(clean.max())
    realised = (
        float(clean.pct_change().dropna().tail(20).std() * math.sqrt(252) * 100)
        if len(clean) >= 21 else None
    )
    return {
        "status": "OK",
        "price": round(latest, 4),
        "as_of": clean.index[-1].isoformat(),
        "change_1d_pct": _pct_change(clean, 1),
        "change_5d_pct": _pct_change(clean, 5),
        "change_20d_pct": _pct_change(clean, 20),
        "change_60d_pct": _pct_change(clean, 60),
        "ma50": round(ma50, 4) if ma50 is not None else None,
        "ma200": round(ma200, 4) if ma200 is not None else None,
        "above_50dma": bool(latest > ma50) if ma50 is not None else None,
        "above_200dma": bool(latest > ma200) if ma200 is not None else None,
        "distance_50dma_pct": round((latest / ma50 - 1) * 100, 2) if ma50 else None,
        "distance_200dma_pct": round((latest / ma200 - 1) * 100, 2) if ma200 else None,
        "drawdown_from_high_pct": round((latest / high - 1) * 100, 2) if high else None,
        "rsi": _rsi(clean),
        "realised_volatility_20d_pct": round(realised, 2) if realised is not None else None,
    }


def _series_record(series: pd.Series) -> dict[str, Any]:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return {"status": "UNAVAILABLE", "value": None}
    latest = float(clean.iloc[-1])
    return {
        "status": "OK",
        "value": round(latest, 6),
        "as_of": clean.index[-1].isoformat(),
        "change_1": round(latest - float(clean.iloc[-2]), 6) if len(clean) >= 2 else None,
        "change_5": round(latest - float(clean.iloc[-6]), 6) if len(clean) >= 6 else None,
        "change_20": round(latest - float(clean.iloc[-21]), 6) if len(clean) >= 21 else None,
    }


class GlobalRiskDataSource:
    """Best-effort public data adapter with explicit missing/stale states."""

    def __init__(self, cfg, conn=None, *, cache_dir: Path | None = None) -> None:
        self.cfg = cfg
        self.conn = conn
        self.settings = _cfg(cfg)
        self.cache_dir = Path(cache_dir or (CACHE_DIR / "global_risk"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch(self, *, now: datetime | None = None,
              fast: bool = False) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        tickers = list(MARKET_TICKERS)
        if not fast and self.conn is not None:
            try:
                from services import core_ig_qs
                tickers.extend(
                    str(row["ticker"]).upper()
                    for row in core_ig_qs.active_portfolio_holdings(self.cfg, self.conn)
                )
            except Exception:
                log.exception("global risk: holdings universe lookup failed")
        tickers = list(dict.fromkeys(tickers))
        market, history, market_error = self._fetch_market(tickers)
        # FRED is cached for six hours, so including credit/rates in the fast
        # shock pass is cheap and lets spread shocks trigger an alert.
        fred, fred_error = self._fetch_fred()
        valuation = {} if fast else self._fetch_valuation()
        self._annotate_freshness(market, fred, valuation, now)
        return {
            "fetched_at": now.isoformat(timespec="seconds"),
            "market": market,
            "_history": history,
            "fred": fred,
            "valuation": valuation,
            "upcoming_events": self._upcoming_context(now),
            "errors": [x for x in (market_error, fred_error) if x],
        }

    def _upcoming_context(self, now: datetime) -> dict[str, Any]:
        if self.conn is None:
            return {"corporate_events": [], "macro_headlines": []}
        try:
            start = now.date().isoformat()
            end = (now.date() + timedelta(days=7)).isoformat()
            events = self.conn.execute(
                """SELECT ticker, event_type, event_date, event_time, source
                   FROM corporate_calendar_events
                   WHERE event_date BETWEEN ? AND ?
                   ORDER BY event_date ASC LIMIT 30""",
                (start, end),
            ).fetchall()
            since = (now - timedelta(hours=48)).replace(tzinfo=None).isoformat(
                timespec="seconds"
            )
            headlines = self.conn.execute(
                """SELECT channel, headline, categories, severity, published_at
                   FROM macro_signals
                   WHERE COALESCE(published_at, created_at)>=?
                   ORDER BY id DESC LIMIT 20""",
                (since,),
            ).fetchall()
            return {
                "corporate_events": [dict(row) for row in events],
                "macro_headlines": [dict(row) for row in headlines],
            }
        except Exception as exc:
            log.exception("global risk upcoming-event context failed")
            return {"corporate_events": [], "macro_headlines": [], "error": str(exc)}

    def _annotate_freshness(
        self, market: dict[str, Any], fred: dict[str, Any],
        valuation: dict[str, Any], now: datetime,
    ) -> None:
        quality = self.settings.get("data_quality", {})
        market_hours = float(quality.get("market_max_age_hours", 36))
        daily_days = float(quality.get("daily_macro_max_age_days", 5))
        weekly_days = float(quality.get("weekly_macro_max_age_days", 14))
        monthly_days = float(quality.get("monthly_macro_max_age_days", 45))

        def age_days(value: Any) -> float | None:
            try:
                stamp = pd.Timestamp(value)
                if stamp.tzinfo is None:
                    stamp = stamp.tz_localize("UTC")
                current = pd.Timestamp(now)
                if current.tzinfo is None:
                    current = current.tz_localize("UTC")
                return max(float((current - stamp).total_seconds() / 86400), 0.0)
            except Exception:
                return None

        for record in market.values():
            if not isinstance(record, dict):
                continue
            age = age_days(record.get("as_of"))
            try:
                stamp_date = pd.Timestamp(record.get("as_of")).date()
                current_date = pd.Timestamp(now).date()
                business_day_lag = max(
                    int(np.busday_count(stamp_date, current_date)), 0
                )
            except Exception:
                business_day_lag = None
            record["age_hours"] = round(age * 24, 2) if age is not None else None
            record["session_lag_business_days"] = business_day_lag
            session_current = (
                business_day_lag is not None and business_day_lag <= 1
            )
            record["freshness"] = (
                "UNAVAILABLE" if record.get("status") == "UNAVAILABLE" or age is None
                else "FRESH" if age * 24 <= market_hours or session_current
                else "STALE"
            )
            record["fallback_used"] = False
        weekly = {"NFCI", "ICSA"}
        monthly = {"UNRATE", "SAHMREALTIME"}
        for name, record in fred.items():
            if not isinstance(record, dict):
                continue
            age = age_days(record.get("as_of"))
            limit = monthly_days if name in monthly else weekly_days if name in weekly else daily_days
            record["age_days"] = round(age, 2) if age is not None else None
            record["freshness"] = (
                "UNAVAILABLE" if record.get("status") == "UNAVAILABLE" or age is None
                else "FRESH" if age <= limit else "STALE"
            )
            record["fallback_used"] = False
        fetched_age = age_days(valuation.get("fetched_at"))
        for name, record in valuation.items():
            if not isinstance(record, dict):
                continue
            record["age_days"] = round(fetched_age, 2) if fetched_age is not None else None
            unavailable = record.get("status") == "UNAVAILABLE" or (
                name != "shiller_cape"
                and record.get("trailing_pe") is None and record.get("forward_pe") is None
            )
            record["freshness"] = (
                "UNAVAILABLE" if unavailable or fetched_age is None
                else "FRESH" if fetched_age <= 2 else "STALE"
            )
            record["fallback_used"] = False

    def _fetch_market(
        self, tickers: list[str],
    ) -> tuple[dict[str, Any], dict[str, pd.Series], str | None]:
        try:
            import yfinance as yf

            frame = yf.download(
                tickers, period="1y", interval="1d", auto_adjust=True,
                progress=False, threads=True, timeout=20,
            )
            closes = frame.get("Close") if isinstance(frame.columns, pd.MultiIndex) else None
            if closes is None or closes.empty:
                return {}, {}, "yfinance returned no close history"
            if isinstance(closes, pd.Series):
                closes = closes.to_frame(name=tickers[0])
            records: dict[str, Any] = {}
            history: dict[str, pd.Series] = {}
            for ticker in tickers:
                if ticker not in closes:
                    records[ticker] = {"status": "UNAVAILABLE"}
                    continue
                series = closes[ticker].dropna()
                history[ticker] = series
                records[ticker] = {
                    **_market_record(series),
                    "source": "yfinance",
                }
            return records, history, None
        except Exception as exc:
            log.exception("global risk market fetch failed")
            return {}, {}, str(exc)

    def _fetch_fred(self) -> tuple[dict[str, Any], str | None]:
        cache_path = self.cache_dir / "fred_bundle.zip"
        max_age = timedelta(hours=6)
        content: bytes | None = None
        if cache_path.exists():
            try:
                age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
                if age <= max_age:
                    content = cache_path.read_bytes()
            except OSError:
                pass
        try:
            if content is None:
                url = (
                    "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
                    + ",".join(FRED_SERIES)
                )
                response = requests.get(url, timeout=25)
                response.raise_for_status()
                content = response.content
                cache_path.write_bytes(content)
            frames: list[pd.DataFrame] = []
            if content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    for name in archive.namelist():
                        if not name.lower().endswith(".csv"):
                            continue
                        frames.append(pd.read_csv(io.BytesIO(archive.read(name))))
            else:
                frames.append(pd.read_csv(io.BytesIO(content)))
            result: dict[str, Any] = {}
            for frame in frames:
                date_col = "observation_date" if "observation_date" in frame else frame.columns[0]
                frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
                frame = frame.dropna(subset=[date_col]).set_index(date_col)
                for name in frame.columns:
                    if name in FRED_SERIES:
                        result[name] = {
                            **_series_record(frame[name]),
                            "source": "FRED",
                        }
            extras_path = self.cache_dir / "fred_extras.json"
            extras: dict[str, Any] = {}
            if extras_path.exists():
                try:
                    age = datetime.now() - datetime.fromtimestamp(extras_path.stat().st_mtime)
                    if age <= max_age:
                        extras = json.loads(extras_path.read_text(encoding="utf-8"))
                except Exception:
                    extras = {}
            for name in FRED_SERIES:
                if name in result:
                    continue
                if name in extras:
                    result[name] = extras[name]
                    continue
                response = requests.get(
                    "https://fred.stlouisfed.org/graph/fredgraph.csv",
                    params={"id": name}, timeout=15,
                )
                response.raise_for_status()
                frame = pd.read_csv(io.BytesIO(response.content))
                date_col = "observation_date" if "observation_date" in frame else frame.columns[0]
                frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
                frame = frame.dropna(subset=[date_col]).set_index(date_col)
                if name in frame:
                    result[name] = {
                        **_series_record(frame[name]),
                        "source": "FRED",
                    }
                    extras[name] = result[name]
            if extras:
                extras_path.write_text(json.dumps(extras), encoding="utf-8")
            for name in FRED_SERIES:
                result.setdefault(name, {"status": "UNAVAILABLE", "source": "FRED"})
            return result, None
        except Exception as exc:
            log.exception("global risk FRED fetch failed")
            return {
                name: {"status": "UNAVAILABLE", "source": "FRED", "error": str(exc)}
                for name in FRED_SERIES
            }, str(exc)

    def _fetch_valuation(self) -> dict[str, Any]:
        cache_path = self.cache_dir / "valuation.json"
        if cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                fetched = datetime.fromisoformat(payload["fetched_at"])
                if datetime.now() - fetched <= timedelta(hours=24):
                    return payload
            except Exception:
                pass
        output: dict[str, Any] = {"fetched_at": datetime.now().isoformat(timespec="seconds")}
        try:
            import yfinance as yf

            for ticker in ("SPY", "QQQ", "SOXQ"):
                try:
                    info = yf.Ticker(ticker).info or {}
                    output[ticker] = {
                        "trailing_pe": _number(info.get("trailingPE")),
                        "forward_pe": _number(info.get("forwardPE")),
                        "earnings_yield": (
                            round(100.0 / float(info["trailingPE"]), 3)
                            if _number(info.get("trailingPE")) not in (None, 0) else None
                        ),
                        "source": "yfinance_fundamentals",
                        "as_of": output["fetched_at"],
                    }
                except Exception as exc:
                    output[ticker] = {"status": "UNAVAILABLE", "error": str(exc)}
            cache_path.write_text(json.dumps(output), encoding="utf-8")
        except Exception as exc:
            output["error"] = str(exc)
        output.setdefault("shiller_cape", {
            "value": None, "status": "UNAVAILABLE",
            "source": "not_configured", "comment": "slow valuation series unavailable",
        })
        return output


def _metric(data: dict[str, Any], section: str, name: str,
            field: str = "value") -> float | None:
    record = data.get(section, {}).get(name) or {}
    if record.get("freshness") in {"STALE", "UNAVAILABLE"}:
        return None
    return _number(record.get(field))


def _relative_return(data: dict[str, Any], left: str, right: str,
                     horizon: str = "change_20d_pct") -> float | None:
    a = _metric(data, "market", left, horizon)
    b = _metric(data, "market", right, horizon)
    return round(a - b, 3) if a is not None and b is not None else None


def _availability(*values: Any) -> str:
    known = sum(value is not None for value in values)
    if known == len(values) and known:
        return "FRESH"
    if known:
        return "PARTIAL"
    return "UNAVAILABLE"


def score_valuation(data: dict[str, Any]) -> BlockResult:
    values = data.get("valuation", {})
    def pe(ticker: str) -> float | None:
        record = values.get(ticker) or {}
        return _number(record.get("trailing_pe")) \
            if record.get("freshness") not in {"STALE", "UNAVAILABLE"} else None

    spy_pe, qqq_pe, sox_pe = pe("SPY"), pe("QQQ"), pe("SOXQ")
    scores: list[float] = []
    if spy_pe is not None:
        scores.append(15 if spy_pe < 18 else 30 if spy_pe < 22 else
                      50 if spy_pe < 26 else 68 if spy_pe < 30 else 82)
    if qqq_pe is not None:
        scores.append(20 if qqq_pe < 22 else 40 if qqq_pe < 27 else
                      62 if qqq_pe < 32 else 80)
    if sox_pe is not None:
        scores.append(20 if sox_pe < 24 else 45 if sox_pe < 30 else
                      68 if sox_pe < 36 else 85)
    if not scores:
        return BlockResult(50, "UNAVAILABLE", "Valuation data unavailable; neutral-risk placeholder.",
                           missing=["SPY/QQQ/semiconductor valuation"])
    score = float(np.mean(scores))
    return BlockResult(
        score, "OK" if len(scores) == 3 else "PARTIAL",
        "Valuation is elevated." if score >= 60 else "Valuation is not an immediate stress signal.",
        metrics={"spy_trailing_pe": spy_pe, "qqq_trailing_pe": qqq_pe,
                 "semiconductor_trailing_pe": sox_pe,
                 "shiller_cape": (values.get("shiller_cape") or {}).get("value")},
        sources=["yfinance_fundamentals"], freshness="DAILY",
        missing=(
            ["Shiller CAPE"] + ([] if len(scores) == 3 else ["some ETF valuation series"])
        ),
    )


def score_credit(data: dict[str, Any]) -> BlockResult:
    hy = _metric(data, "fred", "BAMLH0A0HYM2")
    ig = _metric(data, "fred", "BAMLC0A0CM")
    ccc = _metric(data, "fred", "BAMLH0A3HYC")
    hy5 = _metric(data, "fred", "BAMLH0A0HYM2", "change_5")
    ccc5 = _metric(data, "fred", "BAMLH0A3HYC", "change_5")
    hyg5 = _metric(data, "market", "HYG", "change_5d_pct")
    scores: list[float] = []
    if hy is not None:
        scores.append(15 if hy < 3.25 else 35 if hy < 4.5 else
                      60 if hy < 6.5 else 82 if hy < 9 else 95)
    if ig is not None:
        scores.append(15 if ig < 1.1 else 35 if ig < 1.6 else
                      60 if ig < 2.4 else 85)
    if ccc is not None:
        scores.append(20 if ccc < 8 else 40 if ccc < 11 else
                      65 if ccc < 15 else 90)
    velocity_bps = max((hy5 or 0.0) * 100.0, (ccc5 or 0.0) * 100.0)
    velocity_penalty = 0 if velocity_bps <= 10 else 12 if velocity_bps <= 35 else 28
    if hyg5 is not None and hyg5 <= -3:
        velocity_penalty = max(velocity_penalty, 20)
    if not scores:
        return BlockResult(55, "UNAVAILABLE",
                           "Credit data unavailable; calm conditions are not assumed.",
                           missing=["HY/IG/CCC spreads"], sources=["FRED"])
    score = _clamp(float(np.mean(scores)) + velocity_penalty)
    status = "SYSTEMIC_STRESS" if score >= 85 else "WIDENING" if score >= 60 else "STABLE"
    return BlockResult(
        score, status,
        "Credit stress is widening." if score >= 60 else "Credit remains broadly contained.",
        metrics={"us_hy_oas_pct": hy, "us_ig_oas_pct": ig, "ccc_oas_pct": ccc,
                 "hy_change_5d_bps": round((hy5 or 0) * 100, 1) if hy5 is not None else None,
                 "ccc_change_5d_bps": round((ccc5 or 0) * 100, 1) if ccc5 is not None else None,
                 "spread_velocity_bps": round(velocity_bps, 1),
                 "hyg_change_5d_pct": hyg5},
        sources=["FRED", "yfinance"], freshness="DAILY",
    )


def score_rates_liquidity(data: dict[str, Any]) -> BlockResult:
    y2 = _metric(data, "fred", "DGS2")
    y10 = _metric(data, "fred", "DGS10")
    y30 = _metric(data, "fred", "DGS30")
    curve = _metric(data, "fred", "T10Y2Y")
    real10 = _metric(data, "fred", "DFII10")
    d10_5 = _metric(data, "fred", "DGS10", "change_5")
    nfci = _metric(data, "fred", "NFCI")
    dollar20 = _metric(data, "market", "UUP", "change_20d_pct")
    values = [y2, y10, y30, curve, real10, nfci]
    if sum(x is not None for x in values) < 2:
        return BlockResult(55, "UNAVAILABLE",
                           "Rates/liquidity data insufficient; no benign assumption made.",
                           missing=["Treasury curve/liquidity"], sources=["FRED"])
    score = 20.0
    if y10 is not None:
        score += 10 if y10 >= 4.0 else 0
        score += 12 if y10 >= 5.0 else 0
    if y30 is not None and y30 >= 5.0:
        score += 12
    if real10 is not None and real10 >= 2.0:
        score += 10
    if d10_5 is not None and d10_5 >= 0.20:
        score += 18
    if nfci is not None:
        score += 20 if nfci > 0.5 else 10 if nfci > 0 else -5
    if dollar20 is not None and dollar20 >= 3:
        score += 8
    steepening = None
    if curve is not None and _metric(data, "fred", "T10Y2Y", "change_20") is not None:
        curve_change = _metric(data, "fred", "T10Y2Y", "change_20")
        if curve_change and curve_change > 0:
            steepening = "bear_steepening" if d10_5 and d10_5 > 0 else "bull_steepening"
        else:
            steepening = "flattening"
    return BlockResult(
        _clamp(score), "STRESS" if score >= 70 else "TIGHT" if score >= 50 else "OK",
        "Rates and liquidity are pressuring duration." if score >= 50
        else "No acute rates/liquidity shock.",
        metrics={"us_2y": y2, "us_10y": y10, "us_30y": y30,
                 "curve_10y_2y": curve, "real_10y": real10,
                 "us_10y_change_5d_bps": round(d10_5 * 100, 1) if d10_5 is not None else None,
                 "nfci": nfci, "dollar_change_20d_pct": dollar20,
                 "yield_curve_shape": "inverted" if curve is not None and curve < 0 else "normal",
                 "steepening_type": steepening},
        sources=["FRED", "yfinance"], freshness="DAILY",
    )


def score_volatility(data: dict[str, Any]) -> BlockResult:
    vix = _metric(data, "market", "^VIX", "price")
    vix1 = _metric(data, "market", "^VIX", "change_1d_pct")
    vix5 = _metric(data, "market", "^VIX", "change_5d_pct")
    vix3m = _metric(data, "market", "^VIX3M", "price")
    move = _metric(data, "market", "^MOVE", "price")
    move1 = _metric(data, "market", "^MOVE", "change_1d_pct")
    if vix is None and move is None:
        return BlockResult(55, "UNAVAILABLE",
                           "Volatility inputs unavailable; low stress is not assumed.",
                           missing=["VIX/MOVE"], sources=["yfinance"])
    score = 10.0
    if vix is not None:
        score += 10 if vix >= 18 else 0
        score += 18 if vix >= 25 else 0
        score += 25 if vix >= 35 else 0
    if vix1 is not None:
        score += 10 if vix1 >= 15 else 0
        score += 12 if vix1 >= 30 else 0
    if move is not None:
        score += 10 if move >= 110 else 0
        score += 18 if move >= 140 else 0
    if move1 is not None and move1 >= 12:
        score += 15
    backwardation = vix is not None and vix3m is not None and vix > vix3m
    if backwardation:
        score += 15
    score = _clamp(score)
    return BlockResult(
        score, "HIGH" if score >= 70 else "MEDIUM" if score >= 40 else "LOW",
        "Equity and rates volatility confirm stress." if score >= 70
        else "Volatility is elevated but not systemic." if score >= 40
        else "Volatility structure is calm.",
        metrics={"vix": vix, "vix_change_1d_pct": vix1,
                 "vix_change_5d_pct": vix5, "vix_3m": vix3m,
                 "vix_term_structure": "backwardation" if backwardation else
                 "contango" if vix is not None and vix3m is not None else "unavailable",
                 "move": move, "move_change_1d_pct": move1},
        sources=["yfinance"], freshness=_availability(vix, move),
    )


def score_breadth(data: dict[str, Any]) -> BlockResult:
    rsp_rel = _relative_return(data, "RSP", "SPY")
    iwm_rel = _relative_return(data, "IWM", "SPY")
    cyc_rel = _relative_return(data, "XLY", "XLP")
    bank_rel = _relative_return(data, "KBE", "SPY")
    indices = ("SPY", "QQQ", "RSP", "IWM", "SOXQ", "KBE")
    above50 = [
        (data.get("market", {}).get(ticker) or {}).get("above_50dma")
        if (data.get("market", {}).get(ticker) or {}).get("freshness") == "FRESH"
        else None
        for ticker in indices
    ]
    known = [x for x in above50 if x is not None]
    proxy_pct = round(sum(bool(x) for x in known) / len(known) * 100, 1) if known else None
    values = [rsp_rel, iwm_rel, cyc_rel, bank_rel, proxy_pct]
    if sum(x is not None for x in values) < 2:
        return BlockResult(55, "UNAVAILABLE",
                           "Breadth proxies unavailable; healthy breadth is not assumed.",
                           missing=["equal-weight/small-cap/cyclical breadth"], sources=["yfinance"])
    score = 25.0
    for value in (rsp_rel, iwm_rel, cyc_rel, bank_rel):
        if value is None:
            continue
        score += 12 if value <= -5 else 6 if value <= -2 else -3 if value >= 2 else 0
    if proxy_pct is not None:
        score += 25 if proxy_pct < 35 else 12 if proxy_pct < 55 else -8 if proxy_pct >= 80 else 0
    score = _clamp(score)
    return BlockResult(
        score, "NARROWING" if score >= 55 else "HEALTHY",
        "Index strength is not broadly confirmed." if score >= 55
        else "Proxy breadth remains constructive.",
        metrics={"rsp_vs_spy_20d_pct": rsp_rel, "iwm_vs_spy_20d_pct": iwm_rel,
                 "cyclical_vs_defensive_20d_pct": cyc_rel,
                 "banks_vs_spy_20d_pct": bank_rel,
                 "proxy_above_50dma_pct": proxy_pct,
                 "note": "ETF proxy breadth; unavailable inputs are never treated as healthy"},
        sources=["yfinance"], freshness="DAILY",
        missing=["S&P 500 constituent breadth", "advance/decline", "new highs/new lows"],
    )


def score_trend_momentum(data: dict[str, Any]) -> BlockResult:
    tickers = ("SPY", "QQQ", "RSP", "IWM", "SOXQ")
    records = [data.get("market", {}).get(ticker) or {} for ticker in tickers]
    known = [
        record for record in records
        if record.get("price") is not None and record.get("freshness") == "FRESH"
    ]
    if len(known) < 3:
        return BlockResult(55, "UNAVAILABLE",
                           "Major-index trend data insufficient.",
                           missing=["US index trends"], sources=["yfinance"])
    score = 20.0
    below50 = sum(record.get("above_50dma") is False for record in known)
    below200 = sum(record.get("above_200dma") is False for record in known)
    max_drawdown = min((_number(record.get("drawdown_from_high_pct")) or 0) for record in known)
    overextended = sum(
        (_number(record.get("distance_50dma_pct")) or 0) >= 8 for record in known
    )
    score += below50 / len(known) * 35
    score += below200 / len(known) * 35
    score += 20 if max_drawdown <= -15 else 10 if max_drawdown <= -8 else 0
    score += min(overextended * 4, 12)
    score = _clamp(score)
    return BlockResult(
        score, "DOWNTREND" if score >= 65 else "EXTENDED" if overextended >= 2 else "UPTREND",
        "Major trends are deteriorating." if score >= 65
        else "Momentum is extended." if overextended >= 2
        else "Major trends remain constructive.",
        metrics={
            ticker: {
                key: (data.get("market", {}).get(ticker) or {}).get(key)
                for key in ("price", "above_50dma", "above_200dma",
                            "drawdown_from_high_pct", "rsi", "change_20d_pct",
                            "change_60d_pct", "realised_volatility_20d_pct")
            } for ticker in tickers
        },
        sources=["yfinance"], freshness="DAILY",
    )


def score_macro_growth(data: dict[str, Any]) -> BlockResult:
    unrate = _metric(data, "fred", "UNRATE")
    unrate20 = _metric(data, "fred", "UNRATE", "change_20")
    claims = _metric(data, "fred", "ICSA")
    claims20 = _metric(data, "fred", "ICSA", "change_20")
    sahm = _metric(data, "fred", "SAHMREALTIME")
    nfci = _metric(data, "fred", "NFCI")
    known = [x for x in (unrate, claims, sahm, nfci) if x is not None]
    if len(known) < 2:
        return BlockResult(55, "UNAVAILABLE",
                           "Macro growth data insufficient; no expansion assumption made.",
                           missing=["labour/Sahm/financial conditions"], sources=["FRED"])
    score = 20.0
    if sahm is not None:
        score += 40 if sahm >= 0.5 else 20 if sahm >= 0.35 else 0
    if unrate20 is not None and unrate20 >= 0.3:
        score += 15
    if claims20 is not None and claims is not None and claims20 / max(claims - claims20, 1) >= 0.10:
        score += 15
    if nfci is not None and nfci > 0:
        score += 10
    score = _clamp(score)
    return BlockResult(
        score, "RECESSION_RISK" if score >= 70 else "SLOWING" if score >= 45 else "STABLE",
        "Growth/recession risk is rising." if score >= 45 else "Macro growth is not signalling recession.",
        metrics={"unemployment_pct": unrate, "unemployment_change_20obs": unrate20,
                 "initial_claims": claims, "claims_change_20obs": claims20,
                 "sahm_rule": sahm, "nfci": nfci,
                 "growth_slowdown": score >= 45,
                 "recession_risk": score >= 70},
        sources=["FRED"], freshness="MIXED_FREQUENCY",
        missing=[
            name for name, value in (
                ("Sahm Rule", sahm), ("unemployment", unrate),
                ("initial claims", claims), ("financial conditions", nfci),
            ) if value is None
        ],
    )


def score_inflation_commodities(data: dict[str, Any]) -> BlockResult:
    wti = _metric(data, "market", "CL=F", "price")
    wti1 = _metric(data, "market", "CL=F", "change_1d_pct")
    wti5 = _metric(data, "market", "CL=F", "change_5d_pct")
    wti20 = _metric(data, "market", "CL=F", "change_20d_pct")
    gold20 = _metric(data, "market", "GC=F", "change_20d_pct")
    copper20 = _metric(data, "market", "HG=F", "change_20d_pct")
    breakeven = _metric(data, "fred", "T10YIE")
    if wti is None and breakeven is None:
        return BlockResult(50, "UNAVAILABLE",
                           "Commodity/inflation inputs unavailable.",
                           missing=["oil/inflation breakeven"], sources=["yfinance", "FRED"])
    score = 20.0
    oil_shock = (
        "SEVERE" if (wti1 or 0) >= 10 or (wti5 or 0) >= 18 else
        "ELEVATED" if (wti1 or 0) >= 6 or (wti20 or 0) >= 15 else "NO"
    )
    score += 40 if oil_shock == "SEVERE" else 22 if oil_shock == "ELEVATED" else 0
    if wti is not None and wti >= 100:
        score += 15
    if breakeven is not None and breakeven >= 2.7:
        score += 15
    if copper20 is not None and copper20 <= -10:
        score += 10
    if gold20 is not None and gold20 >= 10:
        score += 8
    score = _clamp(score)
    return BlockResult(
        score, "SHOCK" if score >= 65 else "PRESSURE" if score >= 45 else "OK",
        "Oil/commodity inflation pressure is material." if score >= 45
        else "No acute commodity inflation shock.",
        metrics={"wti": wti, "wti_change_1d_pct": wti1,
                 "wti_change_5d_pct": wti5, "wti_change_20d_pct": wti20,
                 "oil_shock_status": oil_shock, "gold_change_20d_pct": gold20,
                 "copper_change_20d_pct": copper20,
                 "inflation_breakeven_10y": breakeven,
                 "growth_signal_from_copper": "WEAK" if copper20 is not None and copper20 <= -10
                 else "POSITIVE" if copper20 is not None and copper20 >= 8 else "NEUTRAL",
                 "gold_risk_signal": "RISING" if gold20 is not None and gold20 >= 10 else "NEUTRAL"},
        sources=["yfinance", "FRED"], freshness="DAILY",
    )


def score_global_markets(data: dict[str, Any]) -> BlockResult:
    regions = {
        "US": "SPY", "Europe": "VGK", "China_HK": "FXI",
        "Japan": "EWJ", "Emerging": "EEM",
    }
    metrics: dict[str, Any] = {}
    scores: list[float] = []
    for region, ticker in regions.items():
        row = data.get("market", {}).get(ticker) or {}
        if row.get("price") is None or row.get("freshness") != "FRESH":
            metrics[region] = {"status": "UNAVAILABLE"}
            continue
        score = 15.0
        if row.get("above_50dma") is False:
            score += 30
        if row.get("above_200dma") is False:
            score += 35
        drawdown = _number(row.get("drawdown_from_high_pct"))
        if drawdown is not None and drawdown <= -15:
            score += 20
        scores.append(_clamp(score))
        metrics[region] = {
            "ticker": ticker,
            "trend": "DOWN" if row.get("above_50dma") is False else "UP",
            "drawdown_pct": drawdown,
            "momentum_20d_pct": row.get("change_20d_pct"),
            "risk_score": round(_clamp(score), 1),
        }
    if len(scores) < 3:
        return BlockResult(55, "UNAVAILABLE", "Global region coverage is insufficient.",
                           metrics=metrics, missing=["three or more regions"], sources=["yfinance"])
    score = float(np.mean(scores))
    return BlockResult(
        score, "BROAD_STRESS" if score >= 65 else "MIXED" if score >= 40 else "CONSTRUCTIVE",
        "Weakness is broad across regions." if score >= 65
        else "Regional signals are mixed." if score >= 40
        else "Global trends are broadly constructive.",
        metrics=metrics, sources=["yfinance"], freshness="DAILY",
    )


def score_positioning_concentration(data: dict[str, Any]) -> BlockResult:
    qqq_rsp = _relative_return(data, "QQQ", "RSP", "change_60d_pct")
    sox_spy = _relative_return(data, "SOXQ", "SPY", "change_60d_pct")
    qqq_spy = _relative_return(data, "QQQ", "SPY", "change_60d_pct")
    known = [x for x in (qqq_rsp, sox_spy, qqq_spy) if x is not None]
    if not known:
        return BlockResult(50, "UNAVAILABLE",
                           "Reliable positioning proxies unavailable; no guess made.",
                           missing=["cap/equal-weight and AI concentration proxies"],
                           sources=["yfinance"])
    score = 20.0
    score += 25 if qqq_rsp is not None and qqq_rsp >= 10 else 10 if qqq_rsp and qqq_rsp >= 5 else 0
    score += 25 if sox_spy is not None and sox_spy >= 15 else 10 if sox_spy and sox_spy >= 8 else 0
    score += 15 if qqq_spy is not None and qqq_spy >= 8 else 0
    score = _clamp(score)
    return BlockResult(
        score, "CONCENTRATED" if score >= 55 else "BALANCED",
        "AI/large-cap leadership is concentrated." if score >= 55
        else "Proxy concentration is not extreme.",
        metrics={"qqq_vs_rsp_60d_pct": qqq_rsp, "semis_vs_spy_60d_pct": sox_spy,
                 "qqq_vs_spy_60d_pct": qqq_spy,
                 "note": "price-based positioning proxy; no fabricated flow data"},
        sources=["yfinance"], freshness="DAILY",
        missing=["direct fund-flow data", "margin debt", "leveraged ETF activity"],
    )


def portfolio_vulnerability(cfg, conn, data: dict[str, Any]) -> dict[str, Any]:
    from services import core_ig_qs
    ig_qs_active = core_ig_qs.enabled(cfg)
    holdings = core_ig_qs.active_portfolio_holdings(cfg, conn)
    history: dict[str, pd.Series] = data.get("_history", {})
    spy_returns = history.get("SPY", pd.Series(dtype=float)).pct_change().dropna()
    positions: list[dict[str, Any]] = []
    total = 0.0
    for holding in holdings:
        ticker = str(holding["ticker"]).upper()
        row = data.get("market", {}).get(ticker) or {}
        price = (
            _number(row.get("price")) if row.get("freshness") == "FRESH" else None
        ) or _number(holding.get("avg_price"))
        value = float(holding.get("quantity") or 0) * float(price or 0)
        total += value
        beta = None
        series = history.get(ticker)
        if series is not None and len(series) >= 60 and len(spy_returns) >= 60:
            joined = pd.concat(
                [series.pct_change().rename("asset"), spy_returns.rename("spy")],
                axis=1, join="inner",
            ).dropna().tail(126)
            if len(joined) >= 40 and joined["spy"].var() > 0:
                beta = float(joined.cov().loc["asset", "spy"] / joined["spy"].var())
        positions.append({
            "ticker": ticker, "sector": holding.get("sector"),
            "mode": holding.get("mode") or "core", "market_value": round(value, 2),
            "beta": round(beta, 2) if beta is not None else None,
            "drawdown_pct": row.get("drawdown_from_high_pct"),
        })
    cash = None if ig_qs_active else float(db.cash_balance(conn))
    cash_known = cash is not None
    cash_amount = float(cash or 0.0)
    base = total + cash_amount
    cluster = set((getattr(cfg, "correlation_guardrail", {}) or {}).get("ai_capex_cluster", []))
    ai_value = sum(item["market_value"] for item in positions if item["sector"] in cluster)
    semi_value = sum(item["market_value"] for item in positions
                     if item["sector"] == "ai_semiconductors")
    spec_value = sum(item["market_value"] for item in positions if item["mode"] == "speculative")
    sector_values: dict[str, float] = {}
    for item in positions:
        sector = str(item["sector"] or "unassigned")
        sector_values[sector] = sector_values.get(sector, 0.0) + item["market_value"]
    weighted_beta = (
        sum(item["market_value"] * float(item["beta"]) for item in positions
            if item["beta"] is not None)
        / max(sum(item["market_value"] for item in positions if item["beta"] is not None), 1)
    )
    concentration = max(sector_values.values(), default=0.0) / base * 100 if base else 0.0
    ai_pct = ai_value / base * 100 if base else 0.0
    semi_pct = semi_value / base * 100 if base else 0.0
    spec_pct = spec_value / base * 100 if base else 0.0
    cash_pct = cash_amount / base * 100 if base and cash_known else None
    drawdowns = [_number(item["drawdown_pct"]) for item in positions]
    worst_drawdown = min((x for x in drawdowns if x is not None), default=0.0)
    score = 15.0
    score += 25 if weighted_beta >= 1.3 else 12 if weighted_beta >= 1.05 else 0
    score += 25 if ai_pct >= 50 else 12 if ai_pct >= 35 else 0
    score += 15 if concentration >= 35 else 8 if concentration >= 25 else 0
    score += 12 if spec_pct >= 15 else 0
    score += 10 if cash_known and cash_pct is not None and cash_pct < 5 else 0
    score += 10 if worst_drawdown <= -20 else 0
    score = _clamp(score)
    status = "HIGH" if score >= 65 else "MEDIUM" if score >= 40 else "LOW"
    return {
        "score": round(score, 2), "status": status,
        "portfolio_value_usd": round(total, 2), "cash_usd": round(cash, 2) if cash_known else None,
        "cash_reserve_pct": round(cash_pct, 2) if cash_pct is not None else None,
        "cash_balance_known": cash_known,
        "portfolio_beta": round(weighted_beta, 2),
        "ai_capex_exposure_pct": round(ai_pct, 2),
        "semiconductor_exposure_pct": round(semi_pct, 2),
        "speculative_growth_exposure_pct": round(spec_pct, 2),
        "largest_sector_pct": round(concentration, 2),
        "worst_position_drawdown_pct": round(worst_drawdown, 2),
        "stress_loss_10pct_market_usd": round(total * max(weighted_beta, 0) * 0.10, 2),
        "positions": positions,
    }


def score_portfolio_vulnerability(portfolio_risk: dict[str, Any]) -> BlockResult:
    return BlockResult(
        float(portfolio_risk.get("score") or 50),
        str(portfolio_risk.get("status") or "UNAVAILABLE"),
        "Portfolio vulnerability reflects beta, concentration, cash and speculative exposure.",
        metrics={k: v for k, v in portfolio_risk.items() if k != "positions"},
        sources=["portfolio.db", "yfinance"], freshness="CURRENT",
    )


def build_blocks(cfg, conn, data: dict[str, Any]) -> tuple[dict[str, BlockResult], dict[str, Any]]:
    try:
        portfolio_risk = portfolio_vulnerability(cfg, conn, data)
    except Exception as exc:
        log.exception("global risk portfolio vulnerability failed")
        portfolio_risk = {
            "score": 55.0, "status": "UNAVAILABLE",
            "error": str(exc), "positions": [],
        }
    blocks = {
        "valuation": score_valuation(data),
        "credit": score_credit(data),
        "rates_liquidity": score_rates_liquidity(data),
        "volatility": score_volatility(data),
        "breadth": score_breadth(data),
        "trend_momentum": score_trend_momentum(data),
        "macro_growth": score_macro_growth(data),
        "inflation_commodities": score_inflation_commodities(data),
        "global_markets": score_global_markets(data),
        "positioning_concentration": score_positioning_concentration(data),
        "portfolio_vulnerability": score_portfolio_vulnerability(portfolio_risk),
    }
    return blocks, portfolio_risk


def weighted_score(settings: dict[str, Any],
                   blocks: dict[str, BlockResult]) -> float:
    weights = {**DEFAULT_WEIGHTS, **(settings.get("weights") or {})}
    total_weight = sum(max(float(weights.get(name, 0.0)), 0.0) for name in blocks)
    if total_weight <= 0:
        return 50.0
    value = sum(
        block.score * max(float(weights.get(name, 0.0)), 0.0)
        for name, block in blocks.items()
    ) / total_weight
    return round(_clamp(value), 2)


def _weighted_component_score(blocks: dict[str, BlockResult],
                              weights: dict[str, float]) -> float:
    selected = {
        name: max(float(weight), 0.0)
        for name, weight in weights.items()
        if name in blocks and max(float(weight), 0.0) > 0
    }
    total_weight = sum(selected.values())
    if total_weight <= 0:
        return 50.0
    return round(_clamp(sum(
        blocks[name].score * weight for name, weight in selected.items()
    ) / total_weight), 2)


def component_scores(settings: dict[str, Any],
                     blocks: dict[str, BlockResult]) -> dict[str, Any]:
    structural_weights = {
        **DEFAULT_STRUCTURAL_WEIGHTS,
        **(settings.get("structural_weights") or {}),
    }
    tactical_weights = {
        **DEFAULT_TACTICAL_WEIGHTS,
        **(settings.get("tactical_weights") or {}),
    }
    structural = _weighted_component_score(blocks, structural_weights)
    tactical = _weighted_component_score(blocks, tactical_weights)
    return {
        "structural_score": structural,
        "structural_status": (
            "LOW" if structural < 25 else
            "MODERATE" if structural < 40 else
            "ELEVATED" if structural < 55 else
            "HIGH" if structural < 70 else
            "EXTREME"
        ),
        "tactical_score": tactical,
        "tactical_regime": raw_regime_for_score(settings, tactical),
    }


def raw_regime_for_score(settings: dict[str, Any], score: float) -> str:
    thresholds = settings.get("thresholds", {})
    if score <= float(thresholds.get("normal_max", 24)):
        return "NORMAL"
    if score <= float(thresholds.get("elevated_max", 39)):
        return "ELEVATED"
    if score <= float(thresholds.get("overheated_max", 54)):
        return "OVERHEATED"
    if score <= float(thresholds.get("correction_risk_max", 69)):
        return "CORRECTION_RISK"
    if score <= float(thresholds.get("crisis_watch_max", 84)):
        return "CRISIS_WATCH"
    return "CRISIS"


def confirm_tactical_regime(global_raw_regime: str, tactical_regime: str) -> tuple[str, list[str]]:
    """Prevent long-lived valuation heat from masquerading as acute stress.

    Tactical CORRECTION_RISK+ can independently escalate the effective
    regime. Conversely, a high blended score without tactical confirmation
    is capped at OVERHEATED and therefore cannot trigger broad size cuts or
    an LLM escalation.
    """
    global_idx = REGIME_INDEX.get(global_raw_regime, REGIME_INDEX["ELEVATED"])
    tactical_idx = REGIME_INDEX.get(tactical_regime, REGIME_INDEX["ELEVATED"])
    correction_idx = REGIME_INDEX["CORRECTION_RISK"]
    if tactical_idx >= correction_idx:
        confirmed = REGIMES[max(global_idx, tactical_idx)]
        return confirmed, [f"acute regime confirmed by tactical stress: {tactical_regime}"]
    if global_idx >= correction_idx:
        return "OVERHEATED", [
            f"blended {global_raw_regime} capped at OVERHEATED; "
            f"tactical stress is only {tactical_regime}"
        ]
    return global_raw_regime, [
        f"tactical stress {tactical_regime}; no acute broad-risk restriction"
    ]


def _parse_json(value: str | None, default: Any) -> Any:
    try:
        return json.loads(value or "")
    except (TypeError, ValueError, json.JSONDecodeError):
        return default


def apply_hysteresis(settings: dict[str, Any], raw_regime: str, score: float,
                     history: list[Any], *, shock: bool = False) -> tuple[str, list[str]]:
    if not history:
        return raw_regime, ["initial snapshot"]
    previous = str(history[0]["regime"])
    previous_score = _number(history[0]["global_score"]) or score
    if previous not in REGIME_INDEX:
        previous = raw_regime
    old_idx = REGIME_INDEX[previous]
    new_idx = REGIME_INDEX[raw_regime]
    if new_idx == old_idx:
        return previous, ["regime unchanged"]
    hysteresis = settings.get("hysteresis", {})
    strong_delta = float(hysteresis.get("strong_shock_score_change", 12))
    if shock or score - previous_score >= strong_delta or new_idx - old_idx >= 2:
        return raw_regime, ["strong shock bypassed hysteresis"]
    if new_idx > old_idx:
        required = max(int(hysteresis.get("upgrade_confirmations", 2)), 1)
        prior_raw = [
            str(row["raw_regime"] or row["regime"]) for row in history[:required - 1]
        ]
        confirmations = 1 + sum(
            REGIME_INDEX.get(name, 0) >= new_idx for name in prior_raw
        )
        if confirmations >= required:
            return raw_regime, [f"risk upgrade confirmed by {confirmations} snapshots"]
        return previous, [f"upgrade pending confirmation {confirmations}/{required}"]
    required = max(int(hysteresis.get("recovery_confirmations", 3)), 1)
    prior_raw = [
        str(row["raw_regime"] or row["regime"]) for row in history[:required - 1]
    ]
    confirmations = 1 + sum(
        REGIME_INDEX.get(name, len(REGIMES)) <= new_idx for name in prior_raw
    )
    if confirmations >= required:
        return raw_regime, [f"recovery confirmed by {confirmations} snapshots"]
    return previous, [f"recovery pending confirmation {confirmations}/{required}"]


def policy_for_regime(settings: dict[str, Any], regime: str, *,
                      structural_score: float | None = None,
                      tactical_score: float | None = None,
                      tactical_regime: str | None = None) -> dict[str, Any]:
    defaults = {
        "NORMAL": (1.0, 1.0, 1.0, "ALLOWED", "ALLOWED", 10),
        "ELEVATED": (1.0, 1.0, 1.0, "ALLOWED", "SELECTIVE", 10),
        # OVERHEATED is a structural warning, not a market-timing signal.
        # Keep normal sizing and restrict only extended breakout entries.
        "OVERHEATED": (1.0, 1.0, 1.0, "SELECTIVE", "DO_NOT_CHASE", 12),
        "CORRECTION_RISK": (0.75, 0.6, 0.5, "RESTRICTED",
                            "BLOCKED_UNLESS_EXCEPTIONAL", 20),
        "CRISIS_WATCH": (0.5, 0.25, 0.0, "BLOCKED", "BLOCKED", 25),
        "CRISIS": (0.25, 0.0, 0.0, "BLOCKED", "BLOCKED", 30),
    }
    base = defaults.get(regime, defaults["ELEVATED"])
    output = {
        "core_dca_multiplier": base[0],
        "opportunity_size_multiplier": base[1],
        "speculative_size_multiplier": base[2],
        "new_speculative_entries": base[3],
        "breakout_entries": base[4],
        "minimum_cash_reserve_pct": base[5],
        "policy_basis": "tactical_stress",
        "structural_risk_score": structural_score,
        "tactical_risk_score": tactical_score,
        "tactical_regime": tactical_regime,
        "broad_size_reduction_active": regime in ESCALATION_REGIMES,
        "manual_review_required": True,
        "automatic_trades": 0,
    }
    configured = (settings.get("policy") or {}).get(regime, {})
    if isinstance(configured, dict):
        output.update(configured)
    # These fields describe the current calculation and cannot be overridden
    # by stale YAML values or by any LLM response.
    output["policy_basis"] = "tactical_stress"
    output["structural_risk_score"] = structural_score
    output["tactical_risk_score"] = tactical_score
    output["tactical_regime"] = tactical_regime
    output["broad_size_reduction_active"] = regime in ESCALATION_REGIMES
    output["manual_review_required"] = True
    output["automatic_trades"] = 0
    return output


def _data_quality(settings: dict[str, Any],
                  blocks: dict[str, BlockResult], data: dict[str, Any]) -> dict[str, Any]:
    unavailable = [name for name, block in blocks.items()
                   if block.status == "UNAVAILABLE"]
    critical_missing = [name for name in unavailable if name in CRITICAL_BLOCKS]
    stale_metrics: list[str] = []
    unavailable_metrics: list[str] = []
    for section in ("market", "fred", "valuation"):
        for name, record in (data.get(section) or {}).items():
            if not isinstance(record, dict):
                continue
            freshness = record.get("freshness")
            if freshness == "STALE":
                stale_metrics.append(f"{section}:{name}")
            elif freshness == "UNAVAILABLE":
                unavailable_metrics.append(f"{section}:{name}")
    known_limitations = sum(len(block.missing) for block in blocks.values())
    max_missing = int((settings.get("data_quality") or {}).get(
        "max_missing_critical_blocks", 2
    ))
    degraded = len(critical_missing) > max_missing
    partial = bool(unavailable or stale_metrics or unavailable_metrics
                   or known_limitations or data.get("errors"))
    return {
        "status": "DATA_DEGRADED" if degraded else "PARTIAL" if partial else "OK",
        "unavailable_blocks": unavailable,
        "critical_missing_blocks": critical_missing,
        "stale_metrics": stale_metrics,
        "unavailable_metrics": unavailable_metrics,
        "known_limitations_count": known_limitations,
        "errors": data.get("errors") or [],
        "confidence": round(max(
            0.0, 100.0 - 8.0 * len(unavailable)
            - 12.0 * len(critical_missing) - 2.0 * len(stale_metrics)
            - 1.5 * len(unavailable_metrics) - min(known_limitations, 12),
        ), 1),
    }


def _change_reasons(blocks: dict[str, BlockResult],
                    previous_blocks: dict[str, Any]) -> list[str]:
    changes: list[tuple[float, str]] = []
    for name, block in blocks.items():
        old = _number((previous_blocks.get(name) or {}).get("score"))
        if old is None:
            continue
        delta = block.score - old
        if abs(delta) >= 4:
            changes.append((abs(delta), f"{name}: {delta:+.1f}"))
    return [text for _, text in sorted(changes, reverse=True)[:5]]


def evaluate(cfg, conn, *, report_type: str = "manual",
             now: datetime | None = None, data: dict[str, Any] | None = None,
             persist: bool = True, force_regime: str | None = None) -> dict[str, Any]:
    started = time.perf_counter()
    settings = _cfg(cfg)
    now = now or datetime.now(UTC)
    data = data or GlobalRiskDataSource(cfg, conn).fetch(now=now)
    blocks, portfolio_risk = build_blocks(cfg, conn, data)
    score = weighted_score(settings, blocks)
    components = component_scores(settings, blocks)
    blended_raw_regime = raw_regime_for_score(settings, score)
    if force_regime:
        raw_regime = force_regime
        tactical_reasons = [f"forced acceptance scenario: {force_regime}"]
        components["tactical_regime"] = force_regime
    else:
        raw_regime, tactical_reasons = confirm_tactical_regime(
            blended_raw_regime, str(components["tactical_regime"])
        )
    try:
        history = db.global_market_risk_snapshots(conn, limit=6)
    except Exception:
        log.exception("global risk history read failed")
        history = []
    previous = history[0] if history else None
    regime, reasons = apply_hysteresis(
        settings, raw_regime, score, history,
        shock=bool(force_regime and previous and force_regime != previous["regime"]),
    )
    reasons = tactical_reasons + reasons
    quality = _data_quality(settings, blocks, data)
    if quality["status"] == "DATA_DEGRADED":
        if previous and str(previous["regime"]) in REGIME_INDEX:
            regime = str(previous["regime"])
            reasons.append("critical data degraded; previous regime retained")
        else:
            fallback = str((settings.get("data_quality") or {}).get(
                "degraded_fallback_regime", "ELEVATED"
            ))
            regime = fallback if fallback in REGIME_INDEX else "ELEVATED"
            reasons.append("critical data degraded; conservative fallback regime used")
    previous_blocks = _parse_json(previous["blocks_json"], {}) if previous else {}
    changes = _change_reasons(blocks, previous_blocks)
    reasons = list(dict.fromkeys(changes + reasons))
    policy = policy_for_regime(
        settings, regime,
        structural_score=float(components["structural_score"]),
        tactical_score=float(components["tactical_score"]),
        tactical_regime=str(components["tactical_regime"]),
    )
    snapshot = {
        "created_at": now.isoformat(timespec="seconds"),
        "report_type": report_type,
        "global_score": score,
        "structural_score": components["structural_score"],
        "structural_status": components["structural_status"],
        "tactical_score": components["tactical_score"],
        "tactical_regime": components["tactical_regime"],
        "blended_raw_regime": blended_raw_regime,
        "regime": regime,
        "raw_regime": raw_regime,
        "previous_score": _number(previous["global_score"]) if previous else None,
        "previous_regime": str(previous["regime"]) if previous else None,
        "score_change": round(score - float(previous["global_score"]), 2) if previous else None,
        "regime_changed": bool(previous and regime != previous["regime"]),
        "change_reasons": reasons,
        "blocks": {name: block.as_dict() for name, block in blocks.items()},
        "policy": policy,
        "portfolio_risk": portfolio_risk,
        "data_quality": quality,
        "metrics": {
            "market": data.get("market", {}),
            "fred": data.get("fred", {}),
            "valuation": data.get("valuation", {}),
            "upcoming_events": data.get("upcoming_events", {}),
            "fetched_at": data.get("fetched_at"),
        },
        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
        "snapshot_id": None,
    }
    if persist:
        try:
            snapshot["snapshot_id"] = db.save_global_market_risk_snapshot(conn, snapshot)
        except Exception as exc:
            log.exception("global risk snapshot persistence failed")
            snapshot["persistence_error"] = str(exc)
    return snapshot


def _bundle_hash(snapshot: dict[str, Any]) -> str:
    material = {
        "regime": snapshot.get("regime"),
        "score_band": int(float(snapshot.get("global_score") or 0) // 5) * 5,
        "structural_score_band": int(
            float(snapshot.get("structural_score") or 0) // 5
        ) * 5,
        "tactical_score_band": int(
            float(snapshot.get("tactical_score") or 0) // 5
        ) * 5,
        "tactical_regime": snapshot.get("tactical_regime"),
        "blocks": {
            name: {
                "score_band": int(float(block.get("score") or 0) // 5) * 5,
                "status": block.get("status"),
            }
            for name, block in sorted((snapshot.get("blocks") or {}).items())
        },
        "policy": snapshot.get("policy"),
        "portfolio_status": (snapshot.get("portfolio_risk") or {}).get("status"),
        "data_quality": (snapshot.get("data_quality") or {}).get("status"),
    }
    encoded = json.dumps(material, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def conditional_llm_review(cfg, conn, snapshot: dict[str, Any], *,
                           client=None) -> dict[str, Any]:
    settings = _cfg(cfg)
    llm_cfg = settings.get("llm", {})
    regime = str(snapshot.get("regime"))
    trigger_regimes = set(llm_cfg.get("trigger_regimes", ESCALATION_REGIMES))
    if not llm_cfg.get("enabled", True) or regime not in trigger_regimes:
        return {"status": "not_required", "called": False, "reason": "low_risk_regime"}
    bundle_hash = _bundle_hash(snapshot)
    now = datetime.now()
    ttl = timedelta(hours=float(llm_cfg.get("review_ttl_hours", 12)))
    try:
        previous = db.global_market_risk_llm_review_for_hash(
            conn, bundle_hash, (now - ttl).isoformat(timespec="seconds")
        )
    except Exception as exc:
        log.exception("global risk LLM dedupe read failed")
        return {"status": "db_unavailable", "called": False, "error": str(exc)}
    if previous:
        return {
            "status": "deduped", "called": False, "bundle_hash": bundle_hash,
            "review": _parse_json(previous["output_json"], {}),
            "agent_run_id": previous["agent_run_id"],
        }
    try:
        latest_review = db.latest_global_market_risk_llm_review(conn)
    except Exception as exc:
        log.exception("global risk LLM cooldown read failed")
        return {"status": "db_unavailable", "called": False, "error": str(exc)}
    cooldown = timedelta(minutes=float(llm_cfg.get("cooldown_minutes", 360)))
    repeat_delta = float(llm_cfg.get("minimum_score_change_for_repeat", 5))
    if latest_review:
        try:
            created = datetime.fromisoformat(str(latest_review["created_at"]))
            if now - created < cooldown and abs(float(snapshot.get("score_change") or 0)) < repeat_delta:
                return {
                    "status": "cooldown", "called": False,
                    "bundle_hash": bundle_hash,
                }
        except (TypeError, ValueError):
            pass
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        calls_today = db.global_market_risk_llm_calls_since(
            conn, day_start.isoformat(timespec="seconds")
        )
    except Exception as exc:
        log.exception("global risk LLM call-limit read failed")
        return {"status": "db_unavailable", "called": False, "error": str(exc)}
    if calls_today >= int(llm_cfg.get("max_calls_per_day", 2)):
        return {"status": "daily_limit", "called": False, "bundle_hash": bundle_hash}

    from services.agents.global_market_risk_agent import review

    started = time.perf_counter()
    result = review(cfg, conn, snapshot, client=client)
    latency = round((time.perf_counter() - started) * 1000, 1)
    data = result.get("data") if result.get("ok") else None
    try:
        snapshot_id = snapshot.get("snapshot_id")
        if snapshot_id is not None:
            exists = conn.execute(
                "SELECT 1 FROM global_market_risk_snapshots WHERE id=?",
                (snapshot_id,),
            ).fetchone()
            if exists is None:
                snapshot_id = None
        db.save_global_market_risk_llm_review(
            conn, snapshot_id=snapshot_id,
            agent_run_id=result.get("agent_run_id"), provider="openrouter",
            model=result.get("model"), verdict=(data or {}).get("verdict"),
            confidence=(data or {}).get("confidence"), output=data,
            bundle_hash=bundle_hash, latency_ms=latency,
            status="ok" if result.get("ok") else str(result.get("status") or "error"),
            error=result.get("error"),
        )
    except Exception:
        log.exception("global risk LLM review persistence failed")
    return {
        "status": "ok" if result.get("ok") else result.get("status", "error"),
        "called": True, "bundle_hash": bundle_hash,
        "review": data, "model": result.get("model"),
        "cost_usd": result.get("cost_usd", 0.0),
        "agent_run_id": result.get("agent_run_id"),
        "error": result.get("error"),
    }


def unknown_policy(cfg=None) -> dict[str, Any]:
    fallback = ((getattr(cfg, "global_market_risk_cfg", {}) or {}).get(
        "missing_snapshot_policy", {}) if cfg is not None else {})
    if not isinstance(fallback, dict):
        fallback = {}
    return {
        "global_risk_score": None, "market_regime": "GLOBAL_RISK_UNKNOWN",
        "structural_risk_score": None, "tactical_risk_score": None,
        "tactical_regime": "GLOBAL_RISK_UNKNOWN",
        "policy": {
            "core_dca_multiplier": float(fallback.get("core_dca_multiplier", 0.5)),
            "opportunity_size_multiplier": float(
                fallback.get("opportunity_size_multiplier", 0.25)
            ),
            "speculative_size_multiplier": float(
                fallback.get("speculative_size_multiplier", 0.0)
            ),
            "new_speculative_entries": str(
                fallback.get("new_speculative_entries", "BLOCKED")
            ),
            "breakout_entries": str(
                fallback.get("breakout_entries", "BLOCKED")
            ),
            "minimum_cash_reserve_pct": float(
                fallback.get("minimum_cash_reserve_pct", 10)
            ),
            "policy_basis": "missing_global_risk_fail_safe",
            "broad_size_reduction_active": True,
            "manual_review_required": True,
            "automatic_trades": 0,
        },
        "data_status": "UNAVAILABLE",
        "status": "GLOBAL_RISK_UNKNOWN",
    }


def latest_policy(conn, cfg=None, *, as_of: str | None = None) -> dict[str, Any]:
    try:
        row = (db.latest_global_market_risk_snapshot_as_of(conn, as_of)
               if as_of else db.latest_global_market_risk_snapshot(conn))
    except Exception as exc:
        log.exception("global risk policy read failed")
        row = None
    if row is None:
        return unknown_policy(cfg)
    return {
        "global_risk_score": _number(row["global_score"]),
        "structural_risk_score": _number(row["structural_score"]),
        "tactical_risk_score": _number(row["tactical_score"]),
        "tactical_regime": row["tactical_regime"],
        "market_regime": row["regime"],
        "policy": _parse_json(row["policy_json"], {}),
        "data_quality": _parse_json(row["data_quality_json"], {}),
        "created_at": row["created_at"],
        "snapshot_id": row["id"],
        "status": "OK",
    }


def apply_signal_policy(signal: Any, policy_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Downgrade-only mutation of a TradeSignal-like object."""
    regime = policy_snapshot.get("market_regime")
    policy = policy_snapshot.get("policy") or {}
    mode = str(getattr(signal, "mode", "core"))
    multiplier_key = {
        "core": "core_dca_multiplier",
        "opportunity": "opportunity_size_multiplier",
        "speculative": "speculative_size_multiplier",
    }.get(mode, "core_dca_multiplier")
    multiplier = _clamp(_number(policy.get(multiplier_key)) or 0.0, 0.0, 1.0)
    unknown_risk = str(policy_snapshot.get("status") or "").upper() in {
        "NO_SNAPSHOT", "DATA_UNAVAILABLE", "GLOBAL_RISK_UNKNOWN"
    }
    original = float(getattr(signal, "amount_usd", 0.0) or 0.0)
    impact: list[str] = []
    action_before = str(getattr(signal, "action", "buy"))
    core_context = getattr(signal, "core_portfolio_context", {}) or {}
    if mode == "core" and core_context:
        local_raw = max(_number(core_context.get("local_amount_before_global_risk_usd")), 0.0)
        envelope = round(local_raw * multiplier, 2)
        final_amount = round(min(original, envelope), 2)
        setattr(signal, "amount_usd", final_amount)
        core_context["deterministic_global_risk_max_usd"] = envelope
        core_context["deterministic_max_amount_usd"] = envelope
        core_context["global_regime"] = regime or "DATA_DEGRADED"
        core_context["global_multiplier"] = multiplier
        setattr(signal, "core_portfolio_context", core_context)
        if final_amount < original:
            impact.append(f"size {original:.2f} -> {final_amount:.2f}")
    elif multiplier < 1.0:
        setattr(signal, "amount_usd", round(original * multiplier, 2))
        impact.append(f"size {original:.2f} -> {getattr(signal, 'amount_usd'):.2f}")
    if unknown_risk and mode == "opportunity" and action_before == "buy":
        setattr(signal, "action", "watch")
        impact.append("BUY downgraded to WATCH because Global Risk is UNKNOWN")
    setup = str(getattr(signal, "setup_type", "") or "").lower()
    breakout_policy = str(policy.get("breakout_entries", "ALLOWED"))
    spec_entries = str(policy.get("new_speculative_entries", "ALLOWED"))
    blocked = multiplier <= 0 or (mode == "speculative" and spec_entries == "BLOCKED")
    exceptional = (
        float(getattr(signal, "score", 0) or 0) >= 85
        and str(getattr(signal, "volume_tier", "")).lower() in {"high", "very high"}
        and str(getattr(signal, "chase_risk", "")).lower() == "low"
    )
    if action_before == "buy" and (
        blocked or ("breakout" in setup and breakout_policy == "BLOCKED")
        or ("breakout" in setup and breakout_policy == "BLOCKED_UNLESS_EXCEPTIONAL"
            and not exceptional)
    ):
        setattr(signal, "action", "watch")
        impact.append("BUY downgraded to WATCH by global policy")
    elif action_before == "buy" and "breakout" in setup and breakout_policy == "DO_NOT_CHASE":
        chase = str(getattr(signal, "chase_risk", "") or "").lower()
        if chase in {"medium", "high"}:
            setattr(signal, "action", "watch")
            impact.append("extended breakout downgraded to WATCH")
    setattr(signal, "global_risk_regime", regime)
    setattr(signal, "global_risk_score", policy_snapshot.get("global_risk_score"))
    setattr(signal, "global_structural_risk_score",
            policy_snapshot.get("structural_risk_score"))
    setattr(signal, "global_tactical_risk_score",
            policy_snapshot.get("tactical_risk_score"))
    setattr(signal, "global_tactical_regime",
            policy_snapshot.get("tactical_regime"))
    setattr(signal, "global_policy_basis",
            policy.get("policy_basis", "tactical_stress"))
    setattr(signal, "global_risk_multiplier", multiplier)
    setattr(signal, "global_policy_impact", "; ".join(impact) if impact else "No downgrade")
    return {
        "regime": regime, "multiplier": multiplier,
        "action_before": action_before, "action_after": getattr(signal, "action", action_before),
        "amount_before": original, "amount_after": getattr(signal, "amount_usd", original),
        "impact": impact,
    }


def armed_watch_activation_allowed(conn, mode: str, setup_type: str | None) -> tuple[bool, str]:
    snapshot = latest_policy(conn)
    policy = snapshot.get("policy") or {}
    regime = snapshot.get("market_regime")
    if mode == "speculative" and str(policy.get("new_speculative_entries")) == "BLOCKED":
        return False, f"global {regime}: new speculative entries blocked"
    breakout = "breakout" in str(setup_type or "").lower()
    breakout_policy = str(policy.get("breakout_entries", "ALLOWED"))
    if breakout and breakout_policy in {"BLOCKED", "BLOCKED_UNLESS_EXCEPTIONAL"}:
        return False, f"global {regime}: breakout activation {breakout_policy.lower()}"
    multiplier_key = {
        "core": "core_dca_multiplier",
        "opportunity": "opportunity_size_multiplier",
        "speculative": "speculative_size_multiplier",
    }.get(mode, "core_dca_multiplier")
    if (_number(policy.get(multiplier_key)) or 0.0) <= 0:
        return False, f"global {regime}: {mode} multiplier is zero"
    return True, f"global {regime or 'UNKNOWN'} policy allows revalidation"


def _regime_icon(regime: str) -> str:
    return {
        "NORMAL": "🟢", "ELEVATED": "🟡", "OVERHEATED": "🟠",
        "CORRECTION_RISK": "🔴", "CRISIS_WATCH": "🚨", "CRISIS": "🆘",
    }.get(regime, "⚪")


def _fmt(value: Any, suffix: str = "", digits: int = 2) -> str:
    number = _number(value)
    return f"{number:.{digits}f}{suffix}" if number is not None else "UNAVAILABLE"


def render_full(snapshot: dict[str, Any], llm_result: dict[str, Any] | None = None) -> str:
    blocks = snapshot.get("blocks") or {}
    policy = snapshot.get("policy") or {}
    portfolio = snapshot.get("portfolio_risk") or {}
    global_markets = (blocks.get("global_markets") or {}).get("metrics") or {}
    market_metrics = (snapshot.get("metrics") or {}).get("market") or {}
    credit = (blocks.get("credit") or {}).get("metrics") or {}
    rates = (blocks.get("rates_liquidity") or {}).get("metrics") or {}
    vol = (blocks.get("volatility") or {}).get("metrics") or {}
    breadth = (blocks.get("breadth") or {}).get("metrics") or {}
    commodities = (blocks.get("inflation_commodities") or {}).get("metrics") or {}
    regime = str(snapshot.get("regime"))
    change = snapshot.get("score_change")
    llm_status = (llm_result or {}).get("status", "not_required")
    lines = [
        "🌍 GLOBAL MARKET RISK — MORNING",
        f"Regime: {_regime_icon(regime)} {regime}",
        f"Risk Score: {float(snapshot.get('global_score') or 0):.0f}/100",
        f"Structural heat: {float(snapshot.get('structural_score') or 0):.0f}/100 "
        f"({snapshot.get('structural_status', 'UNAVAILABLE')})",
        f"Tactical stress: {float(snapshot.get('tactical_score') or 0):.0f}/100 "
        f"({snapshot.get('tactical_regime', 'UNAVAILABLE')})",
        f"Change: {change:+.1f}" if change is not None else "Change: initial snapshot",
        f"Data quality: {(snapshot.get('data_quality') or {}).get('status')} "
        f"({(snapshot.get('data_quality') or {}).get('confidence')}% confidence)",
        f"LLM Review: {llm_status}",
        "",
        "📊 MARKET SNAPSHOT",
        f"US futures: ES {_fmt((market_metrics.get('ES=F') or {}).get('change_1d_pct'), '%', 1)} | "
        f"NQ {_fmt((market_metrics.get('NQ=F') or {}).get('change_1d_pct'), '%', 1)} | "
        f"RTY {_fmt((market_metrics.get('RTY=F') or {}).get('change_1d_pct'), '%', 1)}",
    ]
    for region in ("US", "Europe", "China_HK", "Japan", "Emerging"):
        row = global_markets.get(region) or {}
        lines.append(
            f"{region.replace('_', '/')}: {row.get('trend', 'UNAVAILABLE')} | "
            f"drawdown {_fmt(row.get('drawdown_pct'), '%', 1)}"
        )
    lines += [
        "",
        "💳 CREDIT",
        f"US HY spread: {_fmt(credit.get('us_hy_oas_pct'), '%')} | "
        f"IG: {_fmt(credit.get('us_ig_oas_pct'), '%')} | "
        f"CCC: {_fmt(credit.get('ccc_oas_pct'), '%')}",
        f"Status: {(blocks.get('credit') or {}).get('status')} | "
        f"5d velocity {_fmt(credit.get('spread_velocity_bps'), ' bps', 1)}",
        "",
        "🏦 RATES & LIQUIDITY",
        f"2Y: {_fmt(rates.get('us_2y'), '%')} | 10Y: {_fmt(rates.get('us_10y'), '%')} | "
        f"30Y: {_fmt(rates.get('us_30y'), '%')}",
        f"10Y–2Y: {_fmt(rates.get('curve_10y_2y'), '%')} | "
        f"Signal: {rates.get('steepening_type') or rates.get('yield_curve_shape') or 'UNAVAILABLE'}",
        "",
        "📉 BREADTH",
        f"Proxy above 50DMA: {_fmt(breadth.get('proxy_above_50dma_pct'), '%', 1)}",
        f"Equal-weight vs cap-weight: {_fmt(breadth.get('rsp_vs_spy_20d_pct'), '%', 1)} | "
        f"Status: {(blocks.get('breadth') or {}).get('status')}",
        "",
        "🌡 VOLATILITY",
        f"VIX: {_fmt(vol.get('vix'))} | MOVE: {_fmt(vol.get('move'))} | "
        f"Term: {vol.get('vix_term_structure', 'UNAVAILABLE')}",
        f"Stress: {(blocks.get('volatility') or {}).get('status')}",
        "",
        "🛢 MACRO & COMMODITIES",
        f"WTI: {_fmt(commodities.get('wti'))} | "
        f"Oil shock: {commodities.get('oil_shock_status', 'UNAVAILABLE')}",
        f"Gold 20d: {_fmt(commodities.get('gold_change_20d_pct'), '%', 1)} | "
        f"Copper 20d: {_fmt(commodities.get('copper_change_20d_pct'), '%', 1)}",
        "",
        "💼 YOUR PORTFOLIO",
        f"Beta: {_fmt(portfolio.get('portfolio_beta'))} | "
        f"AI-capex: {_fmt(portfolio.get('ai_capex_exposure_pct'), '%', 1)} | "
        f"Semiconductors: {_fmt(portfolio.get('semiconductor_exposure_pct'), '%', 1)}",
        f"Cash: {_fmt(portfolio.get('cash_reserve_pct'), '%', 1)} | "
        f"Portfolio vulnerability: {portfolio.get('status', 'UNAVAILABLE')}",
        "",
        "🛡 SYSTEM POLICY",
        f"CORE DCA: {float(policy.get('core_dca_multiplier', 1)):.2f}×",
        f"Opportunity size: {float(policy.get('opportunity_size_multiplier', 1)):.2f}×",
        f"Speculative size: {float(policy.get('speculative_size_multiplier', 1)):.2f}×",
        f"Breakouts: {policy.get('breakout_entries')} | "
        f"Minimum cash reserve: {policy.get('minimum_cash_reserve_pct')}%",
        f"Policy basis: {policy.get('policy_basis', 'tactical_stress')} | "
        f"Broad size reduction: "
        f"{'ACTIVE' if policy.get('broad_size_reduction_active') else 'OFF'}",
        "",
        "🔎 MAIN REASONS",
    ]
    ranked = sorted(
        blocks.items(), key=lambda item: float(item[1].get("score") or 0), reverse=True
    )
    for index, (name, block) in enumerate(ranked[:4], 1):
        lines.append(f"{index}. {name}: {float(block.get('score') or 0):.0f}/100 — {block.get('comment')}")
    review = (llm_result or {}).get("review")
    if review:
        lines += [
            "",
            "🤖 LLM RISK REVIEW",
            f"Verdict: {review.get('verdict')} | Confidence: {review.get('confidence')}%",
            str(review.get("executive_summary") or ""),
        ]
        for action in (review.get("portfolio_actions") or [])[:4]:
            lines.append(f"• {action}")
    lines += ["", "Manual confirmation required. No automatic trades were placed."]
    return "\n".join(lines)


def render_compact(snapshot: dict[str, Any],
                   llm_result: dict[str, Any] | None = None) -> str:
    policy = snapshot.get("policy") or {}
    reasons = snapshot.get("change_reasons") or ["No material change"]
    change = snapshot.get("score_change")
    lines = [
        "🌎 PRE-US RISK UPDATE",
        f"Regime: {snapshot.get('regime')} — "
        f"{'changed' if snapshot.get('regime_changed') else 'unchanged'}",
        f"Score: {float(snapshot.get('global_score') or 0):.0f}/100 "
        f"({change:+.1f})" if change is not None
        else f"Score: {float(snapshot.get('global_score') or 0):.0f}/100",
        f"Structural {float(snapshot.get('structural_score') or 0):.0f} | "
        f"Tactical {float(snapshot.get('tactical_score') or 0):.0f} "
        f"({snapshot.get('tactical_regime', 'UNAVAILABLE')})",
        "Changed:",
    ]
    lines.extend(f"• {reason}" for reason in reasons[:4])
    lines += [
        "Risk limits only (not a trade signal):",
        f"CORE {float(policy.get('core_dca_multiplier', 1)):.2f}× | "
        f"OPP {float(policy.get('opportunity_size_multiplier', 1)):.2f}× | "
        f"SPEC {float(policy.get('speculative_size_multiplier', 1)):.2f}×",
    ]
    review = (llm_result or {}).get("review")
    if review:
        lines.append(
            f"LLM: {review.get('verdict')} ({review.get('confidence')}%) — "
            f"{review.get('executive_summary')}"
        )
    else:
        lines.append("No new escalation.")
    return "\n".join(lines)


def render_history(rows: Iterable[Any]) -> str:
    lines = ["🌍 GLOBAL RISK HISTORY"]
    for row in rows:
        change = ""
        if row["previous_score"] is not None:
            change = f" ({float(row['global_score']) - float(row['previous_score']):+.1f})"
        lines.append(
            f"{str(row['created_at'])[:16]} | {row['report_type']} | "
            f"{row['regime']} {float(row['global_score']):.0f}{change} | "
            f"S {_fmt(row['structural_score'], '', 0)} / "
            f"T {_fmt(row['tactical_score'], '', 0)}"
        )
    return "\n".join(lines)


def run(cfg, conn, *, report_type: str = "manual", send: bool = False,
        now: datetime | None = None, data: dict[str, Any] | None = None,
        client=None, force_regime: str | None = None) -> dict[str, Any]:
    try:
        db.init_db(conn)
    except Exception:
        log.exception("global risk schema init failed; continuing without persistence")
    snapshot = evaluate(
        cfg, conn, report_type=report_type, now=now, data=data,
        persist=True, force_regime=force_regime,
    )
    web_context: dict[str, Any] = {
        "status": "NOT_REQUIRED", "reason": "deterministic regime below web threshold",
        "deterministic_multiplier_changed": False,
    }
    if (force_regime is None
            and str(snapshot.get("regime") or "") in {"CORRECTION_RISK", "CRISIS_WATCH", "CRISIS"}):
        try:
            from services import web_research_gateway
            drivers = ", ".join(
                str(item) for item in (snapshot.get("key_risk_drivers") or [])[:5]
            ) or f"market regime {snapshot.get('regime')}"
            bundle = {
                "ticker": "MACRO", "company": "Global Market Risk",
                "universe": {"issuer_id": "MACRO:GLOBAL", "security_type": "macro"},
                "valuation_context": {"company_metadata": {}},
                "evidence_registry": [], "deterministic_floor": snapshot.get("regime"),
                "research_completeness": {"gap_audit": []},
            }
            web_context = web_research_gateway.gateway(cfg, conn).enrich(
                "MACRO", bundle, mode="GLOBAL_RISK", as_of=now,
                explicit_question=(
                    "Find primary official sources confirming the current market shock: "
                    + drivers
                ), requester="global_market_risk", persist=True,
            )
            web_context["deterministic_multiplier_changed"] = False
        except Exception as exc:
            web_context = {
                "status": "DATA_DEGRADED", "error": type(exc).__name__,
                "deterministic_multiplier_changed": False,
            }
    llm_result = conditional_llm_review(cfg, conn, snapshot, client=client)
    text = render_full(snapshot, llm_result) if report_type in {"morning", "manual", "shock"} \
        else render_compact(snapshot, llm_result)
    sent = False
    if send and getattr(cfg, "is_telegram_ready", lambda: False)():
        from services.digest import send_to_telegram

        sent = send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, text)
        if sent and snapshot.get("snapshot_id"):
            try:
                db.mark_global_market_risk_snapshot_sent(conn, int(snapshot["snapshot_id"]))
            except Exception:
                log.exception("global risk sent-state persistence failed")
    return {
        "status": "ok", "snapshot": snapshot, "llm": llm_result,
        "web_context": web_context,
        "text": text, "telegram_sent": sent, "automatic_trades": 0,
        "manual_confirmation_required": True,
    }


def shock_events(settings: dict[str, Any], data: dict[str, Any],
                 previous: Any | None = None) -> list[str]:
    alerts = settings.get("alerts", {})
    events: list[str] = []
    vix1 = _metric(data, "market", "^VIX", "change_1d_pct")
    move1 = _metric(data, "market", "^MOVE", "change_1d_pct")
    oil1 = _metric(data, "market", "CL=F", "change_1d_pct")
    spy1 = _metric(data, "market", "SPY", "change_1d_pct")
    hy5 = _metric(data, "fred", "BAMLH0A0HYM2", "change_5")
    if vix1 is not None and vix1 >= float(alerts.get("vix_1d_shock_pct", 20)):
        events.append(f"VIX shock {vix1:+.1f}%")
    if move1 is not None and move1 >= float(alerts.get("move_1d_shock_pct", 12)):
        events.append(f"MOVE shock {move1:+.1f}%")
    if oil1 is not None and abs(oil1) >= float(alerts.get("oil_1d_shock_pct", 7)):
        events.append(f"oil shock {oil1:+.1f}%")
    if spy1 is not None and spy1 <= float(alerts.get("major_index_1d_drop_pct", -3)):
        events.append(f"SPY drop {spy1:+.1f}%")
    if (hy5 is not None
            and hy5 * 100 >= float(alerts.get("credit_5d_widening_bps", 50))):
        events.append(f"US HY spread widened {hy5 * 100:+.0f} bps in 5 observations")
    if len(data.get("errors") or []) >= 2:
        events.append("systemic data conflict: multiple source groups failed")
    return events


def run_shock_monitor(cfg, conn, *, send: bool = False,
                      now: datetime | None = None) -> dict[str, Any]:
    settings = _cfg(cfg)
    data = GlobalRiskDataSource(cfg, conn).fetch(now=now, fast=True)
    events = shock_events(settings, data, db.latest_global_market_risk_snapshot(conn))
    if not events:
        return {"status": "quiet", "events": [], "telegram_sent": False,
                "automatic_trades": 0}
    cooldown_minutes = max(int(
        (settings.get("alerts") or {}).get("cooldown_minutes", 180)
    ), 0)
    if cooldown_minutes:
        since = (datetime.now() - timedelta(minutes=cooldown_minutes)).isoformat(
            timespec="seconds"
        )
        recent = conn.execute(
            """SELECT id FROM global_market_risk_alerts
               WHERE alert_type='SHOCK' AND created_at>=?
               ORDER BY id DESC LIMIT 1""",
            (since,),
        ).fetchone()
        if recent:
            return {
                "status": "cooldown", "events": events,
                "telegram_sent": False, "automatic_trades": 0,
            }
    full_data = GlobalRiskDataSource(cfg, conn).fetch(now=now, fast=False)
    result = run(cfg, conn, report_type="shock", send=False, now=now, data=full_data)
    snapshot = result["snapshot"]
    if snapshot.get("regime_changed"):
        events.append(
            f"regime changed {snapshot.get('previous_regime')} -> {snapshot.get('regime')}"
        )
    score_change = _number(snapshot.get("score_change"))
    score_jump = float((settings.get("alerts") or {}).get("score_jump_threshold", 10))
    if score_change is not None and score_change >= score_jump:
        events.append(f"global risk score jumped {score_change:+.1f}")
    message = (
        "🚨 GLOBAL RISK SHOCK\n"
        + "\n".join(f"• {event}" for event in events)
        + "\n\n"
        + render_compact(snapshot, result.get("llm"))
    )
    dedupe_material = f"{date.today().isoformat()}|{'|'.join(sorted(events))}|{snapshot['regime']}"
    dedupe_key = hashlib.sha256(dedupe_material.encode()).hexdigest()
    alert_id = None
    is_new = True
    try:
        alert_id, is_new = db.add_global_market_risk_alert(
            conn, snapshot_id=snapshot.get("snapshot_id"), alert_type="SHOCK",
            severity="HIGH", message=message, dedupe_key=dedupe_key,
        )
    except Exception:
        log.exception("global risk shock alert persistence failed")
    sent = False
    if is_new and send and getattr(cfg, "is_telegram_ready", lambda: False)():
        from services.digest import send_to_telegram

        sent = send_to_telegram(cfg.telegram_token, cfg.allowed_chat_id, message)
        if sent and alert_id is not None:
            try:
                db.mark_global_market_risk_alert_sent(conn, alert_id)
            except Exception:
                log.exception("global risk shock sent-state persistence failed")
    return {
        "status": "alert", "events": events, "snapshot": snapshot,
        "llm": result.get("llm"), "telegram_sent": sent,
        "automatic_trades": 0,
    }


def is_exchange_session(cfg, report_type: str,
                        when: datetime | None = None) -> bool:
    """Calendar-aware schedule gate; Cron only supplies a timezone-aware wakeup."""
    import exchange_calendars as xcals

    settings = _cfg(cfg)
    calendars = settings.get("calendars", {})
    name = calendars.get("europe", "XWAR") if report_type == "morning" \
        else calendars.get("us", "XNYS")
    when = when or datetime.now(WARSAW_TZ)
    session_date = pd.Timestamp(when.date())
    try:
        return bool(xcals.get_calendar(str(name)).is_session(session_date))
    except Exception:
        log.exception("global risk exchange-calendar check failed for %s", name)
        return when.weekday() < 5
