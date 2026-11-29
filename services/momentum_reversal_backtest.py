"""Point-in-time diagnostic replay for Momentum setup families.

This module is deliberately read-only.  It downloads adjusted 5-minute bars,
truncates every decision frame at the simulated timestamp, and evaluates the
same ``intraday_setup`` engine used by production.  Persisted news is attached
only when it was published before the signal; it never changes a historical
technical result retroactively.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd

from services import intraday_setup


DEFAULT_TICKERS = [
    "SPY", "QQQ", "IWM", "PLTR", "CRWD", "IONQ", "OKLO", "CLSK",
    "AAOI", "MRVL", "HPE", "ORCL", "MXL", "ONDS", "CRCL",
]


def download_frames(tickers: list[str], *, days: int = 45,
                    yf_module: Any | None = None) -> dict[str, pd.DataFrame]:
    if yf_module is None:
        import yfinance as yf_module
    ordered = list(dict.fromkeys(str(ticker).upper() for ticker in tickers if ticker))
    if "SPY" not in ordered:
        ordered.insert(0, "SPY")
    downloaded = yf_module.download(
        tickers=ordered, interval="5m", period="60d", auto_adjust=True,
        prepost=False, progress=False, threads=True, group_by="ticker", timeout=20,
    )
    output: dict[str, pd.DataFrame] = {}
    if downloaded is None or downloaded.empty:
        return output
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=max(int(days), 5))
    for ticker in ordered:
        try:
            if isinstance(downloaded.columns, pd.MultiIndex):
                frame = downloaded[ticker]
            elif len(ordered) == 1:
                frame = downloaded
            else:
                continue
            frame = frame.rename(columns=str.lower)
            frame = frame[[column for column in ("open", "high", "low", "close", "volume")
                           if column in frame.columns]].dropna(subset=["close"])
            if frame.index.tz is None:
                frame.index = frame.index.tz_localize("UTC")
            frame = frame[frame.index.tz_convert("UTC") >= cutoff]
            frame.attrs.update({"source": "yfinance", "feed": "historical_replay"})
            if not frame.empty:
                output[ticker] = frame
        except Exception:
            continue
    return output


def _daily_atr(prefix: pd.DataFrame, periods: int = 14) -> float | None:
    data = intraday_setup._normalise_frame(prefix)
    sessions = intraday_setup._sessions(data)
    if len(sessions) < 3:
        return None
    completed = sessions[:-1]
    rows = []
    for session in completed[-(periods + 1):]:
        rows.append({
            "high": float(session["high"].max()), "low": float(session["low"].min()),
            "close": float(session["close"].iloc[-1]),
        })
    daily = pd.DataFrame(rows)
    previous = daily["close"].shift(1)
    true_range = pd.concat([
        daily["high"] - daily["low"],
        (daily["high"] - previous).abs(),
        (daily["low"] - previous).abs(),
    ], axis=1).max(axis=1)
    value = true_range.tail(periods).mean()
    return float(value) if pd.notna(value) and value > 0 else None


def _trend_context(prefix: pd.DataFrame) -> dict[str, Any]:
    data = intraday_setup._normalise_frame(prefix)
    output: dict[str, Any] = {}
    for name, rule in (("15m", "15min"), ("1h", "60min")):
        pieces = []
        for session in intraday_setup._sessions(data):
            pieces.append(session.resample(rule, origin="start_day").agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum",
            }).dropna(subset=["close"]))
        bars = pd.concat(pieces).sort_index() if pieces else pd.DataFrame()
        if len(bars) < 12:
            output[name] = {"direction": "mixed"}
            continue
        close = bars["close"]
        fast = float(close.ewm(span=5, adjust=False).mean().iloc[-1])
        slow = float(close.ewm(span=12, adjust=False).mean().iloc[-1])
        slope = float(close.iloc[-1] - close.iloc[-3])
        direction = "up" if fast > slow and slope > 0 else "down" if fast < slow and slope < 0 else "mixed"
        output[name] = {"direction": direction}
    return output


def _outcome(frame: pd.DataFrame, timestamp: pd.Timestamp, bundle: dict[str, Any],
             *, short_swing_sessions: int = 7) -> dict[str, Any]:
    trade = bundle.get("trade") or {}
    tiers = trade.get("tiers") or []
    if not tiers:
        return {"outcome": "NO_PLAN"}
    entry = float(tiers[0]["entry"])
    stop = float(tiers[0]["stop"])
    target = float(tiers[0]["tp1"])
    direction = str(bundle.get("direction") or "long")
    later = frame[frame.index > timestamp]
    if str(bundle.get("horizon") or "INTRADAY") == "SHORT_SWING":
        future_dates = list(dict.fromkeys(later.index.date))[:max(int(short_swing_sessions), 1)]
        future = later[pd.Index(later.index.date).isin(future_dates)]
        expiry = "OPEN_HORIZON"
    else:
        future = later[later.index.date == timestamp.date()]
        expiry = "OPEN_EOD"
    if future.empty:
        return {"outcome": "NO_FUTURE_BARS"}
    risk = abs(entry - stop)
    mfe = 0.0
    mae = 0.0
    terminal = expiry
    exit_price = float(future["close"].iloc[-1])
    for _, row in future.iterrows():
        high, low = float(row["high"]), float(row["low"])
        if direction == "short":
            favorable, adverse = entry - low, high - entry
            stop_hit, target_hit = high >= stop, low <= target
        else:
            favorable, adverse = high - entry, entry - low
            stop_hit, target_hit = low <= stop, high >= target
        mfe = max(mfe, favorable)
        mae = max(mae, adverse)
        if stop_hit and target_hit:
            terminal, exit_price = "AMBIGUOUS_SAME_BAR", entry
            break
        if stop_hit:
            terminal, exit_price = "STOP", stop
            break
        if target_hit:
            terminal, exit_price = "TP1", target
            break
    pnl = (entry - exit_price) if direction == "short" else (exit_price - entry)
    return {
        "outcome": terminal, "entry": round(entry, 6), "stop": round(stop, 6),
        "tp1": round(target, 6), "result_r": round(pnl / risk, 3) if risk else None,
        "mfe_r": round(mfe / risk, 3) if risk else None,
        "mae_r": round(mae / risk, 3) if risk else None,
    }


def replay_frames(frames: dict[str, pd.DataFrame], *, settings: dict[str, Any],
                  tickers: list[str] | None = None,
                  train_fraction: float = 0.70) -> dict[str, Any]:
    market = intraday_setup._normalise_frame(frames.get("SPY"))
    selected_tickers = [
        ticker for ticker in (tickers or list(frames))
        if ticker != "SPY" and ticker in frames
    ]
    trades: list[dict[str, Any]] = []
    for ticker in selected_tickers:
        frame = intraday_setup._normalise_frame(frames[ticker])
        sessions = intraday_setup._sessions(frame)
        if len(sessions) < 5:
            continue
        first_allowed_date = sessions[4].index[0].date()
        seen: set[tuple[Any, ...]] = set()
        for session in sessions:
            if session.index[0].date() < first_allowed_date or len(session) < 5:
                continue
            seed_timestamp = session.index[min(2, len(session) - 1)]
            seed_prefix = frame[frame.index <= seed_timestamp].tail(78 * 20)
            seed_atr = _daily_atr(seed_prefix)
            seed_opening = intraday_setup.opening_ranges(seed_prefix)
            seed_vwap = intraday_setup.session_vwap(seed_prefix)
            seed_avwap = intraday_setup.anchored_vwap(seed_prefix)
            session_levels = intraday_setup.strong_level_map(
                seed_prefix, atr=seed_atr, opening=seed_opening,
                vwap=seed_vwap, avwap=seed_avwap, cfg=settings,
            )
            if not session_levels:
                continue
            proximity_atr = float(settings.get("backtest_level_proximity_atr", 0.30))
            proximity_pct = float(settings.get("backtest_level_proximity_pct", 0.30)) / 100.0
            max_age = max(int(settings.get("level_reversal_max_age_bars", 7)), 3)
            candidate_offsets: set[int] = set()
            for level in session_levels:
                if float(level.get("strength") or 0.0) < float(
                        settings.get("level_reversal_min_strength", 70)):
                    continue
                price = float(level["price"])
                primary_price = float(level.get("primary_price") or price)
                tolerance = max(price * proximity_pct, float(seed_atr or 0.0) * proximity_atr)
                last_episode_touch = -10_000
                for touch_offset, row in enumerate(session.itertuples()):
                    low, high, close = float(row.low), float(row.high), float(row.close)
                    candle_range = max(high - low, 1e-12)
                    close_location = (close - low) / candle_range
                    role = str(level.get("role") or "both")
                    long_rejection = bool(
                        role in {"support", "both"}
                        and low <= price + tolerance
                        and (
                            low < primary_price - max(tolerance * 0.25, float(seed_atr or 0.0) * 0.02)
                            or (close > price and close_location >= 0.55)
                        )
                    )
                    short_rejection = bool(
                        role in {"resistance", "both"}
                        and high >= price - tolerance
                        and (
                            high > primary_price + max(tolerance * 0.25, float(seed_atr or 0.0) * 0.02)
                            or (close < price and close_location <= 0.45)
                        )
                    )
                    if long_rejection or short_rejection:
                        if touch_offset - last_episode_touch <= max_age:
                            last_episode_touch = touch_offset
                            continue
                        last_episode_touch = touch_offset
                        candidate_offsets.update(range(
                            max(touch_offset + 1, 4),
                            min(touch_offset + max_age + 1, len(session)),
                        ))
            for offset in sorted(candidate_offsets):
                timestamp = session.index[offset]
                current_session = session.iloc[:offset + 1]
                prefix = frame[frame.index <= timestamp].tail(78 * 20)
                rvol_value = (intraday_setup.time_of_day_rvol(
                    prefix, min_sessions=int(settings.get("rvol_min_sessions", 3))
                ).get("value"))
                probes = [
                    intraday_setup._detect_level_reversal(
                        current_session, levels=session_levels, direction=direction,
                        atr=seed_atr, trend_context=None, settings=settings,
                        rvol_value=rvol_value,
                    )
                    for direction in ("long", "short")
                ]
                # These checks are necessary (but deliberately not sufficient)
                # for live activation.  Applying them before the expensive
                # bilateral rescore preserves every possible entry while
                # skipping touch/reclaim observations that can only be WATCH.
                def structurally_ready(probe: dict[str, Any]) -> bool:
                    return bool(
                        probe.get("state") == "CONFIRMED"
                        and probe.get("rejection_proven")
                        and probe.get("participation_confirmed")
                        and (
                            probe.get("completed_15m_hold")
                            or not settings.get("level_reversal_require_15m_hold", True)
                        )
                        and (
                            probe.get("sweep")
                            or not settings.get("level_reversal_require_sweep_for_entry", True)
                        )
                    )
                if not any(structurally_ready(probe) for probe in probes):
                    continue
                market_prefix = market[market.index <= timestamp].tail(78 * 20) if not market.empty else None
                bilateral = intraday_setup.analyze_bilateral(
                    prefix, market_frame=market_prefix, daily_atr=_daily_atr(prefix),
                    trend_context=_trend_context(prefix), precomputed_levels=session_levels,
                    cfg=settings,
                    now=timestamp.to_pydatetime(),
                )
                bundle = bilateral.get("selected") or {}
                if not bundle.get("activation_ready"):
                    continue
                setup_type = str(bundle.get("setup_type") or "NONE")
                if setup_type == "NONE":
                    continue
                evidence = bundle.get("directional_evidence") or {}
                level = evidence.get("level") or {}
                trend = evidence.get("trend_context") or {}
                key = (
                    timestamp.date(), bundle.get("direction"), setup_type,
                    evidence.get("level_id") or setup_type,
                )
                if key in seen:
                    continue
                seen.add(key)
                result = _outcome(
                    frame, timestamp, bundle,
                    short_swing_sessions=int(settings.get("backtest_short_swing_sessions", 7)),
                )
                trades.append({
                    "ticker": ticker, "timestamp": timestamp.isoformat(),
                    "setup_type": setup_type, "direction": bundle.get("direction"),
                    "score": bundle.get("score"),
                    "subtype": evidence.get("subtype"),
                    "level_source": level.get("primary_source"),
                    "level_timeframe": level.get("primary_timeframe"),
                    "level_strength": evidence.get("level_strength"),
                    "direction_alignment": evidence.get("direction_alignment"),
                    "trend_15m": trend.get("15m"),
                    "trend_1h": trend.get("1h"),
                    "relative_strength_confirmed": evidence.get("relative_strength_confirmed"),
                    "vwap_confirmed": evidence.get("vwap_confirmed"),
                    "relative_strength_pct": (bundle.get("relative_strength") or {}).get("market_pct"),
                    "local_volume_ratio": evidence.get("local_volume_ratio"),
                    "tod_rvol": (bundle.get("rvol_tod") or {}).get("value"),
                    "completed_15m_hold": evidence.get("completed_15m_hold"),
                    **result,
                })
    timestamps = sorted(pd.Timestamp(item["timestamp"]) for item in trades)
    split_at = (
        timestamps[min(max(int(len(timestamps) * train_fraction), 1), len(timestamps) - 1)]
        if len(timestamps) >= 2 else None
    )
    for item in trades:
        item["sample"] = (
            "train" if split_at is None or pd.Timestamp(item["timestamp"]) < split_at else "test"
        )
    report = {
        "status": "OK" if trades else "NO_SIGNALS",
        "tickers_requested": len(selected_tickers),
        "tickers_with_frames": len([ticker for ticker in selected_tickers if ticker in frames]),
        "split_at": split_at.isoformat() if split_at is not None else None,
        "settings": dict(settings), "trades": trades,
        "summary": _summaries(trades),
    }
    report["calibration"] = _calibration(trades)
    return report


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    resolved = [
        row for row in rows
        if row.get("outcome") in {"TP1", "STOP", "OPEN_EOD", "OPEN_HORIZON"}
    ]
    wins = sum(1 for row in resolved if float(row.get("result_r") or 0.0) > 0)
    values = [float(row["result_r"]) for row in resolved if row.get("result_r") is not None]
    mfe = [float(row["mfe_r"]) for row in resolved if row.get("mfe_r") is not None]
    mae = [float(row["mae_r"]) for row in resolved if row.get("mae_r") is not None]
    return {
        "signals": len(rows), "resolved": len(resolved),
        "tp1": sum(row.get("outcome") == "TP1" for row in rows),
        "stops": sum(row.get("outcome") == "STOP" for row in rows),
        "open_eod": sum(row.get("outcome") == "OPEN_EOD" for row in rows),
        "open_horizon": sum(row.get("outcome") == "OPEN_HORIZON" for row in rows),
        "ambiguous": sum(row.get("outcome") == "AMBIGUOUS_SAME_BAR" for row in rows),
        "win_rate_pct": round(wins / len(resolved) * 100.0, 1) if resolved else None,
        "avg_result_r": round(sum(values) / len(values), 3) if values else None,
        "avg_mfe_r": round(sum(mfe) / len(mfe), 3) if mfe else None,
        "avg_mae_r": round(sum(mae) / len(mae), 3) if mae else None,
    }


def _summaries(trades: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for sample in ("all", "train", "test"):
        rows = trades if sample == "all" else [row for row in trades if row.get("sample") == sample]
        result[sample] = {"overall": _metrics(rows), "by_setup": {}}
        for setup_type in sorted({row.get("setup_type") for row in rows}):
            result[sample]["by_setup"][setup_type] = _metrics([
                row for row in rows if row.get("setup_type") == setup_type
            ])
    return result


def _calibration(trades: list[dict[str, Any]]) -> dict[str, Any]:
    reversals = [row for row in trades if row.get("setup_type") == "LEVEL_REVERSAL"]
    policies = {
        "BASE": lambda row: True,
        "STRENGTH_80": lambda row: float(row.get("level_strength") or 0.0) >= 80.0,
        "NO_COUNTERTREND": lambda row: row.get("direction_alignment") != "COUNTERTREND",
        "TAPE_CONFIRMED": lambda row: (
            row.get("relative_strength_confirmed") is True
            and row.get("vwap_confirmed") is True
        ),
        "TREND_ALIGNED_1H": lambda row: row.get("direction_alignment") == "ALIGNED",
        "TREND_ALIGNED_15M": lambda row: (
            row.get("trend_15m") == ("up" if row.get("direction") == "long" else "down")
        ),
        "NON_COUNTERTREND_15M_ALIGNED": lambda row: (
            row.get("direction_alignment") != "COUNTERTREND"
            and row.get("trend_15m") == ("up" if row.get("direction") == "long" else "down")
        ),
        "FAILED_SWEEP_15M_ALIGNED": lambda row: (
            str(row.get("subtype") or "").startswith("FAILED_")
            and row.get("trend_15m") == ("up" if row.get("direction") == "long" else "down")
        ),
        "STRENGTH_80_NO_COUNTERTREND": lambda row: (
            float(row.get("level_strength") or 0.0) >= 80.0
            and row.get("direction_alignment") != "COUNTERTREND"
        ),
        "SCORE_70_STRENGTH_80": lambda row: (
            float(row.get("score") or 0.0) >= 70.0
            and float(row.get("level_strength") or 0.0) >= 80.0
        ),
        "PARTICIPATION_PLUS": lambda row: (
            float(row.get("tod_rvol") or 0.0) >= 2.0
            or float(row.get("local_volume_ratio") or 0.0) >= 1.25
        ),
        "QUALITY_COMPOSITE": lambda row: (
            float(row.get("level_strength") or 0.0) >= 80.0
            and row.get("direction_alignment") != "COUNTERTREND"
            and float(row.get("score") or 0.0) >= 65.0
            and (
                float(row.get("tod_rvol") or 0.0) >= 2.0
                or float(row.get("local_volume_ratio") or 0.0) >= 1.25
            )
        ),
    }
    output: dict[str, Any] = {}
    eligible: list[tuple[float, float, str]] = []
    for name, predicate in policies.items():
        train = [row for row in reversals if row.get("sample") == "train" and predicate(row)]
        test = [row for row in reversals if row.get("sample") == "test" and predicate(row)]
        train_metrics = _metrics(train)
        test_metrics = _metrics(test)
        output[name] = {"train": train_metrics, "test": test_metrics}
        if (train_metrics["resolved"] >= 4
                and train_metrics["avg_result_r"] is not None
                and float(train_metrics["avg_result_r"]) > 0):
            eligible.append((
                float(train_metrics["avg_result_r"]),
                -float(train_metrics["avg_mae_r"] or 99.0), name,
            ))
    selected = max(eligible)[2] if eligible else "NO_POSITIVE_TRAIN_EDGE"
    return {
        "selection_basis": "train only; test is evaluation only",
        "selected_policy": selected,
        "policies": output,
    }


def attach_persisted_news(conn: Any, report: dict[str, Any], *, hours: int = 36) -> None:
    """Attach only point-in-time persisted headline coverage; never rescore."""
    for trade in report.get("trades") or []:
        stamp = pd.Timestamp(trade["timestamp"])
        stamp_utc = stamp.tz_convert("UTC") if stamp.tzinfo else stamp.tz_localize("UTC")
        lower = stamp_utc - pd.Timedelta(hours=hours)
        headlines = []
        for table in ("news_items", "news_event_reviews"):
            try:
                rows = conn.execute(
                    f"SELECT * FROM {table} WHERE UPPER(ticker)=?",
                    (trade["ticker"].upper(),),
                ).fetchall()
            except Exception:
                rows = []
            for row in rows:
                published = row["published_at"] if "published_at" in row.keys() else None
                try:
                    parsed = pd.Timestamp(published)
                    parsed = parsed.tz_convert("UTC") if parsed.tzinfo else parsed.tz_localize("UTC")
                except Exception:
                    continue
                if lower <= parsed <= stamp_utc:
                    headlines.append({
                        "table": table, "published_at": parsed.isoformat(),
                        "headline": row["headline"],
                        "event_strength": row["event_strength"] if "event_strength" in row.keys() else None,
                        "sentiment": row["sentiment"] if "sentiment" in row.keys() else None,
                    })
        trade["news_context"] = headlines
        trade["news_coverage"] = "PERSISTED_CONTEXT" if headlines else "NO_PERSISTED_HEADLINE"
    report["news_overlay"] = {
        "status": "ATTACHED_POINT_IN_TIME",
        "coverage": dict(Counter(item.get("news_coverage") for item in report.get("trades") or [])),
        "effect_on_scores": "NONE",
    }


def run(cfg: Any, conn: Any, *, tickers: list[str] | None = None,
        days: int = 45, settings_override: dict[str, Any] | None = None) -> dict[str, Any]:
    selected = list(dict.fromkeys((tickers or DEFAULT_TICKERS)))
    frames = download_frames(selected, days=days)
    settings = dict(getattr(cfg, "speculative_v2_cfg", {}) or {})
    settings.update(settings_override or {})
    # Historical Yahoo bars are delayed by definition; freshness is instead
    # controlled by strict prefix truncation at every simulated timestamp.
    settings["max_candle_age_minutes"] = 10_000_000
    report = replay_frames(frames, settings=settings, tickers=selected)
    attach_persisted_news(conn, report)
    report["days"] = days
    report["data_source"] = "yfinance adjusted 5m; point-in-time prefixes"
    report["automatic_trades"] = 0
    return report


def render(report: dict[str, Any]) -> str:
    lines = [
        "Momentum point-in-time backtest (read-only)",
        f"Status: {report.get('status')}",
        f"Data: {report.get('data_source')}",
        f"Tickers: {report.get('tickers_with_frames')}/{report.get('tickers_requested')}",
        f"Train/test split: {report.get('split_at') or 'UNAVAILABLE'}",
    ]
    summary = report.get("summary") or {}
    for sample in ("train", "test"):
        lines.append(f"{sample.upper()}:")
        setups = (summary.get(sample) or {}).get("by_setup") or {}
        for name, metrics in setups.items():
            lines.append(
                f"  {name}: n={metrics['signals']} TP1={metrics['tp1']} STOP={metrics['stops']} "
                f"win={metrics['win_rate_pct']}% avgR={metrics['avg_result_r']} "
                f"MFE={metrics['avg_mfe_r']}R MAE={metrics['avg_mae_r']}R"
            )
    calibration = report.get("calibration") or {}
    lines.append(f"Calibration selected on train: {calibration.get('selected_policy')}")
    selected = (calibration.get("policies") or {}).get(calibration.get("selected_policy"))
    if selected:
        lines.append(f"  train={selected.get('train')}")
        lines.append(f"  test={selected.get('test')}")
    lines.append("Level-reversal diagnostics:")
    for trade in report.get("trades") or []:
        if trade.get("setup_type") != "LEVEL_REVERSAL":
            continue
        lines.append(
            "  "
            f"{trade.get('sample')} {trade.get('ticker')} {trade.get('timestamp')} "
            f"{str(trade.get('direction') or '').upper()} {trade.get('subtype')} "
            f"level={trade.get('level_source')}/{trade.get('level_timeframe')} "
            f"strength={trade.get('level_strength')} "
            f"15m={trade.get('trend_15m')} 1h={trade.get('trend_1h')} "
            f"RVOL={trade.get('tod_rvol')} localVol={trade.get('local_volume_ratio')} "
            f"outcome={trade.get('outcome')} result={trade.get('result_r')}R "
            f"MFE={trade.get('mfe_r')}R MAE={trade.get('mae_r')}R"
        )
    lines.append("Calibration policies (train -> test):")
    for name, metrics in (calibration.get("policies") or {}).items():
        train = metrics.get("train") or {}
        test = metrics.get("test") or {}
        lines.append(
            f"  {name}: train n={train.get('signals')} avgR={train.get('avg_result_r')} "
            f"MAE={train.get('avg_mae_r')} | test n={test.get('signals')} "
            f"avgR={test.get('avg_result_r')} MAE={test.get('avg_mae_r')}"
        )
    lines.append(f"News overlay: {(report.get('news_overlay') or {}).get('coverage')}")
    lines.append("Automatic trades: 0. Manual confirmation remains mandatory.")
    return "\n".join(lines)
