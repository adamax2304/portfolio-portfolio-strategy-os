"""Download bounded research market inputs to a new private artifact; never trade."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path

import requests
import yaml
from dotenv import load_dotenv

from scripts.core_satellite_point_in_time import SYMBOLS


BASE = "https://data.alpaca.markets"
HISTORICAL = tuple(sorted({*SYMBOLS, "VT", "BIL", "FB", "ABBV", "GEHC", "GEV", "WAB", "WBD", "SOLV",
                           "OGN", "VTRS", "GTX", "REZI", "SOLS", "KVUE"}))


def core_weights(path: Path) -> dict:
    current = yaml.safe_load(path.read_text(encoding="utf-8"))["core_ig_qs"]
    if current["strategy_id"] != "IG_QS_V1_4" or current["automatic_trades"] is not False:
        raise ValueError("not the approved manual-only IG-QS strategy")
    weights = {key: v["target"] for key, v in current["targets"].items()}
    if len(weights) != 22 or sum(weights.values()) != 100 or min(weights.values()) <= 0:
        raise ValueError("expected the approved 22-target allocation, totaling 100%")
    return weights


def pages(session, endpoint, params, *, limit):
    cursor = None
    seen = set()
    for _ in range(limit):
        response = session.get(BASE + endpoint, params={**params, **({"page_token": cursor} if cursor else {})},
                               timeout=25)
        response.raise_for_status()
        body = response.json()
        yield body
        cursor = body.get("next_page_token")
        if not cursor:
            return
        if cursor in seen:
            raise ValueError("duplicate provider pagination token")
        seen.add(cursor)
    raise ValueError("provider pagination safety limit exceeded")


def prices(session, symbols, start, end, adjustment):
    by_symbol = defaultdict(dict)
    invalid = defaultdict(list)
    observed = set()
    count = 0
    for body in pages(session, "/v2/stocks/bars", {"symbols": ",".join(symbols), "start": start, "end": end,
                        "timeframe": "1Day", "adjustment": adjustment, "feed": "sip", "asof": "-", "limit": 10000},
                      limit=40):
        count += 1
        for ticker, bars in body.get("bars", {}).items():
            if ticker not in symbols:
                raise ValueError("unrequested quote symbol")
            for bar in bars:
                day = bar["t"][:10]
                key = ticker, day
                if not start <= day <= end or key in observed:
                    raise ValueError(f"out-of-scope or repeated daily record: {ticker} {day}")
                observed.add(key)
                if not isfinite(bar["c"]) or bar["c"] <= 0 or bar["v"] <= 0:
                    invalid[ticker].append(day)
                    continue
                by_symbol[ticker][day] = bar["c"]
    return dict(by_symbol), count, dict(invalid)


def actions(session, symbols, start, end):
    result = defaultdict(list)
    receipts = []
    identifiers = set()
    for year in range(int(start[:4]), int(end[:4]) + 1):
        seen_pages = rows = 0
        intervals = max(start, f"{year}-01-01"), min(end, f"{year}-12-31")
        for body in pages(session, "/v1/corporate-actions", {"symbols": ",".join(symbols), "start": intervals[0],
                          "end": intervals[1], "limit": 1000, "data_quality": "all"}, limit=10):
            seen_pages += 1
            for kind, entries in body.get("corporate_actions", {}).items():
                for r in entries:
                    if not r.get("id") or r["id"] in identifiers:
                        raise ValueError("duplicate or untraceable corporate event")
                    identifiers.add(r["id"])
                    result[kind].append(r)
                    rows += 1
        receipts.append({"interval": intervals, "pages": seen_pages, "records": rows})
        print("actions", year, rows, flush=True)
    return dict(result), receipts


def market_session() -> requests.Session:
    load_dotenv(Path(".env"))
    load_dotenv(Path(".env.local"), override=True)
    auth = {"APCA-API-KEY-ID": os.getenv("APCA_API_KEY_ID") or os.getenv("ALPACA_API_KEY"),
            "APCA-API-SECRET-KEY": os.getenv("APCA_API_SECRET_KEY") or os.getenv("ALPACA_API_SECRET")}
    if not all(auth.values()):
        raise ValueError("authorized market-data keys not configured")
    session = requests.Session()
    session.headers.update(auth)
    return session


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--scope", choices=("historical", "approved"), required=True)
    opts.add_argument("--output", type=Path, required=True)
    args = opts.parse_args()
    if args.output.exists():
        opts.error("output is immutable; choose a new name")
    policy = Path("data/strategy.yaml")
    targets = core_weights(policy) if args.scope == "approved" else {}
    symbols = tuple(sorted({*targets, "VT"})) if targets else HISTORICAL
    start = "2024-05-01" if targets else "2016-01-04"
    end = "2025-12-31"
    with market_session() as session:
        raw, raw_pages, raw_invalid = prices(session, symbols, start, end, "raw")
        print("raw prices", sum(map(len, raw.values())), "pages", raw_pages, flush=True)
        adjusted, adj_pages, adjusted_invalid = prices(session, symbols, start, end, "all")
        print("adjusted prices", sum(map(len, adjusted.values())), "pages", adj_pages, flush=True)
        cash_and_events, event_receipts = actions(session, symbols, start, end)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump({"scope": args.scope, "captured_date": date.today().isoformat(), "start": start, "end": end,
                   "feed": "Alpaca SIP", "targets_percent": targets,
                   "approved_config_sha256": sha256(policy.read_bytes()).hexdigest() if targets else None,
                   "pages": {"raw": raw_pages, "all": adj_pages}, "raw": raw, "all": adjusted,
                   "invalid_marks": {"raw": raw_invalid, "all": adjusted_invalid},
                   "events": cash_and_events, "event_receipts": event_receipts}, out, sort_keys=True)


if __name__ == "__main__":
    main()
