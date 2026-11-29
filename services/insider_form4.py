"""Direct SEC Form 4 parser; purchases are confirmation, never a sole signal."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable

from services import sec_filings

log = logging.getLogger("insider")


@dataclass
class InsiderEvent:
    ticker: str
    actor: str
    direction: str
    detail: str
    filed_at: str
    shares: float | None = None
    price: float | None = None
    transaction_date: str | None = None
    value_usd: float | None = None
    accession: str = ""
    fingerprint: str = ""
    transaction_context: str = "OTHER"
    timing_signal_eligible: bool = False
    footnotes: list[str] | None = None

    def as_dict(self) -> dict:
        return {
            "ticker": self.ticker, "source": "sec_form4",
            "event_type": "form4_transaction", "actor": self.actor,
            "direction": self.direction, "detail": self.detail,
            "filed_at": self.filed_at, "shares": self.shares,
            "price": self.price, "transaction_date": self.transaction_date,
            "delta_shares": self.shares if self.direction == "buy" else -(self.shares or 0),
            "delta_pct": None, "value_usd": self.value_usd,
            "accession": self.accession, "fingerprint": self.fingerprint,
            "transaction_context": self.transaction_context,
            "timing_signal_eligible": self.timing_signal_eligible,
            "footnotes": list(self.footnotes or []),
        }


def fetch_insider(ticker: str, buys_only: bool = True, limit: int = 10,
                  contact_email: str = "portfolio-os@example.com") -> list[InsiderEvent]:
    try:
        rows = sec_filings.recent_form4_transactions(
            contact_email, ticker, days=30, limit=limit
        )
    except Exception as exc:
        log.info("SEC Form 4 fetch failed for %s: %s", ticker, exc)
        return []
    out: list[InsiderEvent] = []
    for row in rows:
        if buys_only and row["direction"] != "buy":
            continue
        out.append(InsiderEvent(
            ticker=row["ticker"], actor=row["actor"], direction=row["direction"],
            detail=row["detail"], filed_at=row["filed_at"], shares=row.get("shares"),
            price=row.get("price"), transaction_date=row.get("transaction_date"),
            value_usd=row.get("value_usd"), accession=row.get("accession", ""),
            fingerprint=row["fingerprint"],
            transaction_context=row.get("transaction_context", "OTHER"),
            timing_signal_eligible=bool(row.get("timing_signal_eligible")),
            footnotes=list(row.get("footnotes") or []),
        ))
    return out


def scan(tickers: Iterable[str], contact_email: str = "portfolio-os@example.com",
         *, buys_only: bool = True) -> dict[str, list[InsiderEvent]]:
    result: dict[str, list[InsiderEvent]] = {}
    for ticker in dict.fromkeys(str(value).upper() for value in tickers):
        events = fetch_insider(ticker, buys_only=buys_only, contact_email=contact_email)
        if events:
            result[ticker] = events
    return result
