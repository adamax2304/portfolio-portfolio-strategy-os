"""Point-in-time symbol selection for a known security, not issuer discovery."""
from dataclasses import dataclass
from datetime import date
from math import isfinite


@dataclass(frozen=True)
class SymbolWindow:
    symbol: str
    first: date
    until: date
    source: str


def stitch(windows: list[SymbolWindow], sessions: list[date], marks: dict) -> dict:
    """Every session must have one documented identity and one genuine mark."""
    ordered = sorted(windows, key=lambda w: w.first)
    if any(w.first >= w.until or not w.source for w in ordered):
        raise ValueError("invalid or undocumented security window")
    if any(a.until > b.first for a, b in zip(ordered, ordered[1:])):
        raise ValueError("overlapping identity windows")
    if sessions != sorted(set(sessions)):
        raise ValueError("sessions must be unique and ordered")
    result = {}
    for session in sessions:
        sources = [w for w in ordered if w.first <= session < w.until]
        if len(sources) != 1:
            raise ValueError(f"no proven identity at {session}")
        key = sources[0].symbol
        price = marks.get(key, {}).get(session)
        if price is None or not isfinite(price) or price <= 0:
            raise ValueError(f"missing or invalid {key} mark at {session}")
        result[session] = {"symbol": key, "price": price, "identity_source": sources[0].source}
    return result


META_SWITCH = "https://investor.atmeta.com/investor-news/press-release-details/2022/Meta-Platforms-Inc.-to-Change-Ticker-Symbol-to-META-on-June-9/default.aspx"
FACEBOOK_CLASS_A = [SymbolWindow("FB", date(2016, 1, 4), date(2022, 6, 9), META_SWITCH),
                    SymbolWindow("META", date(2022, 6, 9), date(2026, 1, 1), META_SWITCH)]

BHGE_SWITCH = "https://www.sec.gov/Archives/edgar/data/1701605/000170160519000089/bkr-2019093010xq.htm"
BAKER_HUGHES_CLASS_A_2019 = [SymbolWindow("BHGE", date(2019, 9, 30), date(2019, 10, 18), BHGE_SWITCH),
                            SymbolWindow("BKR", date(2019, 10, 18), date(2020, 1, 1), BHGE_SWITCH)]
