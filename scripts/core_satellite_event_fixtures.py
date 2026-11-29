"""Source-backed corporate event quantity checks for the research pilot only."""
from dataclasses import dataclass
from datetime import date
from fractions import Fraction


@dataclass(frozen=True)
class Event:
    parent: str
    effective: date
    source: str
    parent_retained: bool
    delivered: tuple[tuple[str, Fraction], ...]
    cash_per_old_share: Fraction = Fraction(0)

    def claim(self, entitled_qty: Fraction, as_of: date) -> tuple[dict[str, Fraction], Fraction]:
        """Return entitlements; cash is a receivable, not spendable proceeds."""
        if as_of < self.effective:
            raise ValueError("event is not yet effective")
        if entitled_qty < 0:
            raise ValueError("invalid recorded entitlement")
        return ({security: entitled_qty * ratio for security, ratio in self.delivered},
                entitled_qty * self.cash_per_old_share)


EVENTS = {
    "GEHC": Event("GE", date(2023, 1, 3),
                  "https://www.sec.gov/Archives/edgar/data/40545/000119312523001157/d431727d8k.htm",
                  True, (("GEHC", Fraction(1, 3)),)),
    "GEV": Event("GE", date(2024, 4, 2),
                 "https://www.sec.gov/Archives/edgar/data/1996810/000119312524084048/d807682d8k.htm",
                 True, (("GEV", Fraction(1, 4)),)),
    "AGN": Event("AGN", date(2020, 5, 8),
                 "https://www.sec.gov/Archives/edgar/data/1551152/000110465920058837/tm2018740d2_8k.htm",
                 False, (("ABBV", Fraction("0.866")),), Fraction("120.30")),
    "UTX": Event("UTX", date(2020, 4, 3),
                 "https://investors.rtx.com/static-files/85ca725e-6423-4c7a-b0d7-0782b152fc6e",
                 True, (("CARR", Fraction(1)), ("OTIS", Fraction(1, 2)))),
    "T": Event("T", date(2022, 4, 8),
               "https://www.sec.gov/Archives/edgar/data/1437107/000119312522103051/d328161d8k.htm",
               True, (("WBD", Fraction("0.241917")),)),
    "CELG": Event("CELG", date(2019, 11, 20),
                  "https://www.sec.gov/Archives/edgar/data/816284/000110465919065939/tm1923405d1_8k.htm",
                  False, (("BMY", Fraction(1)), ("BMY.RT", Fraction(1))), Fraction(50)),
    # Daily raw marks first reflect the split on June 10, not at June 7 close.
    "NVDA_SPLIT": Event("NVDA", date(2024, 6, 10),
                        "https://www.sec.gov/Archives/edgar/data/1045810/000104581024000144/nvda-20240607.htm",
                        True, (("NVDA", Fraction(9)),)),
    "ASIX": Event("HON", date(2016, 10, 3),
                  "https://www.sec.gov/Archives/edgar/data/773840/000093041316008120/c86068_8k.htm",
                  True, (("ASIX", Fraction(1, 25)),)),
    "GTX": Event("HON", date(2018, 10, 1),
                 "https://www.sec.gov/Archives/edgar/data/773840/000119312518288474/d584530d8k.htm",
                 True, (("GTX", Fraction(1, 10)),)),
    "REZI": Event("HON", date(2018, 10, 29),
                  "https://www.sec.gov/Archives/edgar/data/773840/000119312518290912/d528228dex992.htm",
                  True, (("REZI", Fraction(1, 6)),)),
    "OGN": Event("MRK", date(2021, 6, 3),
                 "https://www.sec.gov/Archives/edgar/data/310158/000119312521180657/d190548d8k.htm",
                 True, (("OGN", Fraction(1, 10)),)),
}
