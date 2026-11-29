"""Shared issuer/entity validation for public-web evidence.

Search results are discovery hints.  A fetched page becomes issuer evidence only
after its final URL and visible content identify the requested issuer.  Keeping
this small module independent from research/scoring code makes the same check
available to the legacy Opportunity enricher, the shared gateway, and DB
migrations that quarantine old contaminated evidence.
"""
from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse


TRUSTED_MEDIA = {
    "reuters.com", "bloomberg.com", "wsj.com", "ft.com", "cnbc.com",
    "marketwatch.com", "barrons.com", "apnews.com", "finance.yahoo.com",
}
SOCIAL_DOMAINS = {
    "reddit.com", "x.com", "twitter.com", "t.me", "telegram.me",
    "stocktwits.com", "facebook.com", "discord.com",
}
_GENERIC_NAME_TERMS = {
    "company", "common", "stock", "shares", "share", "class", "ordinary",
    "holding", "holdings", "inc", "incorporated", "limited", "ltd", "plc",
    "corp", "corporation", "group", "the", "and", "for", "with",
}


def domain_of(url: str) -> str:
    return str(urlparse(str(url or "")).hostname or "").casefold().removeprefix("www.")


def _matches_domain(host: str, candidate: str) -> bool:
    return bool(candidate) and (
        host == candidate or host.endswith("." + candidate) or candidate.endswith("." + host)
    )


def is_official_domain(url: str, official_domains: set[str] | None = None) -> bool:
    host = domain_of(url)
    domains = {str(value or "").casefold().removeprefix("www.")
               for value in (official_domains or set())}
    return any(_matches_domain(host, candidate) for candidate in domains)


def source_tier(url: str, official_domains: set[str] | None = None) -> str:
    """Return one canonical source tier from the *final* public URL."""
    host = domain_of(url)
    if (host.endswith("sec.gov") or host.endswith("clinicaltrials.gov")
            or host.endswith("usaspending.gov") or host.endswith(".gov")):
        return "TIER_1"
    if is_official_domain(url, official_domains):
        return "TIER_1"
    if any(_matches_domain(host, candidate) for candidate in TRUSTED_MEDIA):
        return "TIER_2"
    if any(_matches_domain(host, candidate) for candidate in SOCIAL_DOMAINS):
        return "TIER_4"
    return "TIER_3"


def _tokens(value: Any) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(value or "").casefold())


def issuer_terms(*, ticker: str, company: str | None = None,
                 issuer: dict[str, Any] | None = None) -> set[str]:
    """Return distinctive issuer terms; legal boilerplate is deliberately excluded."""
    values = [company or ""]
    if issuer:
        values.extend([issuer.get("legal_name") or "", issuer.get("common_name") or ""])
    terms = {
        token for value in values for token in _tokens(value)
        if len(token) >= 4 and token not in _GENERIC_NAME_TERMS
    }
    # A listed ticker is useful as secondary corroboration, but a short symbol
    # alone is never sufficient to turn a random page into issuer evidence.
    ticker_token = str(ticker or "").casefold().strip()
    if len(ticker_token) >= 4:
        terms.add(ticker_token)
    return terms


def validate_entity(*, ticker: str, company: str | None, issuer: dict[str, Any] | None,
                    final_url: str, title: str | None, content: str | None,
                    official_domains: set[str] | None = None) -> dict[str, Any]:
    """Validate a page against the issuer without trusting its search result.

    A registered company/IR domain is an issuer-level match.  Regulatory pages
    and secondary sources must still contain a distinctive company term.  This
    prevents a search collision such as an HPE request accepting Micron or
    Shopify earnings material merely because it contained finance keywords.
    """
    tier = source_tier(final_url, official_domains)
    host = domain_of(final_url)
    terms = issuer_terms(ticker=ticker, company=company, issuer=issuer)
    haystack = " ".join((str(title or ""), str(content or ""), final_url)).casefold()
    matched = sorted({term for term in terms if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", haystack)})
    official = is_official_domain(final_url, official_domains)
    if official:
        return {
            "status": "PASS", "reason": "registered_official_domain",
            "source_tier": tier, "matched_terms": matched,
            "match_strength": "OFFICIAL_DOMAIN", "domain": host,
        }
    # Use a distinctive full-name token for regulator and secondary sources.
    # A bare ticker is only a weak discovery hint and cannot support a FACT.
    non_ticker_terms = {term for term in terms if term != str(ticker or "").casefold()}
    strong = sorted(set(matched) & non_ticker_terms)
    if strong:
        return {
            "status": "PASS", "reason": "issuer_name_in_content",
            "source_tier": tier, "matched_terms": strong,
            "match_strength": "NAME_CONTENT", "domain": host,
        }
    return {
        "status": "REJECT", "reason": "issuer_name_not_found_in_final_page",
        "source_tier": tier, "matched_terms": matched,
        "match_strength": "NONE", "domain": host,
    }
