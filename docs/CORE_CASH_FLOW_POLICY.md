# CORE Cash-Flow Accumulation

Prospective policy: `CORE-ACCUMULATION-v1.2.0`.
The 17 example targets, strategic allocation, existing hard factor caps and
investment rules are preserved. This educational edition contains no original
holdings, transactions or research history; paid integrations start disabled
with zero API-spending caps.

## Investment Contract

Restore desired portfolio weights gradually using confirmed new contributions.
Do not sell appreciated holdings merely to rebalance. An underweight is not an
investment thesis, and a lower price is not proof of value. Eligible investments
are compared on valuation, thesis, evidence, factor risk and marginal portfolio
need. Holding the contribution as cash remains a valid outcome.

CORE agents receive this contract in `core_accumulation_contract` through
`core_strategy_context.agent_payload`. Historical replays and report-only quality
cases retain their point-in-time policy. The copilot uses prompt v2.2 and receives
the new timing/balance fields from saved decisions. Agents cannot size or execute
orders, rewrite targets, or infer available broker cash from a planning budget.
Questions specifically asking how the formal accumulation rules work are now
answered deterministically by the copilot from actual configuration, at zero
model cost. This avoids a demonstrated model error that paraphrased the ATR/RSI
OR as an AND. Broader financial research still uses the bounded agent route.

## Contribution Ranking

`core_intelligence.allocate` preserves upstream financial, valuation, freshness,
account and global-risk gates. Only admitted candidates enter capital ranking.

For each candidate:

```text
current weight = 100 * current marked value / supported NAV
shortfall pp = max(0, dynamic desired weight - current weight)
balance priority = 15 * min(1, shortfall pp / dynamic desired weight)
total opportunity score = existing investment/risk score + balance priority
```

The priority is zero for a nonpositive desired weight. Its maximum is configurable
and bounded; the deployed setting is 15 points. It cannot rescue a broken thesis,
invalid valuation, exhausted budget or hard-cap violation. A sufficiently better
investment can outweigh the limited balance preference.

Re-rank after every accepted tranche using the projected position values. Size
remains bounded by available contribution/cash, permitted desired-weight room,
the existing tranche limit, market-risk multiplier and unchanged factor checks.
Do not credit an unconfirmed companion purchase as already reducing exposure.
The allocation result explicitly records `cash_flow_rebalancing_only=true` and
`automatic_sales=false`.

Each proposed addition records the before/after sum of squared target-weight
deviations in percentage-point units. This is a descriptive allocation diagnostic,
not a volatility estimate, optimizer, return forecast or guaranteed improvement
in investment performance. Verified cash already inside NAV is not counted twice.
Without a reconciled account, weight calculations remain hypothetical and cannot
authorize purchase reservations.

## Entry Timing Without A Crash Requirement

`core_intelligence.entry_timing` uses technical fields already supplied by the
cash-equity quote route. It adds no new LLM call or independent data subscription.

Defer a proposed add when BOTH conditions hold:

1. Price is at least 8% above its 20-session average.
2. The extension is at least 3 ATR units OR RSI is at least 75.

The outcome is `DEFER_NO_CHASE` / `WAIT FOR BETTER PRICE`; it does not break the
business thesis or create a sale. Check again in the next daily price cycle.
No arbitrary fixed number of waiting days or mandatory 15-25% drawdown is added.
An ordinary new high with acceptable valuation and no measured extreme extension
is not rejected simply for being a high. SGOV is exempt as a bill-liquidity sleeve.

These thresholds are explicit soft timing heuristics, not empirically established
alpha parameters. They do not detect every intraday impulse. Technical inputs
come from the provider's quote/history calculation; their clock is not an
independently verified executable price. A missing MA20 or corroborating metrics
is recorded as `UNAVAILABLE`, never as verified safe timing. It does not become a
new universal fundamental-data hard block; any surviving advisory message warns
that entry timing is incomplete and manual review is still required.

The explicit `CONTROL` comparison mode keeps the prior timing/ranking behavior;
it does not silently inherit these prospective additions. Original recorded
decisions are not recalculated or overwritten.

## Notifications And Cost

Advisory messages now include the observed/modeled shortfall when sizing was
possible. `ENTRY_TIMING_NO_CHASE` is a distinct explanation category, not a
financial-data gap or broken thesis. Missing timing is visibly disclosed.
Existing deduplication, reservations, confirmation revalidation and manual-order
boundaries remain in force. Old-version recommendations fail prospective policy
revalidation rather than being silently carried forward.

Daily prices/balance checks are deterministic. Deep financial research remains
fingerprinted and event/expiry driven. A planning budget is confirmed separately;
the system does not fabricate next month's deposit or automatically reset spending.


This distribution remains disconnected by default. See
`verification/release_checks.json` for checks actually run on this edition.
