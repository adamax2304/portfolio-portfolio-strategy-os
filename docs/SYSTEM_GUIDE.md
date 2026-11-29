# Decision Logic And Data Boundaries

## Three Levels Of CORE Work

1. **Strategic thesis review:** long-horizon business durability and portfolio role, typically every 6-12 months or a structural event.
2. **Valuation update:** quarterly earnings/material changes, financial reconciliation and appropriate scenarios or fund-role assessment.
3. **Daily accumulation:** prices, material-event/freshness flags, current investment cards, relative opportunities, factors and contribution sizing. Predominantly deterministic; not a daily full-company LLM rebuild.

Financial arithmetic, identity, fiscal periods, hard financial/risk gates and accounting are implemented in code. Agents investigate unresolved questions and supply structured, source-grounded assessments; they cannot approve a locally rejected investment or raise deterministic risk permission.

## Contribution Decisions

An eligible company requires an intact thesis, adequate essential evidence and a defensible current valuation. Funds use asset-appropriate economics rather than invented operating-company earnings. Managed futures are evaluated for mandate, fees, exposure and role; gold is not assigned corporate cash flow.

Regular accumulation may admit a fair price with acceptable compensation. Opportunistic accumulation requires stronger support for a discount/dislocation. A missing optional metric need not mean rejection; a missing material solvency fact is different. WATCH can mean research incompleteness, risk, timing or valuation: inspect the reason, not the label alone.

New money can address eligible desired-weight shortfalls, with a bounded ranking preference and re-ranking after each proposed tranche. A below-target position is not automatically a purchase. Hard concentration caps remain binding. No automatic sale is made solely to restore a strategic weight. Small contributions should not be fragmented across many negligible tickets. Liquidity is a legitimate competing use.

The current CORE accumulation policy is `CORE-ACCUMULATION-v1.2.0`. See `CORE_CASH_FLOW_POLICY.md` for formulas. Its no-chase rule defers an entry at least 8% above MA20 AND at least 3 ATR above MA20 or RSI at least 75. Missing technical inputs are disclosed; a new high alone is not proof of overvaluation. No rule guarantees a good outcome.

## Research And Trading Modes

EBD investigates business change and counterevidence. A research promotion does not grant investment permission. Opportunity assesses expectations, economics and timing separately. EIT accepts only admitted theses/setups, requires completed triggers and fresh permitted observations, then simulates the next eligible virtual fill under a versioned paper policy. Signal, virtual fill and real manual purchase are distinct events.

The clean release has no active paper receipt or prospective trades. Optional EIT component tests start from isolated synthetic approved fixtures; their P&L is not performance evidence. Legacy momentum/swing code remains archived.

## First-Month Teaching State

`demo/portfolio.py` reads `examples/first_month.json` and `examples/portfolio_targets.json`: $1,000 assumed invested, $500 monthly planning contribution, 17 targets. Reference prices are fictional. The default demo is read-only and in-memory. Its optional persistent database has explicit synthetic provenance and no actual holdings/transactions.

The ordinary application does not treat this synthetic seed as a reconciled brokerage account. A real owner must provide their own dated account and current evidence. Some test-only context fixtures describe legacy routing and are intentionally stored below `tests/fixtures/`, not runtime `data/`.

## Why A Signal May Be Absent

No new material evidence, unattractive valuation, a thesis problem, stale required inputs, risk constraints, account incompleteness, delivery cooldown or disabled owner integrations can all explain silence. A successful heartbeat is not proof of completed research. Inspect persisted job receipts and precise blockers. Never create a trade to demonstrate activity.
