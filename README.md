# Portfolio Strategy OS

### Evidence-grounded investment research and human-controlled portfolio decisions

Portfolio Strategy OS is a modular **Python / SQLite** research platform. It connects dated financial evidence, structured AI analysis, valuation, portfolio constraints and clear advisory notifications. Its central question is: **where should the next contribution go, and when is waiting better?**

**Educational edition: first-month portfolio of $1,000, planned monthly contributions of $500.** The initial allocation is assumed, not an actual purchase. All displayed example quantities and prices are synthetic. No real brokerage orders are ever submitted.

This clean distribution contains the latest application code, prompts, tests and a new-owner guide. It does **not** contain the author's account, keys, Telegram identifiers, cached research, historical agent outputs, private reports, transactions, activated paper account or background processes.

## Quick Start: No Keys Required

Copy the project from the USB drive to a writable local folder. Use **Python 3.12**, the release-verification environment.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m demo.portfolio
```

The first-month demo displays all 17 target positions, their assumed invested dollars and illustrative fractional units. It makes **no network or AI calls**, writes no account, and needs no Telegram connection. For machine-readable output:

```powershell
.venv\Scripts\python.exe -m demo.portfolio --json
```

For a separate synthetic walkthrough of the CORE decision kernel, EBD grounding, Opportunity rejection and EIT virtual-fill idempotency:

```powershell
.venv\Scripts\python.exe -m demo --json
```

That fixed component walkthrough includes a legacy 22-sleeve regression scenario; it is not the current 17-asset example portfolio and does not authorize investments.

## First-Month Portfolio

The $1,000 initial capital is assumed to be fully invested at these targets. The $500 monthly contribution is **separate future/planning capital**, not a second deposit silently added to NAV. No live prices or broker execution are implied.

| Asset | Target | Assumed initial investment |
|---|---:|---:|
| IVV | 18% | $180 |
| VEA | 12% | $120 |
| VTV | 10% | $100 |
| GLDM | 8% | $80 |
| SGOV | 7% | $70 |
| VGIT | 5% | $50 |
| ETN | 4% | $40 |
| HUBB | 3% | $30 |
| WMB | 3% | $30 |
| BWXT | 2% | $20 |
| AVGO | 4% | $40 |
| TSM | 1% | $10 |
| ISRG | 2% | $20 |
| XLV | 3% | $30 |
| CIBR | 3% | $30 |
| DBMF | 8% | $80 |
| KMLM | 7% | $70 |
| **Total** | **100%** | **$1,000** |

Allocation blocks: **60% base, 25% thematic, 15% managed futures**. Targets are the long-term anchors, not a claim of optimality or a universal investment recommendation.

`examples/first_month.json` is consumed by the demo and initializer. `examples/portfolio_targets.json` is the current example strategy. The live application's monthly planning defaults are also $500 in `data/strategy.yaml`. Research API budgets are a different setting and start at **$0**.

## How Decisions Work

```text
Filings / issuer disclosures / prices / calendars
    -> dated, normalized evidence
    -> targeted structured agent research where needed
    -> investment card: thesis, valuation, uncertainty
    -> deterministic data / timing / factor / risk gates
    -> competing uses of a new contribution
    -> advisory decision and optional Telegram notification
    -> human manually places and reports any real order
```

CORE uses cheap daily price/freshness checks, targeted quarterly or material-event valuation updates, and infrequent strategic thesis reviews. It does not need to rebuild every company thesis each day. Regular fair-price accumulation and exceptional dislocation purchases are separate cases.

New contributions can gradually address **eligible** desired-weight shortfalls. The system does not automatically sell winners to restore weights, buy solely because an asset is below target, equate a drawdown with value, or treat every new high as expensive. Hard risk limits and missing essential financial evidence remain binding. Holding liquidity is a valid result.

See [decision logic](docs/SYSTEM_GUIDE.md), [exact contribution policy](docs/CORE_CASH_FLOW_POLICY.md) and [architecture](docs/architecture.md).

## Modules And Modes

| Module | Purpose | Typical output / boundary |
|---|---|---|
| **CORE IG-QS** | Long-term investment cards, valuation, contribution ranking and portfolio factors | ACCUMULATE, SMALL ADD, WATCH, WAIT, THESIS REVIEW, HOLD LIQUIDITY; manual execution |
| **Emerging Business Discovery (EBD)** | Find and investigate business changes from source evidence | WATCH, deeper research, rejection or research promotion; not a trade permission |
| **Opportunity** | Business/expectations changes, valuation, catalysts and timing | Gated medium-horizon research and manual signals |
| **Emerging Inflection Trading (EIT)** | Validate theses, monitor technical setups and maintain an isolated virtual ledger | Research states, triggered virtual entries, management and exits; paper only |
| **Shared infrastructure** | Financial normalization, source grounding, schema checks, costs, scheduling, auditing and Telegram | Durable decisions, explicit uncertainty and operational receipts |

Legacy momentum/swing code is retained for regression compatibility, not enabled as a current production strategy. Agent roles are invoked on demand; they are not a collection of permanently running autonomous processes. See [agent responsibilities](docs/architecture.md).

## Connect Your Own Services

The application is deliberately disconnected by default. Supply **your own** credentials in a local `.env`, never in source, a prompt or Git. Start with [the owner setup guide](docs/OWNER_SETUP.md).

| Integration | Environment settings | Required for the offline demo? |
|---|---|---|
| AI research | `OPENROUTER_API_KEY`, `LLM_PROVIDER=openrouter` | No |
| Telegram | `TELEGRAM_BOT_TOKEN`, `ALLOWED_CHAT_ID` | No |
| Alpaca equity data | `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`, entitled `ALPACA_DATA_FEED` | No |
| SEC requests | Your real `SEC_CONTACT_EMAIL` | No |
| Optional adapters | `FINNHUB_API_KEY`, `FMP_API_KEY`, `ALPHA_VANTAGE_KEY` | No |

An arbitrary LLM is not a plug-and-play key swap: OpenRouter is the supported central route; other providers need a compatible, tested adapter and schema/cost handling. Configure a small explicit API budget before enabling agents or web research. Copying the project does not start services or spend money.

The Telegram bot can send advice and record your declaration of an already completed manual purchase. A click is **not** an order and is **not** independent broker verification. Reference-price quantities remain provisional until corrected/reconciled.

## Run, Customize And Verify

- [Owner setup and exact commands](docs/OWNER_SETUP.md)
- [Chat-assisted setup](docs/CHAT_SETUP.md): let a local coding assistant read the project, then specify your strategy, budget, sources and safety requirements. Never paste secrets into chat.
- [Operations, status, watchdog and recovery](docs/OPERATIONS.md)
- [Privacy, release checks and limitations](docs/PRIVACY_AND_VERIFICATION.md)
- [Purpose and research questions](WHY_THIS_SYSTEM_EXISTS.md)

```powershell
.venv\Scripts\python.exe -m pytest tests/test_educational_first_month.py tests/test_demo.py
.venv\Scripts\python.exe scripts/verify_release.py
```

The release ships without a database. An optional initializer creates a **separate synthetic demo database**; real-owner setup creates an empty account instead. Neither imports the author's positions or research. Do not present the synthetic allocation as an investment track record.

## Evidence And Limitations

Source code and deterministic tests can demonstrate accounting safety, period handling, grounding checks and rejection pathways. They do **not** prove profitable trading, superior returns, universally accurate AI reasoning, complete provider coverage or 24/7 unattended uptime. Live use must qualify current sources, account reconciliation, model access, Telegram delivery and the local host.

This is a software/research portfolio project, not a regulated investment service or a promise of alpha. The clean release intentionally removes historical research outcomes and personal operational logs.
