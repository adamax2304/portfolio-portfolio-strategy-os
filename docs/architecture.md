# Architecture

The application is a modular Python program with a local SQLite state store. A Windows Watchdog supervises the APScheduler process, Telegram bot, and news listener. The offline walkthrough uses the same calculation, validation, and accounting functions with controlled inputs.

~~~mermaid
flowchart LR
    F["Filings and issuer reports"] --> E["Dated evidence and security identity"]
    P["Quotes and calendars"] --> E
    S["Scheduled jobs and event capture"] --> R["Research workflows"]
    E --> R
    R --> A["Structured agent review"]
    R --> G["Deterministic risk and data gates"]
    A --> G
    G --> J["SQLite decisions and receipts"]
    J --> T["Telegram review"]
    G --> V["EIT virtual ledger"]
~~~

| Area | Modules |
|---|---|
| Configuration and supervision | app/config.py, app/main.py, services/watchdog.py, services/scheduler.py |
| Sources | services/sec_filings.py, services/sec_companyfacts.py, services/official_catalysts.py, services/alpaca_market_data.py, services/event_calendar.py |
| Evidence | services/opportunity_evidence.py, services/web_research_gateway.py, services/emerging_research_integrity.py |
| CORE | services/core_ig_qs.py, services/core_intelligence.py, services/core_budget.py |
| EBD and Opportunity | services/emerging_discovery.py, services/business_change.py, services/expectation_change.py, services/routine.py |
| EIT | services/emerging_inflection_trading.py, services/eit_paper_pilot.py, services/eit_shadow.py |
| Review and operations | services/agent_runner.py, services/agent_grounding.py, services/quality_reporting.py, services/ops_status.py, services/telegram_bot.py |

## Agent responsibilities

The role preset selects 15 roles, but the agent master switch is disabled in this distribution: none is running until the new owner deliberately configures it. These are roles, not 15 independent processes. The scheduler and event system invoke roles selectively. Model outputs can support or challenge a thesis. Deterministic policy controls eligibility, position size, and virtual fills.

| Group | Roles and consumers |
|---|---|
| Discovery | News Event Classifier and Discovery Scout prioritize events for research. |
| EBD | Discovery Analyst identifies change. Theme Mapper adds economic context. Business Analyst builds the thesis and countercase. |
| CORE | IG-QS Assessment updates research. Portfolio Copilot answers portfolio questions on demand. |
| Opportunity | Research Agent gathers evidence, Catalyst/Valuation reviews expectations, Timing reviews readiness, and Signal Review checks the proposed decision. |
| Operations | CORE, Opportunity, and EBD quality auditors produce separate reports. An improvement coordinator reviews reports and records proposals. |

The service records thesis, valuation, timing, and risk independently. For example, a verified increase in revenue can merit an EBD review while missing cash-flow evidence blocks EIT admission. The operational status uses saved records for each workflow.
