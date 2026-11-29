# New Owner Setup

## Safe Defaults

Use Python 3.12 and a writable local folder. This release contains no database or account import. Paid agents, outbound Telegram jobs, discovery schedules and EIT activation are disabled. The AI budget manager remains enabled with zero monetary caps. **A $500 investment contribution is not a $500 API budget.**

The default teaching account assumes $1,000 invested by the 17 weights in `examples/portfolio_targets.json`, month 1, plus a $500 planned monthly contribution. `examples/first_month.json` contains clearly fictional prices. No valuation or thesis is inferred from these numbers.

## Install And Try

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m demo.portfolio
.venv\Scripts\python.exe -m demo --json
```

Only dependency installation needs Internet. The demos need no credentials and do not start a bot or scheduler.

## Optional Persistent Demo

```powershell
.venv\Scripts\python.exe scripts/initialize_example.py --use-example-strategy
```

This creates `data/demo_portfolio.db`, not `data/portfolio.db`. It uses existing CORE ledger tables for synthetic starting units, marked `SYNTHETIC_INITIAL_ALLOCATION_NOT_REAL`. It creates no actual `holdings` or `transactions`, research assessments, real-account reconciliation or paper activation.

The initializer refuses to overwrite any existing database. Its $500 budget is an educational planning value, not confirmed brokerage cash. Do not point a configured real Telegram bot at this demo database or import its units into a real account.

## Empty Account For Your Own Installation

After understanding the demo, deliberately initialize an empty owner account:

```powershell
.venv\Scripts\python.exe scripts/initialize_example.py --use-example-strategy --mode owner --monthly-budget 500
```

This creates a fresh `data/portfolio.db` with the example strategy and explicitly chosen planning budget, but **no synthetic or actual positions**. Use another amount if needed. Your own dated quantities, cash and complete account scope must be explicitly reconciled before executable accumulation recommendations. Never pass demo quantities as broker facts.

Example defaults are consumed by `demo/portfolio.py`, `scripts/initialize_example.py`, and the monthly contribution fields in `data/strategy.yaml`; they are not unused settings. The old 22-sleeve base configuration exists for legacy regression cases; the initializer installs the authoritative 17-target context for the new example.

## Configure Credentials Locally

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally. Never paste secrets into a chat, commit or screenshot.

| Key | Purpose |
|---|---|
| `TELEGRAM_BOT_TOKEN` | Your own bot token from BotFather |
| `ALLOWED_CHAT_ID` | Your authorized private chat |
| `OPENROUTER_API_KEY` | Supported central AI provider |
| `LLM_PROVIDER=openrouter` | Select OpenRouter routing |
| `APCA_API_KEY_ID`, `APCA_API_SECRET_KEY` | Your permitted read-only Alpaca equity-data access |
| `ALPACA_DATA_FEED=iex` | Your entitled feed; not a claim of consolidated real-time SIP data |
| `SEC_CONTACT_EMAIL` | Your real SEC request contact |
| `FINNHUB_API_KEY`, `FMP_API_KEY`, `ALPHA_VANTAGE_KEY` | Optional existing adapters |
| `PORTFOLIO_DB_PATH` | Optional separate owner database path |

All credential and Telegram-identity values in `.env.example` are blank. OpenRouter is the implemented model route. For another provider, adapt and test the client, structured schemas, tool routing, timeouts and usage accounting; changing only a key is insufficient.

## Enable AI And Sources Intentionally

Inspect `data/strategy.yaml:llm_budget`. Choose small explicit daily/monthly/bucket caps before enabling `llm_router`, `agent_system` or `shared_web_research`. Keep hard-stop cost enforcement. Do not raise limits merely to obtain a positive investment signal.

Useful intentional first checks after credential setup:

```powershell
.venv\Scripts\python.exe -m app.main prices IVV VEA AVGO
.venv\Scripts\python.exe -m app.main source-status
.venv\Scripts\python.exe -m app.main llm-budget
.venv\Scripts\python.exe -m services.core_intelligence --status
.venv\Scripts\python.exe -m services.core_intelligence --research --no-agents
```

The research command may fetch public sources and write new local research; no old research is supplied. Remove `--no-agents` only after deliberate agent and budget configuration. Providers may fail, restrict feeds or charge for usage. Unknown or stale essential information must remain unknown or blocked.

## Telegram And Background Operation

Use a new bot token, not a token shared with another running poller. Run `python -m app.main bot`, use `/whoami`, set `ALLOWED_CHAT_ID`, then restart only your new bot. With no allowlist, normal commands are ignored. Test `/help`, `/core_today`, `/core_budget`, `/core_portfolio` and `/system_health`.

Purchase confirmations record a user's report that a manual trade already happened. They never submit an order. Reference-price quantities must remain provisional until reconciled.

After manual qualification, enable only the schedule flags you understand and run `python -m app.main schedule` separately. See `OPERATIONS.md` for startup, stopping and Windows watchdog limitations. No watchdog or background service is installed by copying the project.

## Customize With A Coding Assistant

Open the local folder in your coding assistant and ask it to read `README.md`, `AGENTS.md`, `CLAUDE.md` and `docs/CHAT_SETUP.md`. Specify your portfolio, monthly planning amount, existing account state, risk limits, available providers and separate API budget. Ask for a proposed diff and tests before activation.

Do not assume arbitrary portfolios work by changing a ticker list: validators, asset definitions, sector/factor maps, source coverage and tests must remain consistent. Telegram is not a universal natural-language strategy editor.
