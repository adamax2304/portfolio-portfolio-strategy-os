# Operations For A New Owner

## Offline Review

```powershell
.venv\Scripts\python.exe -m demo --json
.venv\Scripts\python.exe -m pytest tests/test_demo.py
```

The demonstration uses fixed synthetic data. It is not a market recommendation
or a successful real provider integration test.

## Local Services After Setup

```powershell
.venv\Scripts\python.exe -m app.main bot
```

In a second terminal, after reviewing and enabling your chosen schedule flags:

```powershell
.venv\Scripts\python.exe -m app.main schedule
```

Stop a foreground process with Ctrl+C. Before restarting, verify the previous
instance has exited. Use `Get-CimInstance Win32_Process` to inspect Python
command lines; do not indiscriminately kill every Python process on the computer.
Fresh process heartbeats do not prove research jobs completed successfully.

## Optional Windows Watchdog

Only on your own configured installation:

```powershell
powershell -File scripts\register_watchdog_task.ps1
Get-ScheduledTask -TaskName PortfolioStrategyOS_Watchdog | Get-ScheduledTaskInfo
```

The script replaces a scheduled task of that exact name. Do not run it on a
computer with another Portfolio Strategy OS deployment without reviewing the
collision. It uses an interactive user principal: do not claim it runs after
logout. It cannot operate while the host is asleep, powered off or offline.
It supervises services; it does not independently validate provider or job health.

To pause this watchdog before stopping the local services:

```powershell
Disable-ScheduledTask -TaskName PortfolioStrategyOS_Watchdog
```

Re-enable it only intentionally with `Enable-ScheduledTask` after repairs.
No scheduled task was registered by creating this distribution.

## Inspect Status

```powershell
.venv\Scripts\python.exe -m app.main routine-status
.venv\Scripts\python.exe -m app.main source-status
.venv\Scripts\python.exe -m app.main agent-status
.venv\Scripts\python.exe -m app.main llm-budget
.venv\Scripts\python.exe -m services.core_intelligence --status
```

These routes inspect your new local installation, not the original owner's
history. Some status helpers initialize local tables; keep the DB path separate
from any other installation. `/system_health` provides a compact bot view.
Inspect individual durable job receipts and errors as well as the heartbeat.

## Research Cadence

Daily: fresh prices, material events, card freshness and deterministic ranking.
Quarterly/material event: targeted source and valuation refresh.
Strategic review: longer-horizon thesis and portfolio design.
Use fingerprints and source hashes rather than repeated full daily AI research.
Enable only the jobs you understand; review workstream and global monetary caps.

## Account And Trade Semantics

Targets are desired exposure, not positions. A monthly contribution is not
broker cash. A virtual EIT fill is not a manual purchase. A Telegram purchase
confirmation is user-reported execution, not broker verification. Unknown
execution prices/quantities must remain marked provisional or unknown.
Do not run the legacy `seed` command to create a real account.

## Backup And Recovery

Stop this installation's writers before an offline database copy, or use
SQLite's online backup API for a consistent live snapshot. Never copy only the
live `.db` while ignoring an active WAL. Preserve the original and verify a
restored copy with `PRAGMA quick_check` before directing the application at it.
Do not overwrite a newer valid ledger with an older snapshot; reconcile missing
events using their immutable operation IDs. Keep `.env` and Telegram session
files out of public archives.

`scripts/backup_project.ps1` from the private working tree is intentionally not
included: its generic file archive is not a substitute for a consistent SQLite
backup of an active installation.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| No Telegram replies | Token, private chat allowlist, duplicate bot poller |
| No BUY recommendation | Actual blockers in card/account/risk trace, not a BUY quota |
| No AI calls | Disabled roles/router, zero cap, missing key, unavailable model |
| Stale market data | Timestamp/session/holiday/feed entitlement and provider error |
| Database locked | Duplicate writers and long transactions; preserve DB before repair |
| No current account weights | Complete user reconciliation, not screenshot price estimates |

EIT activation is not transferred in this copy. A new owner must requalify data,
event and execution gates and create a new local paper policy/activation receipt.
Never copy someone else's activation as proof that the new host is ready.
