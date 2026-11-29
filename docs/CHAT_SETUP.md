# Chat-Assisted Setup And Customization

The easiest onboarding is a coding assistant with access to this local folder.
An ordinary web chat cannot inspect or change your local installation unless
you explicitly attach files or provide a suitable integration. The Telegram
`/ask` research command is not an unrestricted configuration editor.

Use this initial prompt, filling in only non-secret information:

```text
Inspect Portfolio Strategy OS, beginning with README.md, 00_START_HERE.md,
AGENTS.md and CLAUDE.md. This is a sanitized distribution, not a running account.

My objective: [long-term accumulation/research/paper evaluation].
My investment horizon: [...]. My currency and time zone: [...].
My desired strategic universe and target weights: [..., total 100%].
My monthly contribution planning budget: [...].
My actual holdings/cash: [separately supplied, or UNKNOWN].
My data providers: [...]. My LLM provider: [...].
My maximum API spending: [daily/rolling/monthly limits].
My notification preference: [Telegram or local reports].

Do not ask me to paste credentials here. I will set them in my local .env.
First run the offline demo and inspect configuration constraints. Distinguish
the historical 22-sleeve demo from the 17-instrument example current context.
Explain required edits before changing strategy authority or risk limits.
Keep account history immutable and real-order execution impossible.
Use source-backed financial periods, version prompts/configuration, run
appropriate tests, then validate one bounded read-only workflow.
Enable paid calls or background jobs only after I explicitly choose the limits.
Never invent missing prices, balances, quantities or broker executions.
```

## What Can Be Customized

Budgets, schedules, data credentials, enabled research roles and notifications
have existing configuration or bot interfaces. Target changes require care:
the current-context validator explicitly checks the supported 17-instrument
example and allocation anchors. Arbitrary portfolios are **not** yet a plug-in
feature. A coding assistant may adapt the validator and related definitions,
but must add tests and preserve risk/account separation. Do not claim that
chatting with the bot alone can safely replace the strategy.

For ordinary planning-budget changes use `/core_budget set AMOUNT month=YYYY-MM`
or `/core_add AMOUNT month=YYYY-MM` in your authorized bot. These do not change
the strategic targets or independently establish broker cash.

## Review Before Automation

Ask the assistant to show the resolved target weights, active roles, cost caps,
data timestamps, account reconciliation status and the exact scheduled jobs.
Compare one saved decision against its actual evidence. Run tests before
deploying changes. Do not optimize the strategy just to generate more alerts.
