# Privacy, Verification And Honest Claims

## Excluded

No `.env`, owner keys/tokens, Telegram identifiers/sessions, brokerage account data, original position quantities, transaction ledger, database/WAL, provider cache, historical agent output, private research report, screenshot, development log, archive or activated paper account is distributed. No live research assessment is pre-populated.

Application and research **code**, versioned prompts, generic source registries and isolated regression fixtures remain. Historical public disclosures used by tests live in `tests/fixtures/public_sources`; fictional context-routing cases live in `tests/fixtures/strategy_context`. They are not current research, the author's account or initial purchase records.

## Verification Scope

`verification/release_checks.json` records checks actually run on this edition. `MANIFEST.sha256` covers the payload, and `python scripts/verify_release.py` validates hashes and rejects obvious runtime/secret artifacts. Release preparation also performs an exact known-owner credential/identifier check and an independent credential-pattern scanner. Scanner findings never include secret values in public reports.

The same payload is checked again after copying to USB and publishing to GitHub. Tests are run in isolated state without production credentials or paid API calls. No distributed SQLite file or local virtual environment is needed.

Existing operational regressions use an explicit frozen test-only strategy preset
under `tests/fixtures/runtime_strategy.yaml`; they do not enable the distributed
application. `tests/test_educational_first_month.py` separately exercises the actual
disconnected release defaults. This separation preserves meaningful workflow
coverage while keeping new-owner startup safe.

These checks reduce risk; they are not an independent security certification or proof that every possible unknown secret can be detected. Keep your own credentials local, rotate any previously exposed key, and do not treat a deleted GitHub file as erased from old commits.

## Synthetic Versus Actual

The $1,000 initial allocation is an assumed first-month teaching state, with fictional price references and illustrative quantities. It creates no real purchase. The $500 monthly amount is planning capital, not verified cash or an automatic deposit. The application has no real-order route.

Only an explicit real user's manual-purchase report can create user-confirmed execution records in their new installation. Those reports are still distinct from independently verified broker data. Demo quantities must never be reconciled as real shares.

## Limits

No live account integration, current investment recommendation, working Telegram delivery on the recipient's host, paid model access, future uptime or profitable performance is claimed for this disconnected distribution. Default-disabled integrations need deliberate new-owner setup and qualification.
