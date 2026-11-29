"""SQLite layer (ТЗ §16).

Tables: holdings, transactions, price_snapshots, alerts, watchlist_items,
thesis_notes, daily_reports, news_items, whale_events. The last two are created
now but only populated from V2 (news / 13F-Form4).

`holdings` is a materialised view of `transactions`: every /bought or /sold
records a transaction AND updates the holding's quantity + weighted-average cost.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urldefrag, urlparse


_INIT_DB_LOCK = threading.RLock()
_INITIALIZED_DB_FILES: set[str] = set()
# Persistent cross-process schema gate. Bump this whenever SCHEMA or a data
# migration changes; file-backed runtimes then avoid rerunning every migration
# (and taking an unnecessary SQLite write lock) on each bot/CLI process start.
SCHEMA_VERSION = 2026101102


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical_utc_timestamp(value: str, *, field: str) -> str:
    """Require an explicit offset for capital-relevant lifecycle timestamps."""
    try:
        point = datetime.fromisoformat(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be an ISO-8601 timestamp with UTC offset") from exc
    if point.tzinfo is None or point.utcoffset() is None:
        raise ValueError(f"{field} must include a UTC offset")
    return point.astimezone(timezone.utc).isoformat(timespec="seconds")


SCHEMA = """
CREATE TABLE IF NOT EXISTS holdings (
  id INTEGER PRIMARY KEY,
  ticker TEXT NOT NULL UNIQUE,
  sector TEXT,
  mode TEXT DEFAULT 'core',            -- core / opportunity / speculative
  quantity REAL DEFAULT 0,
  avg_price REAL DEFAULT 0,
  status TEXT DEFAULT 'confirmed_bought',
  broker TEXT,
  thesis TEXT,
  created_at TEXT,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS transactions (
  id INTEGER PRIMARY KEY,
  ticker TEXT NOT NULL,
  sector TEXT,
  mode TEXT DEFAULT 'core',
  action TEXT,                          -- buy / sell
  price REAL,
  quantity REAL,
  amount REAL,                          -- price * quantity
  broker TEXT,
  note TEXT,
  executed_at TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS price_snapshots (
  id INTEGER PRIMARY KEY,
  ticker TEXT NOT NULL,
  price REAL,
  high_52w REAL,
  low_52w REAL,
  rsi REAL,
  ma20 REAL,
  ma50 REAL,
  ma200 REAL,
  drawdown_pct REAL,
  forward_pe REAL,
  beta REAL,
  source TEXT,
  snapshot_at TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY,
  mode TEXT,
  ticker TEXT,
  sector TEXT,
  alert_type TEXT,
  message TEXT,
  score REAL,
  sent_to_telegram INTEGER DEFAULT 0,
  outcome TEXT CHECK(outcome IN ('pending','followed','ignored','result_win','result_loss')) DEFAULT 'pending',
  outcome_updated_at TEXT,
  fingerprint TEXT,                     -- optional caller-supplied dedupe refinement, see add_alert()
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS watchlist_items (
  id INTEGER PRIMARY KEY,
  ticker TEXT NOT NULL UNIQUE,
  sector TEXT,
  note TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS thesis_notes (
  id INTEGER PRIMARY KEY,
  ticker TEXT,
  sector TEXT,
  thesis TEXT,
  alive INTEGER DEFAULT 1,
  created_at TEXT,
  updated_at TEXT
);

CREATE TABLE IF NOT EXISTS daily_reports (
  id INTEGER PRIMARY KEY,
  report_date TEXT UNIQUE,
  payload_json TEXT,
  created_at TEXT
);

CREATE TABLE IF NOT EXISTS news_items (
  id INTEGER PRIMARY KEY,
  ticker TEXT,
  sector TEXT,
  headline TEXT,
  url TEXT,
  source TEXT,
  source_tier TEXT,
  ingest_provider TEXT,
  freshness_status TEXT,
  age_minutes REAL,
  relevance REAL,
  sentiment TEXT,
  published_at TEXT,
  created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_news_ticker_created
  ON news_items(ticker, created_at);

CREATE TABLE IF NOT EXISTS whale_events (
  id INTEGER PRIMARY KEY,
  ticker TEXT,
  event_type TEXT,                      -- 13F / form4
  actor TEXT,
  direction TEXT,                       -- buy / sell
  detail TEXT,
  filed_at TEXT,
  created_at TEXT
);

-- Deduplicated, direction-aware institutional and insider changes. The legacy
-- whale_events table remains for report compatibility, but trading logic uses
-- this table so a static 13F holding cannot be mistaken for accumulation.
CREATE TABLE IF NOT EXISTS smart_money_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  source TEXT NOT NULL,                  -- sec_13f / sec_form4
  actor TEXT,
  event_type TEXT NOT NULL,              -- 13f_change / form4_transaction
  direction TEXT NOT NULL,               -- new_position / increased / reduced / exited / buy / sell
  shares REAL,
  delta_shares REAL,
  delta_pct REAL,
  value_usd REAL,
  filed_at TEXT,
  accession TEXT,
  detail TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_smart_money_ticker_created
  ON smart_money_events(ticker, created_at);
CREATE INDEX IF NOT EXISTS idx_smart_money_direction_created
  ON smart_money_events(direction, created_at);

-- Live mutable flags (e.g. macro_kill_switch state). strategy.yaml's value is
-- only the initial seed; DB overrides it so /macro takes effect on already
-- running processes without a restart (they load strategy.yaml once at start).
CREATE TABLE IF NOT EXISTS settings (
  key TEXT PRIMARY KEY,
  value TEXT,
  updated_at TEXT
);

-- Daily mention counts per ticker/source (services/social_watch.py — Reddit).
-- One row per (ticker, source, day); feeds narrative_acceleration in
-- speculative_score by comparing today's count to trailing history.
CREATE TABLE IF NOT EXISTS social_mentions (
  id INTEGER PRIMARY KEY,
  ticker TEXT NOT NULL,
  source TEXT NOT NULL,
  mention_count INTEGER,
  counted_date TEXT NOT NULL,
  created_at TEXT,
  UNIQUE(ticker, source, counted_date)
);

-- Authentication-free Reddit replacement: short-window media velocity built
-- from deduplicated public news and official catalyst events already collected
-- by the system. Each bucket is immutable and safe to recompute.
CREATE TABLE IF NOT EXISTS narrative_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  observed_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  source TEXT NOT NULL,
  window_minutes INTEGER NOT NULL,
  mention_count INTEGER DEFAULT 0,
  source_count INTEGER DEFAULT 0,
  positive_count INTEGER DEFAULT 0,
  negative_count INTEGER DEFAULT 0,
  baseline_per_hour REAL DEFAULT 0,
  velocity_ratio REAL,
  accelerating INTEGER DEFAULT 0,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_narrative_ticker_observed
  ON narrative_snapshots(ticker, observed_at);

CREATE TABLE IF NOT EXISTS options_activity_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  expiration TEXT,
  call_volume REAL,
  put_volume REAL,
  put_call_volume_ratio REAL,
  call_open_interest REAL,
  put_open_interest REAL,
  put_call_oi_ratio REAL,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_options_activity_ticker_created
  ON options_activity_snapshots(ticker, created_at);

CREATE TABLE IF NOT EXISTS corporate_calendar_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  event_type TEXT NOT NULL,
  event_date TEXT NOT NULL,
  event_time TEXT,
  source TEXT NOT NULL,
  confidence TEXT NOT NULL,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_calendar_ticker_date
  ON corporate_calendar_events(ticker, event_date);

CREATE TABLE IF NOT EXISTS discovered_tickers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  discovered_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  sector TEXT NOT NULL,
  source TEXT NOT NULL,
  price REAL,
  change_pct REAL,
  day_volume REAL,
  avg_volume_3m REAL,
  market_cap REAL,
  discovery_score REAL,
  eligible INTEGER DEFAULT 0,
  reason TEXT,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_discovered_recent
  ON discovered_tickers(last_seen_at, eligible, sector);

CREATE TABLE IF NOT EXISTS source_health (
  source TEXT PRIMARY KEY,
  checked_at TEXT NOT NULL,
  data_as_of TEXT,
  status TEXT NOT NULL,
  age_minutes REAL,
  error TEXT,
  metadata_json TEXT
);

-- Append-only source/API usage telemetry. Source health remains a latest
-- snapshot; this table makes daily calls, returned items and provider cost
-- observable without recording credentials or raw requests.
CREATE TABLE IF NOT EXISTS provider_usage_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  provider TEXT NOT NULL,
  operation TEXT NOT NULL,
  status TEXT NOT NULL,
  calls INTEGER NOT NULL DEFAULT 0,
  items INTEGER NOT NULL DEFAULT 0,
  estimated_cost_usd REAL NOT NULL DEFAULT 0,
  quota_remaining REAL,
  metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_provider_usage_created
  ON provider_usage_logs(created_at, provider);

CREATE TABLE IF NOT EXISTS company_facts_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  cik TEXT NOT NULL,
  filed_at TEXT,
  period_start TEXT,
  period_end TEXT,
  period_kind TEXT,
  fiscal_year INTEGER,
  fiscal_period TEXT,
  revenue REAL,
  net_income REAL,
  operating_cash_flow REAL,
  capex REAL,
  free_cash_flow REAL,
  cash REAL,
  debt REAL,
  shares_outstanding REAL,
  stockholders_equity REAL,
  source TEXT NOT NULL DEFAULT 'SEC Company Facts',
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_company_facts_ticker_filed
  ON company_facts_snapshots(ticker, filed_at);

-- Raw macro headlines from the Telegram watch (services/macro_watch.py).
-- Ingest only — never triggers an alert or auto-action on its own (§26).
CREATE TABLE IF NOT EXISTS macro_signals (
  id INTEGER PRIMARY KEY,
  channel TEXT,
  headline TEXT,
  url TEXT UNIQUE,
  categories TEXT,                      -- comma-separated matched category keys
  severity REAL,
  kill_switch_candidate INTEGER DEFAULT 0,
  published_at TEXT,
  created_at TEXT
);

-- Real cash/gold reserve balance (target_allocations.cash_gold_reserve, §5).
-- Balance = SUM(deposit) - SUM(withdraw); no starting balance row is implied.
CREATE TABLE IF NOT EXISTS cash_ledger (
  id INTEGER PRIMARY KEY,
  action TEXT NOT NULL CHECK(action IN ('deposit','withdraw')),
  amount REAL NOT NULL,
  note TEXT,
  executed_at TEXT,
  created_at TEXT
);

-- Background-analyst buy signals (services/trade_signals.py) — a strict,
-- ranked SUBSET of what digest/analyze would show, one row per actionable
-- idea. Never auto-executed; `status` tracks manual follow-through the same
-- way `alerts.outcome` does.
CREATE TABLE IF NOT EXISTS trade_signals (
  id INTEGER PRIMARY KEY,
  created_at TEXT,
  created_at_utc TEXT,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,                   -- core / opportunity / speculative
  idea_key TEXT,
  sector TEXT,
  action TEXT NOT NULL,                 -- buy (V1 — sell/trim stays in the existing alerts flow)
  amount_usd REAL NOT NULL,
  score REAL,
  confidence REAL,
  horizon TEXT,
  thesis TEXT,
  risks TEXT,
  tradingview_url TEXT,
  status TEXT CHECK(status IN ('pending','followed','ignored','expired')) DEFAULT 'pending',
  status_updated_at TEXT,
  source_payload_json TEXT,
  sent_to_telegram INTEGER DEFAULT 0,
  fingerprint TEXT                      -- dedupe key: ticker|mode|action, see upsert_trade_signal
);

-- Immutable outbound-message ledger.  ``sent_to_telegram`` remains a fast
-- compatibility flag on the proposal, while this table preserves exactly
-- what was rendered, when it was accepted by Telegram, and which grounded
-- decision state produced it.
CREATE TABLE IF NOT EXISTS trade_signal_deliveries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  signal_id INTEGER NOT NULL,
  created_at_utc TEXT NOT NULL,
  sent_at_utc TEXT,
  channel TEXT NOT NULL DEFAULT 'telegram',
  delivery_status TEXT NOT NULL,
  rendered_message TEXT,
  message_hash TEXT,
  state_fingerprint TEXT,
  decision_contract_version TEXT,
  signal_snapshot_json TEXT NOT NULL DEFAULT '{}',
  provider_message_id TEXT,
  error TEXT,
  FOREIGN KEY(signal_id) REFERENCES trade_signals(id)
);
CREATE INDEX IF NOT EXISTS idx_trade_signal_deliveries_signal
  ON trade_signal_deliveries(signal_id, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_trade_signal_deliveries_state
  ON trade_signal_deliveries(state_fingerprint, sent_at_utc);

-- Persistent state machine for conditional entries. An ARMED WATCH remains
-- active after its first Telegram delivery and is checked by a lightweight,
-- deterministic market-hours monitor. It never executes an order.
CREATE TABLE IF NOT EXISTS armed_watch (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,                    -- core / opportunity / speculative
  setup_type TEXT NOT NULL,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN (
    'WATCHING','EVENT_BLOCKED','LEVELS_STALE','READY_FOR_RECALCULATION','ACTIVE',
    'TRIGGERED','EXPIRED','CANCELLED'
  )),
  conditions_json TEXT NOT NULL DEFAULT '{}',
  preferred_entry REAL,
  confirmation_entry REAL,
  stop_level REAL,
  targets_json TEXT,
  last_checked TEXT,
  last_price REAL,
  trigger_reason TEXT,
  source_signal_id INTEGER,
  triggered_at TEXT,
  FOREIGN KEY(source_signal_id) REFERENCES trade_signals(id)
);
CREATE INDEX IF NOT EXISTS idx_armed_watch_status_expires
  ON armed_watch(status, expires_at);
CREATE INDEX IF NOT EXISTS idx_armed_watch_ticker_created
  ON armed_watch(ticker, created_at);
CREATE UNIQUE INDEX IF NOT EXISTS idx_armed_watch_one_active_setup
  ON armed_watch(ticker, mode, setup_type) WHERE status='WATCHING';

-- Good speculative ideas that passed every deterministic/agent gate but
-- lost sector-correlation capacity to a stronger independent setup, or
-- never reached scoring because the sleeve was already at its open-trade/
-- capital cap. Deliberately a separate table, not a new armed_watch
-- status: SQLite cannot ALTER a CHECK constraint without a full table
-- rebuild, and a queued idea has no active monitor (unlike a real watch).
CREATE TABLE IF NOT EXISTS mexc_spec_qualified_queue (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL,
  contract TEXT,
  underlying_ticker TEXT,
  mode TEXT NOT NULL DEFAULT 'speculative',
  setup_type TEXT,
  sector TEXT,
  source_job TEXT NOT NULL,              -- 'mexc_spec_premarket' | 'mexc_spec_opening'
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'QUEUED' CHECK(status IN (
    'QUEUED','PROMOTED','EXPIRED','CANCELLED'
  )),
  reason TEXT NOT NULL,                  -- capacity or correlation explanation
  occupying_watch_id INTEGER,
  occupying_tickers_json TEXT NOT NULL DEFAULT '[]',
  catalyst_summary TEXT,
  evidence_refs_json TEXT NOT NULL DEFAULT '[]',
  payload_json TEXT,                     -- compact TradeSignal snapshot, when one was built
  last_checked_at TEXT,
  FOREIGN KEY(occupying_watch_id) REFERENCES armed_watch(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_mexc_spec_qqueue_active
  ON mexc_spec_qualified_queue(ticker, mode, setup_type) WHERE status='QUEUED';
CREATE INDEX IF NOT EXISTS idx_mexc_spec_qqueue_status_created
  ON mexc_spec_qualified_queue(status, created_at);

-- End-of-day rule-based portfolio state. JSON columns preserve the complete
-- position/sector breakdown while keeping the headline fields queryable.
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  date TEXT NOT NULL UNIQUE,
  portfolio_value REAL NOT NULL DEFAULT 0,
  cash REAL NOT NULL DEFAULT 0,
  positions TEXT NOT NULL DEFAULT '[]',
  sector_weights TEXT NOT NULL DEFAULT '[]',
  daily_change REAL,
  monthly_change REAL,
  drawdown REAL
);
CREATE INDEX IF NOT EXISTS idx_portfolio_snapshots_created
  ON portfolio_snapshots(created_at);

-- Guardian and armed-watch notifications are separate from legacy trading
-- alerts so their lifecycle cannot affect signal calibration.
CREATE TABLE IF NOT EXISTS portfolio_alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  category TEXT NOT NULL,
  ticker TEXT,
  sector TEXT,
  severity TEXT NOT NULL,
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  action TEXT NOT NULL,
  fingerprint TEXT NOT NULL,
  source_id INTEGER,
  status TEXT NOT NULL DEFAULT 'OPEN' CHECK(status IN ('OPEN','RESOLVED')),
  sent_to_telegram INTEGER NOT NULL DEFAULT 0,
  sent_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_portfolio_alerts_created
  ON portfolio_alerts(created_at);
CREATE INDEX IF NOT EXISTS idx_portfolio_alerts_status_category
  ON portfolio_alerts(status, category, created_at);

-- Canonical global market-risk state. The deterministic snapshot is the only
-- source of policy multipliers consumed by signal generation and Armed Watch.
CREATE TABLE IF NOT EXISTS global_market_risk_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  report_type TEXT NOT NULL,
  global_score REAL NOT NULL,
  structural_score REAL,
  tactical_score REAL,
  tactical_regime TEXT,
  blended_raw_regime TEXT,
  regime TEXT NOT NULL,
  raw_regime TEXT,
  previous_score REAL,
  previous_regime TEXT,
  regime_changed INTEGER NOT NULL DEFAULT 0,
  change_reasons_json TEXT NOT NULL DEFAULT '[]',
  blocks_json TEXT NOT NULL DEFAULT '{}',
  policy_json TEXT NOT NULL DEFAULT '{}',
  portfolio_risk_json TEXT NOT NULL DEFAULT '{}',
  data_quality_json TEXT NOT NULL DEFAULT '{}',
  metrics_json TEXT NOT NULL DEFAULT '{}',
  latency_ms REAL,
  telegram_sent INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_global_risk_created
  ON global_market_risk_snapshots(created_at);
CREATE INDEX IF NOT EXISTS idx_global_risk_regime_created
  ON global_market_risk_snapshots(regime, created_at);

CREATE TABLE IF NOT EXISTS global_market_risk_llm_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  snapshot_id INTEGER,
  agent_run_id INTEGER,
  provider TEXT,
  model TEXT,
  verdict TEXT,
  confidence REAL,
  output_json TEXT,
  bundle_hash TEXT,
  created_at TEXT NOT NULL,
  latency_ms REAL,
  status TEXT NOT NULL,
  error TEXT,
  FOREIGN KEY(snapshot_id) REFERENCES global_market_risk_snapshots(id)
);
CREATE INDEX IF NOT EXISTS idx_global_risk_llm_created
  ON global_market_risk_llm_reviews(created_at);
CREATE INDEX IF NOT EXISTS idx_global_risk_llm_hash
  ON global_market_risk_llm_reviews(bundle_hash, created_at);

CREATE TABLE IF NOT EXISTS global_market_risk_alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  snapshot_id INTEGER,
  alert_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  message TEXT NOT NULL,
  telegram_sent INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  dedupe_key TEXT NOT NULL,
  FOREIGN KEY(snapshot_id) REFERENCES global_market_risk_snapshots(id)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_global_risk_alert_dedupe
  ON global_market_risk_alerts(dedupe_key);

CREATE TABLE IF NOT EXISTS investment_thesis (
  ticker TEXT PRIMARY KEY,
  sector TEXT,
  investment_thesis TEXT NOT NULL,
  bull_case_json TEXT NOT NULL DEFAULT '[]',
  invalidation_conditions_json TEXT NOT NULL DEFAULT '[]',
  monitoring_keywords_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

-- Weekly, LLM-free review bundle for an explicit manual Claude review.
CREATE TABLE IF NOT EXISTS portfolio_review_bundles (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  period_start TEXT NOT NULL,
  period_end TEXT NOT NULL,
  payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_portfolio_review_bundles_created
  ON portfolio_review_bundles(created_at);

-- Deterministic CORE accumulation path by target sector. This is pacing and
-- audit state only; it never executes a trade.
CREATE TABLE IF NOT EXISTS core_sector_pacing (
  sector TEXT PRIMARY KEY,
  target_pct REAL,
  vintage_start TEXT,
  vintage_months INTEGER,
  cumulative_invested_usd REAL,
  last_buy_at TEXT,
  months_since_last_buy INTEGER,
  last_drawdown_tier TEXT,
  last_computed_at TEXT
);

-- CORE v3 portfolio-manager queue. Amounts are recommendations only; actual
-- purchases continue to live exclusively in transactions after manual entry.
CREATE TABLE IF NOT EXISTS core_accumulation_queue (
  sector TEXT PRIMARY KEY,
  id INTEGER,
  ticker TEXT,
  role TEXT,
  strategic_need_score REAL,
  timing_score REAL,
  timing_multiplier REAL,
  planned_tranche_usd REAL,
  recommended_now_usd REAL,
  queued_tranche_usd REAL,
  queued_amount_usd REAL DEFAULT 0,
  required_remaining_usd REAL,
  decision TEXT,
  status TEXT DEFAULT 'WAITING',
  trigger_conditions_json TEXT DEFAULT '{}',
  last_timing_score REAL,
  last_checked_at TEXT,
  last_alerted_at TEXT,
  last_ready_fingerprint TEXT,
  source_recommendation_id INTEGER,
  payload_json TEXT,
  created_at TEXT,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS core_thesis_status (
  ticker TEXT PRIMARY KEY,
  status TEXT NOT NULL,
  reason TEXT,
  assessed_at TEXT NOT NULL,
  source TEXT NOT NULL,
  freshness TEXT,
  material_events_json TEXT NOT NULL DEFAULT '[]',
  agent_run_id INTEGER,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_core_thesis_status_assessed
  ON core_thesis_status(assessed_at);
CREATE TABLE IF NOT EXISTS core_recommendations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  sector TEXT NOT NULL,
  strategic_need REAL,
  strategic_entry_quality REAL,
  current_timing REAL,
  diversification_impact TEXT,
  base_tranche_usd REAL NOT NULL DEFAULT 0,
  recommended_amount_usd REAL NOT NULL DEFAULT 0,
  queued_amount_usd REAL NOT NULL DEFAULT 0,
  global_risk_multiplier REAL NOT NULL DEFAULT 1,
  decision TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'RECOMMENDED',
  details_json TEXT,
  transaction_id INTEGER,
  confirmed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_core_recommendations_ticker_created
  ON core_recommendations(ticker, created_at);
CREATE INDEX IF NOT EXISTS idx_core_recommendations_status_created
  ON core_recommendations(status, created_at);

-- Manual outcome labels for delivered trade signals. Kept separate from the
-- legacy trade_signals.status CHECK so existing databases need no table rebuild.
CREATE TABLE IF NOT EXISTS trade_signal_outcomes (
  signal_id INTEGER PRIMARY KEY,
  outcome TEXT NOT NULL CHECK(outcome IN ('followed','ignored','result_win','result_loss')),
  note TEXT,
  reason_code TEXT,
  recorded_at TEXT NOT NULL,
  FOREIGN KEY(signal_id) REFERENCES trade_signals(id)
);
CREATE INDEX IF NOT EXISTS idx_trade_signal_outcomes_recorded
  ON trade_signal_outcomes(recorded_at);

-- Deterministic shadow outcomes for activated entry plans.  These rows never
-- replace the user's manual labels above: they record only what the replay
-- observer can prove from a quote checkpoint, with an explicit quality tag.
CREATE TABLE IF NOT EXISTS trade_signal_model_outcomes (
  signal_id INTEGER PRIMARY KEY,
  watch_id INTEGER,
  outcome TEXT NOT NULL CHECK(outcome IN (
    'result_win','result_loss','expired','unresolved'
  )),
  reason TEXT NOT NULL,
  observed_at_utc TEXT NOT NULL,
  observed_price REAL,
  measurement_quality TEXT NOT NULL,
  source TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  recorded_at TEXT NOT NULL,
  FOREIGN KEY(signal_id) REFERENCES trade_signals(id),
  FOREIGN KEY(watch_id) REFERENCES armed_watch(id)
);
CREATE INDEX IF NOT EXISTS idx_trade_signal_model_outcomes_recorded
  ON trade_signal_model_outcomes(recorded_at);
CREATE INDEX IF NOT EXISTS idx_trade_signal_model_outcomes_outcome
  ON trade_signal_model_outcomes(outcome, recorded_at);

-- Point-in-time quality audits are separate from manual trade outcomes and
-- from the lightweight checkpoint replay. They retain the historical OHLC
-- path and source context used to explain a signal without rewriting the
-- original recommendation or implying a real order was placed.
CREATE TABLE IF NOT EXISTS signal_quality_audits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  signal_id INTEGER NOT NULL,
  audit_version TEXT NOT NULL,
  audited_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  classification TEXT NOT NULL,
  measurement_quality TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  evidence_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(signal_id, audit_version),
  FOREIGN KEY(signal_id) REFERENCES trade_signals(id)
);
CREATE INDEX IF NOT EXISTS idx_signal_quality_audits_audited
  ON signal_quality_audits(audited_at);

CREATE TABLE IF NOT EXISTS armed_watch_quality_audits (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  watch_id INTEGER NOT NULL,
  audit_version TEXT NOT NULL,
  audited_at TEXT NOT NULL,
  classification TEXT NOT NULL,
  measurement_quality TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  evidence_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(watch_id, audit_version),
  FOREIGN KEY(watch_id) REFERENCES armed_watch(id)
);
CREATE INDEX IF NOT EXISTS idx_armed_watch_quality_audits_audited
  ON armed_watch_quality_audits(audited_at);

CREATE TABLE IF NOT EXISTS signal_threshold_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  lookback_days INTEGER NOT NULL,
  payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_signal_threshold_reviews_created
  ON signal_threshold_reviews(created_at);

-- Run history for the two daily routine jobs (pre_market / mid_session) and
-- ad-hoc signal-now invocations — observability, not a feedback mechanism.
CREATE TABLE IF NOT EXISTS routine_runs (
  id INTEGER PRIMARY KEY,
  job_name TEXT NOT NULL,               -- pre_market / mid_session / signal_now
  started_at TEXT,
  finished_at TEXT,
  status TEXT,                          -- running / ok / error
  candidates_count INTEGER DEFAULT 0,
  signals_generated_count INTEGER DEFAULT 0,
  signals_sent_count INTEGER DEFAULT 0,
  ai_used INTEGER DEFAULT 0,
  error TEXT,
  payload_json TEXT,
  ai_provider TEXT,                     -- file_handoff / router / NULL (ai_reasoning disabled)
  ai_status TEXT,                       -- pending_response / applied / fallback_rules / error
  request_id TEXT,                      -- file_handoff only: {job_name}_{timestamp}
  prompt_path TEXT,                     -- file_handoff only: data/routine_llm/prompts/<id>.md
  response_path TEXT,                   -- file_handoff only: set once a response was found+applied
  -- Auto-apply (services/routine.py::auto_apply_previous_response), run BEFORE
  -- this row's own request above — a PREVIOUS request's response, possibly
  -- from a different job_name, picked up and applied automatically.
  auto_applied_request_id TEXT,         -- request_id of the response auto-applied this run, or NULL
  auto_apply_status TEXT,               -- no_pending / stale / invalid_json / schema_error /
                                         -- no_matching_request / dry_run / applied / error / disabled
  auto_apply_signals_sent INTEGER DEFAULT 0,
  auto_apply_error TEXT,
  llm_applied_at TEXT,                  -- set only when auto_apply_status='applied'
  -- dry_run_auto_apply=true rehearsal detail (auto_apply_status='dry_run' only) —
  -- nothing was actually sent/persisted; this is a read-only preview of what
  -- WOULD have happened, kept separate from auto_apply_signals_sent so a real
  -- send count can never be confused with a simulated one.
  auto_apply_would_send_count INTEGER DEFAULT 0,
  auto_apply_would_send_json TEXT       -- JSON list of {ticker, mode, amount_usd}
);

-- Audit-only Swing candidates that were technically interesting but did not
-- become an Armed Watch.  Keeping these rows separate from the watch state
-- makes zero-signal days explainable without turning near-misses into orders.
CREATE TABLE IF NOT EXISTS speculative_shadow_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  run_id INTEGER,
  job_name TEXT,
  ticker TEXT NOT NULL,
  underlying_ticker TEXT,
  setup_type TEXT,
  score REAL,
  confidence REAL,
  reason_code TEXT NOT NULL,
  reason TEXT NOT NULL,
  details_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_speculative_shadow_recent
  ON speculative_shadow_candidates(last_seen_at DESC, reason_code);

-- One short-lived, database-backed lease serializes full research refreshes.
-- It is deliberately not a trading lock: it only avoids concurrent expensive
-- ingestion/decision routines writing the same SQLite evidence state.
CREATE TABLE IF NOT EXISTS routine_execution_leases (
  lease_name TEXT PRIMARY KEY,
  owner_run_id INTEGER NOT NULL,
  owner_job_name TEXT NOT NULL,
  acquired_at TEXT NOT NULL
);

-- Deterministic event inbox for the hybrid scheduler. Both news and market
-- events land here before any LLM is allowed to run.
CREATE TABLE IF NOT EXISTS market_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  occurred_at TEXT,
  event_kind TEXT NOT NULL,              -- news / market
  ticker TEXT NOT NULL,
  modes_json TEXT NOT NULL,
  event_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  headline TEXT,
  url TEXT,
  source TEXT,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE,
  gate_status TEXT NOT NULL,             -- eligible / suppressed
  trigger_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_market_events_created
  ON market_events(created_at);
CREATE INDEX IF NOT EXISTS idx_market_events_ticker
  ON market_events(ticker, created_at);

-- One audit row for every eligible event considered by the staged dispatcher.
-- `would_trigger` is strictly observational: no agent call and no Telegram.
CREATE TABLE IF NOT EXISTS event_trigger_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id INTEGER,
  started_at TEXT NOT NULL,
  finished_at TEXT,
  ticker TEXT NOT NULL,
  modes_json TEXT NOT NULL,
  rollout_stage TEXT NOT NULL,
  status TEXT NOT NULL,
  priority_class TEXT NOT NULL DEFAULT 'general',
  llm_requested INTEGER DEFAULT 0,
  signals_count INTEGER DEFAULT 0,
  sent_count INTEGER DEFAULT 0,
  error TEXT,
  result_json TEXT,
  FOREIGN KEY(event_id) REFERENCES market_events(id)
);
CREATE INDEX IF NOT EXISTS idx_event_trigger_runs_started
  ON event_trigger_runs(started_at);
CREATE INDEX IF NOT EXISTS idx_event_trigger_runs_ticker
  ON event_trigger_runs(ticker, started_at);

-- Calendar-driven after-hours/premarket/opening queue. This keeps known
-- earnings names out of the bounded rotating event-monitor universe.
CREATE TABLE IF NOT EXISTS overnight_event_queue (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  execution_ticker TEXT,
  event_type TEXT NOT NULL,
  event_date TEXT NOT NULL,
  event_time TEXT,
  source TEXT,
  source_event_id INTEGER,
  status TEXT NOT NULL DEFAULT 'scheduled',
  priority_score REAL NOT NULL DEFAULT 0,
  headline TEXT,
  sentiment TEXT,
  gap_pct REAL,
  last_price REAL,
  previous_close REAL,
  quote_as_of TEXT,
  quote_freshness TEXT,
  action_state TEXT,
  payload_json TEXT,
  afterhours_alert_sent INTEGER NOT NULL DEFAULT 0,
  premarket_alert_sent INTEGER NOT NULL DEFAULT 0,
  opening_alert_sent INTEGER NOT NULL DEFAULT 0,
  UNIQUE(ticker, event_type, event_date)
);
CREATE INDEX IF NOT EXISTS idx_overnight_queue_status_date
  ON overnight_event_queue(status, event_date, priority_score);

CREATE TABLE IF NOT EXISTS overnight_event_updates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  queue_id INTEGER NOT NULL,
  phase TEXT NOT NULL,
  status TEXT NOT NULL,
  price REAL,
  previous_close REAL,
  gap_pct REAL,
  as_of TEXT,
  data_freshness TEXT,
  action_state TEXT,
  payload_json TEXT,
  fingerprint TEXT NOT NULL UNIQUE,
  FOREIGN KEY(queue_id) REFERENCES overnight_event_queue(id)
);
CREATE INDEX IF NOT EXISTS idx_overnight_updates_queue
  ON overnight_event_updates(queue_id, created_at);

-- Every attempted or completed OpenRouter call. Cost is stored in USD.
CREATE TABLE IF NOT EXISTS llm_usage_logs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  run_id INTEGER,
  job_name TEXT,
  agent_name TEXT NOT NULL,
  model TEXT NOT NULL,
  model_role TEXT,
  provider TEXT NOT NULL DEFAULT 'openrouter',
  prompt_tokens INTEGER DEFAULT 0,
  completion_tokens INTEGER DEFAULT 0,
  reasoning_tokens INTEGER DEFAULT 0,
  total_tokens INTEGER DEFAULT 0,
  estimated_cost_usd REAL DEFAULT 0,
  actual_cost_usd REAL,
  status TEXT NOT NULL,
  error TEXT,
  request_hash TEXT,
  response_id TEXT,
  finish_reason TEXT,
  request_id TEXT,
  selected_tier TEXT,
  task_type TEXT,
  retry_index INTEGER DEFAULT 0,
  is_review INTEGER DEFAULT 0,
  is_shadow INTEGER DEFAULT 0,
  latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_created_at ON llm_usage_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_usage_agent ON llm_usage_logs(agent_name, created_at);

-- One row per logical routed task.  llm_usage_logs remains the attempt-level
-- provider ledger; this table explains why the task used its tier and records
-- independent-review/shadow outcomes without changing downstream decisions.
CREATE TABLE IF NOT EXISTS llm_routing_requests (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id TEXT NOT NULL UNIQUE,
  parent_request_id TEXT,
  created_at TEXT NOT NULL,
  completed_at TEXT,
  run_id INTEGER,
  job_name TEXT,
  agent_name TEXT NOT NULL,
  task_type TEXT NOT NULL,
  selected_tier TEXT NOT NULL,
  selected_model TEXT NOT NULL,
  routing_reason TEXT NOT NULL,
  escalation_reason TEXT,
  metadata_json TEXT,
  ticker TEXT,
  mode TEXT,
  is_shadow INTEGER NOT NULL DEFAULT 0,
  prompt_tokens INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  latency_ms REAL,
  tool_calls INTEGER NOT NULL DEFAULT 0,
  structured_output_valid INTEGER NOT NULL DEFAULT 0,
  retry_count INTEGER NOT NULL DEFAULT 0,
  confidence REAL,
  independent_review_required INTEGER NOT NULL DEFAULT 0,
  review_model TEXT,
  review_status TEXT,
  model_disagreement INTEGER NOT NULL DEFAULT 0,
  final_downstream_action TEXT,
  status TEXT NOT NULL DEFAULT 'routing'
);
CREATE INDEX IF NOT EXISTS idx_llm_routing_created
  ON llm_routing_requests(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_routing_tier
  ON llm_routing_requests(selected_tier, created_at);
CREATE INDEX IF NOT EXISTS idx_llm_routing_agent
  ON llm_routing_requests(agent_name, task_type, created_at);

CREATE TABLE IF NOT EXISTS llm_shadow_evaluations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  parent_request_id TEXT NOT NULL,
  selected_tier TEXT NOT NULL,
  selected_model TEXT NOT NULL,
  status TEXT NOT NULL,
  schema_valid INTEGER NOT NULL DEFAULT 0,
  output_json TEXT,
  error TEXT,
  prompt_tokens INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  latency_ms REAL,
  FOREIGN KEY(parent_request_id) REFERENCES llm_routing_requests(request_id)
);
CREATE INDEX IF NOT EXISTS idx_llm_shadow_parent
  ON llm_shadow_evaluations(parent_request_id, created_at);

-- A short-lived reservation is created in the same BEGIN IMMEDIATE transaction
-- that checks the caps. This prevents bot/scheduler processes from both passing
-- a stale SELECT and overspending the shared daily/monthly budget.
CREATE TABLE IF NOT EXISTS llm_budget_reservations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  released_at TEXT,
  run_id INTEGER,
  job_name TEXT,
  agent_name TEXT NOT NULL,
  model TEXT NOT NULL,
  model_role TEXT NOT NULL,
  estimated_cost_usd REAL NOT NULL,
  status TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_llm_budget_reservations_status
  ON llm_budget_reservations(status, expires_at);
CREATE INDEX IF NOT EXISTS idx_llm_budget_reservations_created
  ON llm_budget_reservations(created_at);

CREATE TABLE IF NOT EXISTS agent_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  run_id INTEGER,
  job_name TEXT,
  agent_name TEXT NOT NULL,
  ticker TEXT,
  mode TEXT,
  model TEXT,
  status TEXT NOT NULL,
  verdict TEXT,
  confidence REAL,
  confidence_raw REAL,
  confidence_scale TEXT NOT NULL DEFAULT 'UNAVAILABLE',
  input_json TEXT,
  output_json TEXT,
  schema_valid INTEGER DEFAULT 0,
  fallback_used INTEGER DEFAULT 0,
  error TEXT,
  cost_usd REAL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_agent_created ON agent_runs(agent_name, created_at);
CREATE INDEX IF NOT EXISTS idx_agent_runs_ticker ON agent_runs(ticker, created_at);
CREATE INDEX IF NOT EXISTS idx_agent_runs_run_id ON agent_runs(run_id);

CREATE TABLE IF NOT EXISTS research_briefs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  valid_until TEXT,
  run_id INTEGER,
  ticker TEXT NOT NULL,
  mode TEXT,
  summary TEXT,
  bull_case_json TEXT,
  bear_case_json TEXT,
  catalysts_json TEXT,
  risks_json TEXT,
  what_changed TEXT,
  decision_support TEXT,
  confidence REAL,
  source_agent_run_id INTEGER,
  context_version INTEGER NOT NULL DEFAULT 2
);
CREATE INDEX IF NOT EXISTS idx_research_briefs_ticker ON research_briefs(ticker, mode, created_at);

CREATE TABLE IF NOT EXISTS news_event_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT,
  headline TEXT NOT NULL,
  url TEXT,
  source TEXT,
  source_tier TEXT,
  ingest_provider TEXT,
  published_at TEXT,
  event_type TEXT,
  event_strength TEXT,
  sentiment TEXT,
  catalyst_quality TEXT,
  already_priced_in TEXT,
  affected_modes_json TEXT,
  summary TEXT,
  red_flags_json TEXT,
  source_agent_run_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_news_event_reviews_ticker ON news_event_reviews(ticker, created_at);

CREATE TABLE IF NOT EXISTS discovery_scout_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  valid_until TEXT,
  run_id INTEGER,
  job_name TEXT,
  ticker TEXT NOT NULL,
  analysis_ticker TEXT,
  recommended_mode TEXT NOT NULL,
  decision TEXT NOT NULL,
  status TEXT NOT NULL,
  priority_score REAL DEFAULT 0,
  deterministic_score REAL DEFAULT 0,
  confidence REAL DEFAULT 0,
  event_type TEXT,
  source TEXT,
  source_tier TEXT,
  headline TEXT,
  url TEXT,
  published_at TEXT,
  freshness_status TEXT,
  verified_catalyst INTEGER DEFAULT 0,
  requires_opening_confirmation INTEGER DEFAULT 0,
  evidence_json TEXT,
  output_json TEXT,
  source_agent_run_id INTEGER,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_discovery_scout_status
  ON discovery_scout_candidates(status, valid_until, priority_score);
CREATE INDEX IF NOT EXISTS idx_discovery_scout_ticker
  ON discovery_scout_candidates(ticker, created_at);

CREATE TABLE IF NOT EXISTS decision_audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  run_id INTEGER,
  job_name TEXT,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,
  lane TEXT,
  candidate_score REAL,
  passed_hard_gates INTEGER,
  rejected_reason TEXT,
  price_at_decision REAL,
  rsi REAL,
  drawdown_pct REAL,
  valuation_state TEXT,
  macro_state TEXT,
  agent_verdict TEXT,
  agent_confidence REAL,
  final_action TEXT
);
CREATE INDEX IF NOT EXISTS idx_decision_audit_run_id ON decision_audit(run_id);
CREATE INDEX IF NOT EXISTS idx_decision_audit_ticker ON decision_audit(ticker, created_at);

CREATE TABLE IF NOT EXISTS speculative_position_reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  position_status TEXT,
  catalyst_status TEXT,
  momentum_status TEXT,
  recommended_action TEXT,
  days_held INTEGER,
  reason TEXT,
  red_flags_json TEXT,
  source_agent_run_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_spec_position_reviews_ticker
  ON speculative_position_reviews(ticker, created_at);

-- Persisted trade journal: services/agents/speculative_post_mortem.py's
-- structured verdict, previously generated on every /post_mortem (manual or
-- auto-triggered on /sold closing a speculative position) but only ever
-- sent to Telegram and never saved anywhere — this table is that missing
-- persistence, queryable via /journal spec (services/agent_storage.py::
-- save_post_mortem / recent_post_mortems).
CREATE TABLE IF NOT EXISTS speculative_post_mortems (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  outcome_summary TEXT,
  entry_quality TEXT,
  catalyst_assessment TEXT,
  exit_quality TEXT,
  lessons_json TEXT,
  filter_improvement_suggestions_json TEXT,
  module_failed TEXT,
  confidence REAL,
  source_agent_run_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_spec_post_mortems_ticker
  ON speculative_post_mortems(ticker, created_at);

-- One active manual-only stop/target plan per speculative holding.  Holdings
-- remain the source of truth for quantity; this table holds the risk contract.
CREATE TABLE IF NOT EXISTS speculative_risk_plans (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL UNIQUE,
  asset_type TEXT NOT NULL DEFAULT 'security',
  entry_price REAL NOT NULL,
  initial_stop_price REAL NOT NULL,
  active_stop_price REAL NOT NULL,
  tp1_price REAL NOT NULL,
  tp2_price REAL NOT NULL,
  trailing_stop_pct REAL NOT NULL,
  highest_price REAL,
  tp1_reached INTEGER NOT NULL DEFAULT 0,
  opened_at TEXT NOT NULL,
  max_holding_until TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'active',
  last_alert_event TEXT,
  last_alert_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_spec_risk_plans_active
  ON speculative_risk_plans(status, max_holding_until);

CREATE TABLE IF NOT EXISTS speculative_risk_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  event_type TEXT NOT NULL,
  price REAL,
  message TEXT,
  sent_to_telegram INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_spec_risk_events_ticker
  ON speculative_risk_events(ticker, created_at);

CREATE TABLE IF NOT EXISTS agent_calibration_reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  period_start TEXT,
  period_end TEXT,
  summary TEXT,
  recommendations_json TEXT,
  rejected_winners_json TEXT,
  false_positives_json TEXT,
  threshold_suggestions_json TEXT,
  source_agent_run_id INTEGER
);
CREATE INDEX IF NOT EXISTS idx_agent_calibration_created
  ON agent_calibration_reports(created_at);

-- Public MEXC execution-universe discovery. This is deliberately instrument
-- metadata, not an account, execution, order, or analytical market-data table.
CREATE TABLE IF NOT EXISTS mexc_stock_futures (
  symbol TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  underlying_ticker TEXT NOT NULL,
  quote_coin TEXT NOT NULL,
  active INTEGER NOT NULL DEFAULT 1,
  contract_size REAL,
  max_leverage REAL,
  last_price REAL,
  bid_price REAL,
  ask_price REAL,
  amount24 REAL,
  volume24 REAL,
  daily_change_pct REAL,
  funding_rate REAL,
  index_price REAL,
  fair_price REAL,
  market_timestamp INTEGER,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mexc_stock_futures_active
  ON mexc_stock_futures(active, underlying_ticker, quote_coin);
CREATE INDEX IF NOT EXISTS idx_mexc_stock_futures_underlying
  ON mexc_stock_futures(underlying_ticker, active);

-- Decision Attribution Engine (v3.0): one row per (signal, pipeline stage)
-- from services/agents/__init__.py::review_candidates() — score/confidence
-- immediately before and after that stage ran, so "why did this signal end
-- up at score X" is answered from stored data instead of re-deriving it
-- from agent_runs' free-form output_json. sequence_order is the stage's
-- position in the pipeline for that run (1-based), so a trail can be
-- replayed in order.
CREATE TABLE IF NOT EXISTS decision_attribution (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  run_id INTEGER,
  job_name TEXT,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,
  sequence_order INTEGER NOT NULL,
  agent_name TEXT NOT NULL,
  score_before REAL,
  score_after REAL,
  score_impact REAL,
  confidence_before REAL,
  confidence_after REAL,
  confidence_impact REAL,
  decision_effect TEXT,
  reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_decision_attribution_ticker
  ON decision_attribution(ticker, mode, created_at);
CREATE INDEX IF NOT EXISTS idx_decision_attribution_run_id
  ON decision_attribution(run_id);

-- Trade Replay Engine (v3.0): fixed-offset (1h/24h/7d) price checkpoints for
-- every DELIVERED trade_signals row (sent_to_telegram=1) — answers "how did
-- this idea actually play out" independent of whether the user acted on it.
-- One row per (signal_id, offset_label); mfe_pct/mae_pct are the best/worst
-- CLOSING price observed across snapshots taken so far, not true intrabar
-- excursion (this project has no intraday tick history to compute that
-- honestly — see services/trade_replay.py).
CREATE TABLE IF NOT EXISTS trade_replay_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  observed_at_utc TEXT,
  reference_at_utc TEXT,
  entry_state TEXT,
  measurement_quality TEXT,
  signal_id INTEGER NOT NULL,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,
  price_source TEXT,
  offset_label TEXT NOT NULL,
  price REAL,
  price_change_pct REAL,
  mfe_pct REAL,
  mae_pct REAL,
  stop_hit INTEGER NOT NULL DEFAULT 0,
  tp1_hit INTEGER NOT NULL DEFAULT 0,
  tp2_hit INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'ok'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_trade_replay_signal_offset
  ON trade_replay_snapshots(signal_id, offset_label);
CREATE INDEX IF NOT EXISTS idx_trade_replay_ticker
  ON trade_replay_snapshots(ticker, mode, created_at);

-- Batch 19: one row per trade_signals.spec_check() call (the manual-chat
-- ad-hoc live entry check, services/trade_signals.py::spec_check) — so a
-- recommendation given in conversation can later be compared against what
-- price actually did, same purpose as trade_replay_snapshots but for
-- lookups that never became an automated signal/position.
CREATE TABLE IF NOT EXISTS spec_check_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  ok INTEGER NOT NULL,
  error TEXT,
  price REAL,
  data_source TEXT,
  data_freshness TEXT,
  data_age_seconds REAL,
  market_session TEXT,
  data_conflict_json TEXT,
  intraday_conflict INTEGER,
  setup_type TEXT,
  idea_quality_score REAL,
  entry_quality_score REAL,
  entry_tiers_json TEXT,
  chase_risk TEXT,
  precision_allowed INTEGER,
  precision_denied_reason TEXT,
  latency_ms REAL
);
CREATE INDEX IF NOT EXISTS idx_spec_check_log_ticker
  ON spec_check_log(ticker, created_at);

-- Batch 23 (spec-consult finalization): one row per spec_consult.consult()
-- call — the FULL manual-research bundle (not spec_check_log's narrower
-- technical-only snapshot). `id` doubles as the consult_id shown in the
-- CLI/result dict, same convention as spec_check_log. `full_bundle_json` is
-- the complete result dict as returned to the caller (structured columns
-- below duplicate the handful of fields spec-consult-history actually
-- queries on, for a plain SQL WHERE/ORDER BY without json_extract).
CREATE TABLE IF NOT EXISTS spec_consult_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  mode TEXT NOT NULL,
  ok INTEGER NOT NULL,
  error TEXT,
  price REAL,
  deterministic_decision TEXT,
  idea_quality_score REAL,
  entry_quality_score REAL,
  setup_type TEXT,
  entry_tiers_json TEXT,
  stop_price REAL,
  target_prices_json TEXT,
  data_source TEXT,
  data_freshness TEXT,
  data_age_seconds REAL,
  market_session TEXT,
  data_conflict_json TEXT,
  modules_run_json TEXT,
  modules_skipped_json TEXT,
  modules_failed_json TEXT,
  manual_llm_api_calls INTEGER NOT NULL DEFAULT 0,
  latency_ms REAL,
  full_bundle_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_spec_consult_log_ticker
  ON spec_consult_log(ticker, created_at);

-- Batch 23: fixed-offset (1h/6h/24h/7d) measurement snapshots for manual
-- spec-consult calls — the exact same purpose/shape as
-- trade_replay_snapshots, but keyed to spec_consult_log rows instead of
-- trade_signals rows, since spec-consult never creates the latter (see the
-- acceptance audit's finding that spec-consult had NO learning-loop
-- connection at all). Pure measurement dataset, not automatic learning —
-- nothing here adjusts any weight in the scoring pipeline.
CREATE TABLE IF NOT EXISTS spec_consult_replay_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  consult_id INTEGER NOT NULL,
  ticker TEXT NOT NULL,
  offset_label TEXT NOT NULL,
  price REAL,
  price_change_pct REAL,
  mfe_pct REAL,
  mae_pct REAL,
  stop_hit INTEGER NOT NULL DEFAULT 0,
  tp1_hit INTEGER NOT NULL DEFAULT 0,
  tp2_hit INTEGER NOT NULL DEFAULT 0,
  r_multiple REAL,
  status TEXT NOT NULL DEFAULT 'ok'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_spec_consult_replay_consult_offset
  ON spec_consult_replay_snapshots(consult_id, offset_label);
CREATE INDEX IF NOT EXISTS idx_spec_consult_replay_ticker
  ON spec_consult_replay_snapshots(ticker, created_at);

-- Opportunity + Speculative Architecture v2.0.  Persist only material
-- expectation events and the latest/replayable setup state, not every bar.
CREATE TABLE IF NOT EXISTS opportunity_expectation_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  event_type TEXT NOT NULL,
  provider TEXT,
  institution TEXT,
  previous_value TEXT,
  new_value TEXT,
  pct_change REAL,
  event_date TEXT,
  freshness TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  dedupe_key TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_opportunity_expectation_events_ticker
  ON opportunity_expectation_events(ticker, event_date);

CREATE TABLE IF NOT EXISTS opportunity_revision_state (
  ticker TEXT PRIMARY KEY,
  eps_revision_7d REAL,
  eps_revision_30d REAL,
  revenue_revision_30d REAL,
  target_revision_30d REAL,
  rating_revision_score REAL,
  expectation_score REAL,
  price_divergence_score REAL,
  state_json TEXT NOT NULL DEFAULT '{}',
  updated_at TEXT NOT NULL
);

-- Opportunity Discovery v3. Raw numeric business snapshots are retained so
-- quarter-to-quarter derivatives can be computed without asking an LLM to
-- reconstruct missing history. The latest state is a bounded research board,
-- never an order or transaction.
CREATE TABLE IF NOT EXISTS business_change_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  period_end TEXT,
  document_date TEXT,
  document_type TEXT,
  source TEXT,
  source_tier TEXT NOT NULL,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  evidence_json TEXT NOT NULL DEFAULT '[]',
  data_quality_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_business_change_snapshots_ticker
  ON business_change_snapshots(ticker, COALESCE(period_end, document_date));

CREATE TABLE IF NOT EXISTS business_change_state (
  ticker TEXT PRIMARY KEY,
  discovery_priority REAL NOT NULL DEFAULT 0,
  discovery_stage TEXT,
  decision TEXT NOT NULL,
  primary_trigger TEXT,
  state_json TEXT NOT NULL DEFAULT '{}',
  updated_at TEXT NOT NULL
);

-- Opportunity Discovery production hardening.  The global universe and
-- changed-ticker queue are cheap market sensors; evidence remains immutable so
-- every decision can be reconstructed with a strict as-of boundary.
CREATE TABLE IF NOT EXISTS global_discovery_universe (
  canonical_id TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  company_name TEXT NOT NULL,
  exchange TEXT,
  country TEXT,
  security_type TEXT NOT NULL DEFAULT 'equity',
  issuer_id TEXT,
  cik TEXT,
  market_cap REAL,
  avg_dollar_volume REAL,
  source TEXT NOT NULL,
  last_verified TEXT NOT NULL,
  eligibility_status TEXT NOT NULL,
  eligibility_reason TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_global_discovery_security
  ON global_discovery_universe(ticker, exchange);
CREATE INDEX IF NOT EXISTS idx_global_discovery_issuer
  ON global_discovery_universe(issuer_id, eligibility_status);

CREATE TABLE IF NOT EXISTS opportunity_changed_tickers (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  trigger_type TEXT NOT NULL,
  trigger_timestamp TEXT NOT NULL,
  source TEXT NOT NULL,
  priority_hint REAL NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'NEW',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  dedupe_key TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_opportunity_changed_active
  ON opportunity_changed_tickers(status, trigger_timestamp, priority_hint);

CREATE TABLE IF NOT EXISTS opportunity_evidence_registry (
  evidence_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  issuer_id TEXT,
  metric TEXT NOT NULL,
  scope TEXT NOT NULL,
  entity TEXT,
  value_json TEXT,
  unit TEXT,
  period TEXT,
  field_state TEXT NOT NULL,
  source_type TEXT NOT NULL,
  source_document TEXT NOT NULL,
  source_section TEXT,
  source_span TEXT,
  source_timestamp TEXT NOT NULL,
  retrieved_at TEXT NOT NULL,
  freshness_status TEXT NOT NULL,
  confidence TEXT NOT NULL,
  extraction_method TEXT NOT NULL,
  source_tier TEXT NOT NULL DEFAULT 'TIER_1',
  evidence_kind TEXT NOT NULL DEFAULT 'FACT',
  provenance_status TEXT NOT NULL DEFAULT 'VERIFIED',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'ACTIVE',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_opportunity_evidence_ticker
  ON opportunity_evidence_registry(ticker, source_timestamp, metric);

CREATE TABLE IF NOT EXISTS opportunity_issuer_sources (
  issuer_id TEXT PRIMARY KEY,
  company_name TEXT NOT NULL,
  official_ir_domain TEXT,
  official_ir_url TEXT,
  official_newsroom_url TEXT,
  earnings_source_url TEXT,
  source_confidence TEXT NOT NULL DEFAULT 'MEDIUM',
  last_verified TEXT,
  status TEXT NOT NULL DEFAULT 'UNVERIFIED',
  metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS opportunity_documents (
  document_id TEXT PRIMARY KEY,
  issuer_id TEXT,
  ticker TEXT NOT NULL,
  accession TEXT,
  document_type TEXT NOT NULL,
  publication_timestamp TEXT NOT NULL,
  period TEXT,
  official_source TEXT NOT NULL,
  source_url TEXT NOT NULL,
  retrieved_at TEXT NOT NULL,
  content_hash TEXT NOT NULL,
  content_text TEXT,
  provider_status TEXT NOT NULL DEFAULT 'AVAILABLE',
  extraction_status TEXT NOT NULL DEFAULT 'PENDING',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(source_url, content_hash)
);
CREATE INDEX IF NOT EXISTS idx_opportunity_documents_ticker_time
  ON opportunity_documents(ticker, publication_timestamp);
CREATE INDEX IF NOT EXISTS idx_opportunity_documents_issuer_time
  ON opportunity_documents(issuer_id, publication_timestamp);
CREATE INDEX IF NOT EXISTS idx_opportunity_documents_accession
  ON opportunity_documents(accession);

CREATE TABLE IF NOT EXISTS opportunity_web_research_cache (
  cache_key TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  question TEXT NOT NULL,
  source_url TEXT,
  content_hash TEXT,
  publication_timestamp TEXT,
  created_at TEXT NOT NULL,
  expires_at TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_opportunity_web_cache_ticker
  ON opportunity_web_research_cache(ticker, expires_at);

CREATE TABLE IF NOT EXISTS web_research_requests (
  request_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  requester TEXT NOT NULL,
  mode TEXT NOT NULL,
  ticker TEXT NOT NULL,
  issuer_id TEXT,
  question TEXT NOT NULL,
  reason TEXT NOT NULL,
  priority TEXT NOT NULL,
  as_of TEXT NOT NULL,
  budget_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL,
  result_json TEXT NOT NULL DEFAULT '{}',
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  search_calls INTEGER NOT NULL DEFAULT 0,
  fetch_calls INTEGER NOT NULL DEFAULT 0,
  cache_hits INTEGER NOT NULL DEFAULT 0,
  elapsed_ms INTEGER NOT NULL DEFAULT 0,
  estimated_cost REAL NOT NULL DEFAULT 0,
  completeness_before REAL,
  completeness_after REAL,
  decision_before TEXT,
  decision_after TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_web_research_requests_ticker_time
  ON web_research_requests(ticker, created_at);
CREATE INDEX IF NOT EXISTS idx_web_research_requests_status
  ON web_research_requests(status, created_at);

CREATE TABLE IF NOT EXISTS web_research_sources (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  request_id TEXT NOT NULL,
  url TEXT NOT NULL,
  final_url TEXT,
  domain TEXT,
  title TEXT,
  source_tier TEXT NOT NULL,
  published_at TEXT,
  retrieved_at TEXT NOT NULL,
  fetch_status TEXT NOT NULL,
  content_hash TEXT,
  provider TEXT NOT NULL,
  accepted_evidence INTEGER NOT NULL DEFAULT 0,
  rejection_reason TEXT,
  syndication_group_id TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  UNIQUE(request_id, url),
  FOREIGN KEY(request_id) REFERENCES web_research_requests(request_id)
);
CREATE INDEX IF NOT EXISTS idx_web_research_sources_request
  ON web_research_sources(request_id, source_tier, fetch_status);

CREATE TABLE IF NOT EXISTS web_provider_health (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  provider TEXT NOT NULL,
  capability TEXT NOT NULL,
  status TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  successes INTEGER NOT NULL DEFAULT 0,
  timeouts INTEGER NOT NULL DEFAULT 0,
  http_403 INTEGER NOT NULL DEFAULT 0,
  http_429 INTEGER NOT NULL DEFAULT 0,
  failures INTEGER NOT NULL DEFAULT 0,
  latency_ms INTEGER,
  details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_web_provider_health_latest
  ON web_provider_health(provider, capability, created_at);

CREATE TABLE IF NOT EXISTS opportunity_estimate_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  snapshot_date TEXT NOT NULL,
  fy1_eps_mean REAL,
  fy1_eps_high REAL,
  fy1_eps_low REAL,
  fy2_eps_mean REAL,
  fy2_eps_high REAL,
  fy2_eps_low REAL,
  fy1_revenue REAL,
  fy2_revenue REAL,
  analyst_count REAL,
  target_consensus REAL,
  target_high REAL,
  target_low REAL,
  source TEXT NOT NULL,
  payload_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_opportunity_estimates_ticker_date
  ON opportunity_estimate_snapshots(ticker, snapshot_date);

CREATE TABLE IF NOT EXISTS discovery_miss_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  as_of TEXT NOT NULL,
  reason_class TEXT NOT NULL,
  details_json TEXT NOT NULL DEFAULT '{}',
  resolved INTEGER NOT NULL DEFAULT 0,
  resolution_note TEXT
);

CREATE TABLE IF NOT EXISTS opportunity_pipeline_traces (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  ticker TEXT NOT NULL,
  as_of TEXT NOT NULL,
  stage TEXT NOT NULL,
  decision TEXT,
  payload_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_opportunity_trace_ticker
  ON opportunity_pipeline_traces(ticker, as_of, stage);

-- Emerging Business Discovery is an upstream research branch.  It owns
-- research state and a causal Theme Graph, but deliberately has no order,
-- transaction, amount or execution columns.
CREATE TABLE IF NOT EXISTS emerging_discovery_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  completed_at TEXT,
  stage TEXT NOT NULL,
  as_of TEXT NOT NULL,
  status TEXT NOT NULL,
  dry_run INTEGER NOT NULL DEFAULT 0,
  input_count INTEGER NOT NULL DEFAULT 0,
  candidate_count INTEGER NOT NULL DEFAULT 0,
  promoted_count INTEGER NOT NULL DEFAULT 0,
  agent_calls INTEGER NOT NULL DEFAULT 0,
  cost_usd REAL NOT NULL DEFAULT 0,
  telegram_sends INTEGER NOT NULL DEFAULT 0,
  automatic_trades INTEGER NOT NULL DEFAULT 0,
  model_versions_json TEXT NOT NULL DEFAULT '{}',
  prompt_versions_json TEXT NOT NULL DEFAULT '{}',
  stats_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);

-- Separate, data-only comparison receipts. No EBD decision or quality case
-- references this table, so experiment failures cannot promote a candidate.
CREATE TABLE IF NOT EXISTS ebd_funnel_experiment_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ebd_run_id INTEGER NOT NULL UNIQUE,
  version TEXT NOT NULL,
  source_as_of TEXT NOT NULL,
  completed_at TEXT NOT NULL,
  status TEXT NOT NULL,
  snapshot_json TEXT NOT NULL,
  result_json TEXT NOT NULL,
  error TEXT,
  FOREIGN KEY(ebd_run_id) REFERENCES emerging_discovery_runs(id)
);
CREATE INDEX IF NOT EXISTS idx_ebd_funnel_experiment_completed
  ON ebd_funnel_experiment_runs(completed_at);

CREATE TABLE IF NOT EXISTS emerging_candidates (
  candidate_id TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  issuer_id TEXT,
  security_id TEXT,
  event_id TEXT,
  current_state TEXT NOT NULL,
  decision TEXT NOT NULL,
  idea_type TEXT,
  primary_theme_id TEXT,
  business_discovery_score REAL NOT NULL DEFAULT 0,
  survivability_score REAL NOT NULL DEFAULT 0,
  expectations_gap_score REAL NOT NULL DEFAULT 0,
  expectations_gap_score_v2 REAL,
  freshness_score REAL NOT NULL DEFAULT 0,
  evidence_quality_score REAL NOT NULL DEFAULT 0,
  portfolio_fit_score REAL NOT NULL DEFAULT 0,
  thesis_fingerprint TEXT NOT NULL,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  counterevidence_ids_json TEXT NOT NULL DEFAULT '[]',
  candidate_pack_json TEXT NOT NULL DEFAULT '{}',
  discovery_review_json TEXT NOT NULL DEFAULT '{}',
  theme_review_json TEXT NOT NULL DEFAULT '{}',
  analyst_review_json TEXT NOT NULL DEFAULT '{}',
  thesis_status TEXT NOT NULL DEFAULT 'NEW',
  cooldown_until TEXT,
  last_notified_fingerprint TEXT,
  last_notified_at TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_emerging_candidates_state
  ON emerging_candidates(current_state, decision, updated_at);
CREATE INDEX IF NOT EXISTS idx_emerging_candidates_issuer
  ON emerging_candidates(issuer_id, updated_at);

CREATE TABLE IF NOT EXISTS emerging_state_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  ticker TEXT NOT NULL,
  previous_state TEXT,
  new_state TEXT NOT NULL,
  reason TEXT NOT NULL,
  as_of TEXT NOT NULL,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE,
  FOREIGN KEY(candidate_id) REFERENCES emerging_candidates(candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_emerging_state_history_candidate
  ON emerging_state_history(candidate_id, as_of);

CREATE TABLE IF NOT EXISTS emerging_decision_revisions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL, ticker TEXT NOT NULL,
  observed_at TEXT NOT NULL, revision_version TEXT NOT NULL,
  reason TEXT NOT NULL, previous_json TEXT,
  current_json TEXT NOT NULL, fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_emerging_decision_revisions_ticker
  ON emerging_decision_revisions(ticker, observed_at);

CREATE TABLE IF NOT EXISTS emerging_themes (
  theme_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  thesis TEXT NOT NULL,
  causal_chain_json TEXT NOT NULL DEFAULT '[]',
  structural_driver TEXT,
  bottleneck TEXT,
  key_metrics_json TEXT NOT NULL DEFAULT '[]',
  bear_case TEXT,
  invalidation_json TEXT NOT NULL DEFAULT '[]',
  maturity TEXT NOT NULL,
  crowding REAL NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  counterevidence_ids_json TEXT NOT NULL DEFAULT '[]',
  status TEXT NOT NULL DEFAULT 'ACTIVE',
  first_seen_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS emerging_theme_company_links (
  theme_id TEXT NOT NULL,
  issuer_id TEXT NOT NULL,
  ticker TEXT NOT NULL,
  relevance REAL NOT NULL DEFAULT 0,
  confidence REAL NOT NULL DEFAULT 0,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  first_seen_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(theme_id, issuer_id),
  FOREIGN KEY(theme_id) REFERENCES emerging_themes(theme_id)
);
CREATE INDEX IF NOT EXISTS idx_emerging_theme_company_ticker
  ON emerging_theme_company_links(ticker, updated_at);

CREATE TABLE IF NOT EXISTS emerging_milestones (
  candidate_id TEXT NOT NULL,
  milestone_id TEXT NOT NULL,
  description TEXT NOT NULL,
  status TEXT NOT NULL,
  probability REAL NOT NULL DEFAULT 0,
  expected_by TEXT,
  dependencies_json TEXT NOT NULL DEFAULT '[]',
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  first_seen_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  PRIMARY KEY(candidate_id, milestone_id),
  FOREIGN KEY(candidate_id) REFERENCES emerging_candidates(candidate_id)
);

CREATE TABLE IF NOT EXISTS emerging_milestone_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  milestone_id TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  status TEXT NOT NULL,
  probability REAL NOT NULL DEFAULT 0,
  expected_by TEXT,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  fingerprint TEXT NOT NULL UNIQUE,
  FOREIGN KEY(candidate_id) REFERENCES emerging_candidates(candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_emerging_milestone_history_candidate
  ON emerging_milestone_history(candidate_id,milestone_id,observed_at);

CREATE TABLE IF NOT EXISTS emerging_attribution (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id TEXT NOT NULL,
  ticker TEXT NOT NULL,
  horizon_days INTEGER NOT NULL,
  due_at TEXT NOT NULL,
  discovery_as_of TEXT,
  baseline_price REAL,
  baseline_market_as_of TEXT,
  original_decision TEXT,
  original_state TEXT,
  original_thesis_status TEXT,
  thesis_fingerprint TEXT,
  baseline_json TEXT NOT NULL DEFAULT '{}',
  evaluated_at TEXT,
  outcome_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'PENDING',
  fingerprint TEXT NOT NULL UNIQUE,
  FOREIGN KEY(candidate_id) REFERENCES emerging_candidates(candidate_id)
);
CREATE INDEX IF NOT EXISTS idx_emerging_attribution_due
  ON emerging_attribution(status, due_at);

-- EIT owns shadow trading state. EBD and CORE ledgers are never reused.
CREATE TABLE IF NOT EXISTS eit_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL, started_at TEXT NOT NULL, completed_at TEXT,
  status TEXT NOT NULL, details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS eit_candidates (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL UNIQUE, issuer_id TEXT,
  ebd_candidate_id TEXT NOT NULL, ebd_run_id INTEGER,
  ebd_version TEXT NOT NULL, ebd_thesis_fingerprint TEXT NOT NULL,
  source_as_of TEXT NOT NULL, intake_at TEXT NOT NULL,
  status TEXT NOT NULL, business_thesis TEXT, inflection_type TEXT,
  business_score REAL, evidence_confidence REAL, expectations_score REAL,
  survivability_score REAL, validation_json TEXT NOT NULL DEFAULT '{}',
  risk_flags_json TEXT NOT NULL DEFAULT '[]',
  clusters_json TEXT NOT NULL DEFAULT '[]', updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eit_setups (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  candidate_id INTEGER NOT NULL REFERENCES eit_candidates(id),
  fingerprint TEXT NOT NULL UNIQUE,
  eit_version TEXT NOT NULL, ebd_version TEXT NOT NULL,
  source_ebd_candidate_id TEXT NOT NULL, source_ebd_run_id INTEGER,
  source_thesis_fingerprint TEXT NOT NULL,
  setup_policy_version TEXT NOT NULL, regime_version TEXT NOT NULL,
  family TEXT NOT NULL, horizon_days INTEGER NOT NULL,
  created_at TEXT NOT NULL, reference_market_as_of TEXT NOT NULL,
  reference_price REAL NOT NULL, entry_low REAL NOT NULL,
  entry_high REAL NOT NULL, trigger_price REAL NOT NULL,
  no_chase_price REAL NOT NULL, invalidation_price REAL NOT NULL,
  stop_price REAL NOT NULL, tp1 REAL NOT NULL, tp2 REAL NOT NULL,
  gross_rr REAL NOT NULL, net_rr REAL,
  expiry_at TEXT NOT NULL, earnings_date TEXT,
  event_json TEXT NOT NULL DEFAULT '{}',
  hold_earnings INTEGER NOT NULL DEFAULT 0,
  hold_binary_event INTEGER NOT NULL DEFAULT 0,
  regime TEXT NOT NULL, regime_multiplier REAL NOT NULL,
  planned_risk_pct REAL, planned_risk_usd REAL,
  planned_quantity REAL, planned_cash_usd REAL,
  cluster_heat_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'ARMED',
  activated_at TEXT, invalidated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_eit_setups_status ON eit_setups(status,expiry_at);
CREATE TABLE IF NOT EXISTS eit_state_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ticker TEXT NOT NULL,
  setup_id INTEGER REFERENCES eit_setups(id),
  previous_state TEXT, new_state TEXT NOT NULL,
  reason TEXT NOT NULL, at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eit_positions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  setup_id INTEGER NOT NULL UNIQUE REFERENCES eit_setups(id),
  ticker TEXT NOT NULL,
  actual_entry_price REAL NOT NULL CHECK(actual_entry_price>0),
  actual_quantity REAL NOT NULL CHECK(actual_quantity>0),
  actual_entry_at TEXT NOT NULL, user_confirmation TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'OPEN',
  actual_exit_price REAL, actual_exit_at TEXT
);
CREATE TABLE IF NOT EXISTS eit_position_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  position_id INTEGER NOT NULL REFERENCES eit_positions(id),
  event_type TEXT NOT NULL, at TEXT NOT NULL,
  price REAL, quantity REAL, user_confirmation TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eit_policy_trials (
  setup_id INTEGER NOT NULL REFERENCES eit_setups(id),
  policy TEXT NOT NULL CHECK(policy IN ('A','B')),
  policy_version TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'ARMED',
  virtual_entry_at TEXT, virtual_entry_price REAL,
  remaining_fraction REAL NOT NULL DEFAULT 1,
  partial_realized_r REAL NOT NULL DEFAULT 0,
  trail_stop REAL, mfe_r REAL, mae_r REAL, final_r REAL,
  resolved_at TEXT, outcome_type TEXT,
  PRIMARY KEY(setup_id,policy)
);
CREATE TABLE IF NOT EXISTS eit_outcomes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  setup_id INTEGER NOT NULL REFERENCES eit_setups(id),
  policy TEXT NOT NULL, outcome_type TEXT NOT NULL,
  result_r REAL, mfe_r REAL, mae_r REAL,
  recorded_at TEXT NOT NULL, UNIQUE(setup_id,policy)
);
CREATE TABLE IF NOT EXISTS eit_rejections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  fingerprint TEXT NOT NULL UNIQUE,
  ticker TEXT NOT NULL, ebd_candidate_id TEXT,
  thesis_fingerprint TEXT, reasons_json TEXT NOT NULL DEFAULT '[]',
  observed_at TEXT NOT NULL, horizon_days INTEGER NOT NULL,
  due_at TEXT NOT NULL,
  reference_price REAL, reference_market_as_of TEXT,
  reference_source TEXT, price_adjustment TEXT,
  status TEXT NOT NULL,
  outcome_price REAL, outcome_market_as_of TEXT,
  price_change_pct REAL, evaluated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_eit_rejections_due
  ON eit_rejections(status,due_at);
CREATE TABLE IF NOT EXISTS eit_decision_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id INTEGER REFERENCES eit_runs(id), ticker TEXT NOT NULL,
  source_candidate_id TEXT, source_run_id INTEGER,
  observed_at TEXT NOT NULL, source_as_of TEXT,
  eit_version TEXT NOT NULL, ebd_version TEXT,
  payload_json TEXT NOT NULL, fingerprint TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS eit_shadow_positions (
  setup_id INTEGER PRIMARY KEY REFERENCES eit_setups(id),
  status TEXT NOT NULL CHECK(status IN ('PENDING_FILL','OPEN','CLOSED','CANCELLED')),
  signal_at TEXT NOT NULL, expected_entry REAL NOT NULL,
  fill_rule_version TEXT NOT NULL, slippage_bps REAL NOT NULL,
  filled_at TEXT, simulated_fill REAL, quantity REAL,
  initial_risk_usd REAL, cash_used_usd REAL,
  last_mark REAL, last_mark_at TEXT, closed_at TEXT,
  closed_r_a REAL, closed_r_b REAL, close_reason TEXT
);
CREATE TABLE IF NOT EXISTS eit_shadow_equity (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  as_of TEXT NOT NULL UNIQUE, cash_a_usd REAL NOT NULL,
  cash_b_usd REAL NOT NULL,
  equity_a_usd REAL NOT NULL, equity_b_usd REAL NOT NULL,
  drawdown_a_pct REAL NOT NULL, drawdown_b_pct REAL NOT NULL,
  source_health TEXT NOT NULL, details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS eit_rejection_observations (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  rejection_id INTEGER NOT NULL REFERENCES eit_rejections(id),
  horizon_days INTEGER NOT NULL, due_at TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'PENDING', observed_at TEXT,
  price REAL, market_as_of TEXT, change_pct REAL,
  classification TEXT, UNIQUE(rejection_id,horizon_days)
);

CREATE TABLE IF NOT EXISTS scheduler_runtime_builds (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  process_role TEXT NOT NULL,
  pid INTEGER NOT NULL,
  build_id TEXT NOT NULL,
  started_at TEXT NOT NULL,
  heartbeat_at TEXT NOT NULL,
  config_hash TEXT NOT NULL,
  strategy_hash TEXT NOT NULL,
  versions_json TEXT NOT NULL DEFAULT '{}',
  status TEXT NOT NULL DEFAULT 'RUNNING'
);
CREATE INDEX IF NOT EXISTS idx_scheduler_runtime_role
  ON scheduler_runtime_builds(process_role, started_at);

CREATE TABLE IF NOT EXISTS global_discovery_universe_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  canonical_id TEXT NOT NULL,
  ticker TEXT NOT NULL,
  company_name TEXT NOT NULL,
  exchange TEXT,
  country TEXT,
  security_type TEXT NOT NULL,
  issuer_id TEXT,
  cik TEXT,
  market_cap REAL,
  avg_dollar_volume REAL,
  source TEXT NOT NULL,
  verified_at TEXT NOT NULL,
  eligibility_status TEXT NOT NULL,
  eligibility_reason TEXT,
  metadata_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_global_universe_history_ticker_time
  ON global_discovery_universe_history(ticker,verified_at);

-- Canonical operating-company identity is issuer-level.  Tradable listings,
-- including ADRs and local ordinary shares, remain separate security rows.
CREATE TABLE IF NOT EXISTS issuer_master (
  issuer_id TEXT PRIMARY KEY,
  legal_name TEXT NOT NULL,
  common_name TEXT,
  country TEXT,
  domicile TEXT,
  cik TEXT,
  lei TEXT,
  isin_family_json TEXT NOT NULL DEFAULT '[]',
  official_domain TEXT,
  official_ir_domain TEXT,
  identity_confidence TEXT NOT NULL DEFAULT 'LOW',
  status TEXT NOT NULL DEFAULT 'UNRESOLVED',
  source_url TEXT,
  source_tier TEXT NOT NULL DEFAULT 'TIER_3',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_issuer_master_cik ON issuer_master(cik);

CREATE TABLE IF NOT EXISTS security_master (
  security_id TEXT PRIMARY KEY,
  ticker TEXT NOT NULL,
  exchange TEXT NOT NULL,
  country TEXT,
  currency TEXT,
  security_type TEXT NOT NULL DEFAULT 'equity',
  listing_type TEXT NOT NULL DEFAULT 'ORDINARY',
  issuer_id TEXT NOT NULL,
  isin TEXT,
  cusip TEXT,
  depositary TEXT,
  ordinary_shares_per_adr REAL,
  ratio_notation TEXT,
  ratio_confidence TEXT,
  underlying_ticker TEXT,
  underlying_isin TEXT,
  primary_listing INTEGER NOT NULL DEFAULT 0,
  user_accessible INTEGER NOT NULL DEFAULT 0,
  data_quality_score REAL NOT NULL DEFAULT 0,
  identity_confidence TEXT NOT NULL DEFAULT 'LOW',
  status TEXT NOT NULL DEFAULT 'UNRESOLVED',
  source_url TEXT,
  source_tier TEXT NOT NULL DEFAULT 'TIER_3',
  metadata_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE(ticker,exchange),
  FOREIGN KEY(issuer_id) REFERENCES issuer_master(issuer_id)
);
CREATE INDEX IF NOT EXISTS idx_security_master_ticker ON security_master(ticker);
CREATE INDEX IF NOT EXISTS idx_security_master_issuer ON security_master(issuer_id,status);

CREATE TABLE IF NOT EXISTS issuer_classifications (
  issuer_id TEXT PRIMARY KEY,
  sector TEXT,
  industry TEXT,
  primary_theme TEXT,
  secondary_themes_json TEXT NOT NULL DEFAULT '[]',
  economic_clusters_json TEXT NOT NULL DEFAULT '[]',
  confidence TEXT NOT NULL,
  status TEXT NOT NULL,
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  classification_version TEXT NOT NULL,
  method TEXT NOT NULL,
  source_summary_json TEXT NOT NULL DEFAULT '{}',
  conflicts_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  FOREIGN KEY(issuer_id) REFERENCES issuer_master(issuer_id)
);

CREATE TABLE IF NOT EXISTS issuer_classification_history (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  issuer_id TEXT NOT NULL,
  classification_version TEXT NOT NULL,
  classification_json TEXT NOT NULL,
  effective_at TEXT NOT NULL,
  recomputed INTEGER NOT NULL DEFAULT 0,
  reason TEXT,
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_issuer_classification_history
  ON issuer_classification_history(issuer_id,effective_at);

CREATE TABLE IF NOT EXISTS portfolio_taxonomy_reclassifications (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL,
  issuer_id TEXT,
  old_sector TEXT,
  new_sector TEXT,
  classification_version TEXT NOT NULL,
  classification_confidence TEXT NOT NULL,
  reason TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_portfolio_taxonomy_reclass_ticker_time
  ON portfolio_taxonomy_reclassifications(ticker,created_at DESC);

CREATE TABLE IF NOT EXISTS schema_migration_log (
  name TEXT PRIMARY KEY,
  applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scheduler_job_health (
  job_name TEXT PRIMARY KEY,
  last_started_at TEXT,
  last_success_at TEXT,
  last_failure_at TEXT,
  last_error TEXT,
  tickers_scanned INTEGER NOT NULL DEFAULT 0,
  candidates_found INTEGER NOT NULL DEFAULT 0,
  documents_processed INTEGER NOT NULL DEFAULT 0,
  agent_calls INTEGER NOT NULL DEFAULT 0,
  telegram_sends INTEGER NOT NULL DEFAULT 0,
  duration_ms REAL,
  metadata_json TEXT NOT NULL DEFAULT '{}'
);

-- Advisory-only quality oversight. These tables are append-only measurement,
-- reporting and human workflow state. They cannot create orders, watches or
-- capital recommendations and never rewrite the source records they audit.
CREATE TABLE IF NOT EXISTS quality_lifecycle_events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  entity_type TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  ticker TEXT,
  lifecycle_state TEXT NOT NULL,
  state_version TEXT NOT NULL DEFAULT 'quality_lifecycle_v1',
  source_table TEXT NOT NULL,
  source_fingerprint TEXT NOT NULL UNIQUE,
  payload_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_quality_lifecycle_mode_time
  ON quality_lifecycle_events(mode, observed_at);
CREATE INDEX IF NOT EXISTS idx_quality_lifecycle_entity
  ON quality_lifecycle_events(entity_type, entity_id, observed_at);

CREATE TABLE IF NOT EXISTS quality_evaluation_cases (
  case_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  case_type TEXT NOT NULL,
  entity_type TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  ticker TEXT,
  status TEXT NOT NULL DEFAULT 'PENDING',
  severity TEXT NOT NULL DEFAULT 'LOW',
  terminal INTEGER NOT NULL DEFAULT 0,
  measurement_quality TEXT NOT NULL DEFAULT 'UNAVAILABLE',
  classification TEXT NOT NULL,
  source_as_of TEXT,
  due_at TEXT,
  source_fingerprint TEXT NOT NULL UNIQUE,
  metrics_json TEXT NOT NULL DEFAULT '{}',
  evidence_json TEXT NOT NULL DEFAULT '{}',
  agent_trace_json TEXT NOT NULL DEFAULT '{}',
  report_id TEXT,
  processed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_quality_cases_mode_status
  ON quality_evaluation_cases(mode, status, severity, created_at);
CREATE INDEX IF NOT EXISTS idx_quality_cases_entity
  ON quality_evaluation_cases(entity_type, entity_id, updated_at);

CREATE TABLE IF NOT EXISTS quality_mode_reports (
  report_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  period_start TEXT NOT NULL,
  period_end TEXT NOT NULL,
  mode TEXT NOT NULL,
  status TEXT NOT NULL,
  case_count INTEGER NOT NULL DEFAULT 0,
  terminal_count INTEGER NOT NULL DEFAULT 0,
  severity TEXT NOT NULL DEFAULT 'LOW',
  summary TEXT NOT NULL,
  findings_json TEXT NOT NULL DEFAULT '[]',
  positives_json TEXT NOT NULL DEFAULT '[]',
  data_gaps_json TEXT NOT NULL DEFAULT '[]',
  metrics_json TEXT NOT NULL DEFAULT '{}',
  source_agent_run_id INTEGER,
  fingerprint TEXT NOT NULL UNIQUE,
  telegram_sent INTEGER NOT NULL DEFAULT 0,
  last_sent_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_quality_reports_mode_created
  ON quality_mode_reports(mode, created_at);

CREATE TABLE IF NOT EXISTS improvement_proposals (
  proposal_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  proposal_type TEXT NOT NULL,
  severity TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'NEW',
  confidence REAL NOT NULL DEFAULT 0,
  sample_size INTEGER NOT NULL DEFAULT 0,
  recurrence_count INTEGER NOT NULL DEFAULT 0,
  first_seen TEXT,
  last_seen TEXT,
  title TEXT NOT NULL,
  observed_behavior TEXT NOT NULL,
  expected_behavior TEXT NOT NULL,
  root_cause TEXT NOT NULL,
  proposed_change TEXT NOT NULL,
  explicit_non_goals_json TEXT NOT NULL DEFAULT '[]',
  evidence_ids_json TEXT NOT NULL DEFAULT '[]',
  source_case_ids_json TEXT NOT NULL DEFAULT '[]',
  source_report_ids_json TEXT NOT NULL DEFAULT '[]',
  suspected_modules_json TEXT NOT NULL DEFAULT '[]',
  safety_impact TEXT,
  expected_metric_change TEXT,
  required_tests_json TEXT NOT NULL DEFAULT '[]',
  replay_cases_json TEXT NOT NULL DEFAULT '[]',
  rollback_plan TEXT,
  validation_window TEXT,
  developer_prompt TEXT NOT NULL,
  do_not_auto_apply INTEGER NOT NULL DEFAULT 1,
  fingerprint TEXT NOT NULL UNIQUE,
  telegram_sent INTEGER NOT NULL DEFAULT 0,
  last_sent_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_improvement_proposals_status
  ON improvement_proposals(status, severity, updated_at);

CREATE TABLE IF NOT EXISTS proposal_validation_runs (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  proposal_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  build_id TEXT,
  period_start TEXT,
  period_end TEXT,
  status TEXT NOT NULL,
  verdict TEXT NOT NULL,
  before_metrics_json TEXT NOT NULL DEFAULT '{}',
  after_metrics_json TEXT NOT NULL DEFAULT '{}',
  regressions_json TEXT NOT NULL DEFAULT '[]',
  notes TEXT,
  automatic_trades INTEGER NOT NULL DEFAULT 0,
  fingerprint TEXT NOT NULL UNIQUE,
  FOREIGN KEY(proposal_id) REFERENCES improvement_proposals(proposal_id)
);
CREATE INDEX IF NOT EXISTS idx_proposal_validation_proposal
  ON proposal_validation_runs(proposal_id, created_at);

CREATE TABLE IF NOT EXISTS quality_integrity_alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  mode TEXT NOT NULL,
  severity TEXT NOT NULL,
  title TEXT NOT NULL,
  message TEXT NOT NULL,
  source_case_id TEXT,
  status TEXT NOT NULL DEFAULT 'OPEN',
  fingerprint TEXT NOT NULL UNIQUE,
  telegram_sent INTEGER NOT NULL DEFAULT 0,
  sent_at TEXT,
  FOREIGN KEY(source_case_id) REFERENCES quality_evaluation_cases(case_id)
);
CREATE INDEX IF NOT EXISTS idx_quality_integrity_status
  ON quality_integrity_alerts(status, severity, created_at);

CREATE TABLE IF NOT EXISTS opportunity_provider_health (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  provider TEXT NOT NULL,
  capability TEXT NOT NULL,
  status TEXT NOT NULL,
  requests INTEGER NOT NULL DEFAULT 0,
  successes INTEGER NOT NULL DEFAULT 0,
  timeouts INTEGER NOT NULL DEFAULT 0,
  forbidden INTEGER NOT NULL DEFAULT 0,
  rate_limited INTEGER NOT NULL DEFAULT 0,
  empty_results INTEGER NOT NULL DEFAULT 0,
  fallbacks INTEGER NOT NULL DEFAULT 0,
  latency_ms REAL,
  unique_tickers INTEGER NOT NULL DEFAULT 0,
  metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS intraday_setup_state (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ticker TEXT NOT NULL,
  setup_type TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  rvol_tod REAL,
  vwap REAL,
  avwap REAL,
  or5_high REAL,
  or5_low REAL,
  or15_high REAL,
  or15_low REAL,
  or30_high REAL,
  or30_low REAL,
  rs_market REAL,
  rs_sector REAL,
  atr_extension REAL,
  setup_score REAL,
  status TEXT NOT NULL,
  details_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT NOT NULL UNIQUE
);
CREATE INDEX IF NOT EXISTS idx_intraday_setup_state_ticker
  ON intraday_setup_state(ticker, timestamp);
"""


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    # busy_timeout (Batch 24 — reliability fix): SQLite's own default is 0
    # (fail instantly on any lock contention, no retry) — confirmed live as
    # the root cause of real "database is locked" crashes in event_sec_watch/
    # event_market_watch/trade_replay_monitor (all three raised the exact
    # same sqlite3.OperationalError inside init_db's migration check).
    # WAL mode alone doesn't prevent this: it only lets readers avoid
    # blocking on a writer, not two writers/migrators overlapping — and this
    # app has many processes (bot, schedule's many interleaved jobs,
    # telegram-listen, ad-hoc CLI calls) opening connections to the same
    # file. Fifteen seconds is still bounded, but covers a normal overlapping
    # scheduler write without turning a transient lock into a lost job.
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    """Initialize/migrate one database file once per process.

    Frequent scheduler jobs used to rerun every migration on every new
    connection. Several jobs firing together therefore competed as schema
    writers and produced real ``database is locked`` failures. In-memory
    databases remain connection-local and are always initialized; a file DB
    is migrated once, with bounded retry for another process starting at the
    same time.
    """
    row = conn.execute("PRAGMA database_list").fetchone()
    filename = str(row[2] if row and len(row) > 2 else "")
    key = str(Path(filename).resolve()) if filename else None
    with _INIT_DB_LOCK:
        if key and key in _INITIALIZED_DB_FILES:
            return
        if key:
            version_row = conn.execute("PRAGMA user_version").fetchone()
            current_version = int(version_row[0] if version_row else 0)
            if current_version >= SCHEMA_VERSION:
                _INITIALIZED_DB_FILES.add(key)
                return
        for attempt in range(4):
            try:
                _initialize_schema(conn)
                if key:
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
                    conn.commit()
                if key:
                    _INITIALIZED_DB_FILES.add(key)
                return
            except sqlite3.OperationalError as exc:
                conn.rollback()
                if "locked" not in str(exc).lower() or attempt >= 3:
                    raise
                time.sleep(0.25 * (2 ** attempt))


def _initialize_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    _migrate_core_portfolio_manager_lite(conn)
    _migrate_core_capital_safety(conn)
    _migrate_alerts_fingerprint(conn)
    _migrate_trade_signal_sector(conn)
    _migrate_routine_runs_llm_columns(conn)
    _migrate_llm_usage_columns(conn)
    _migrate_opportunity_agent_telemetry(conn)
    _migrate_research_brief_context(conn)
    _migrate_news_columns_and_dedup(conn)
    _migrate_trade_signals_price_columns(conn)
    _migrate_trade_signals_market_data_columns(conn)
    _migrate_trade_signal_lifecycle_columns(conn)
    _migrate_trade_replay_integrity_columns(conn)
    _migrate_trade_signal_delivery_contracts(conn)
    _migrate_legacy_armed_watch_activation_contract(conn)
    _migrate_company_facts_period_columns(conn)
    _migrate_global_market_risk_component_columns(conn)
    _migrate_event_trigger_priority(conn)
    _migrate_armed_watch_lifecycle_statuses(conn)
    _migrate_opportunity_timestamps_to_utc(conn)
    _migrate_opportunity_media_gap_noise(conn)
    _migrate_opportunity_document_duplicates(conn)
    _migrate_opportunity_issuer_identity_sources(conn)
    _migrate_opportunity_legacy_evidence_artifacts(conn)
    _migrate_opportunity_listing_page_artifacts(conn)
    _migrate_opportunity_invalid_scope_labels(conn)
    _migrate_opportunity_telegram_hint_priority(conn)
    _migrate_opportunity_web_evidence_columns(conn)
    _migrate_mixed_provider_evidence_provenance(conn)
    # Entity validation needs a canonical issuer name/domain.  Bootstrap the
    # issuer layer first so an old but valid official document is not
    # mistakenly quarantined merely because a fresh database has not yet
    # populated issuer_master.
    _migrate_issuer_taxonomy_integrity(conn)
    _migrate_web_evidence_entity_integrity(conn)
    _migrate_emerging_discovery_integrity(conn)
    _migrate_emerging_expectations_nullable(conn)
    _migrate_quality_oversight_v1(conn)
    _migrate_quality_queue_v16(conn)
    _migrate_quality_rationalization_v1(conn)
    _migrate_eit_shadow_v15(conn)
    conn.commit()


def _migrate_quality_rationalization_v1(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS quality_rationalization_runs (
          run_id TEXT PRIMARY KEY,
          created_at TEXT NOT NULL,
          rule_version TEXT NOT NULL,
          source_count INTEGER NOT NULL,
          source_hash TEXT NOT NULL,
          sample_population INTEGER NOT NULL,
          sample_selected INTEGER NOT NULL,
          summary_json TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS quality_case_dispositions (
          case_id TEXT PRIMARY KEY,
          run_id TEXT NOT NULL,
          disposition TEXT NOT NULL CHECK(disposition IN (
            'MUST_REVIEW','SAMPLE_REVIEW','DUPLICATE_NO_LLM',
            'SUPERSEDED_NO_LLM','ARCHIVED_LEGACY','REVIEW_BLOCKED')),
          reason TEXT NOT NULL,
          canonical_case_id TEXT,
          superseded_by TEXT,
          sample_selected INTEGER NOT NULL DEFAULT 0 CHECK(sample_selected IN (0,1)),
          sample_stratum TEXT,
          false_negative_research_priority INTEGER NOT NULL DEFAULT 0,
          source_fingerprint TEXT NOT NULL,
          rationalization_version TEXT NOT NULL,
          rationalized_at TEXT NOT NULL,
          FOREIGN KEY(case_id) REFERENCES quality_evaluation_cases(case_id),
          FOREIGN KEY(canonical_case_id) REFERENCES quality_evaluation_cases(case_id),
          FOREIGN KEY(superseded_by) REFERENCES quality_evaluation_cases(case_id),
          FOREIGN KEY(run_id) REFERENCES quality_rationalization_runs(run_id)
        );
        CREATE INDEX IF NOT EXISTS idx_quality_disposition_queue
          ON quality_case_dispositions(disposition,sample_selected);
        CREATE INDEX IF NOT EXISTS idx_quality_disposition_run
          ON quality_case_dispositions(run_id);
        CREATE TABLE IF NOT EXISTS quality_case_disposition_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          case_id TEXT NOT NULL,
          changed_at TEXT NOT NULL,
          previous_disposition TEXT,
          new_disposition TEXT NOT NULL,
          reason TEXT NOT NULL,
          FOREIGN KEY(case_id) REFERENCES quality_evaluation_cases(case_id)
        );
        CREATE INDEX IF NOT EXISTS idx_quality_disposition_events_case
          ON quality_case_disposition_events(case_id,changed_at);
    """)


def _migrate_quality_queue_v16(conn: sqlite3.Connection) -> None:
    columns = {row["name"] for row in conn.execute(
        "PRAGMA table_info(quality_evaluation_cases)")}
    additions = {
        "claimed_by": "TEXT", "lease_until": "TEXT",
        "attempt_count": "INTEGER NOT NULL DEFAULT 0",
        "last_attempt_at": "TEXT", "next_attempt_at": "TEXT",
        "last_error_class": "TEXT", "last_error": "TEXT",
        "duplicate_of": "TEXT",
    }
    for name, sql_type in additions.items():
        if name not in columns:
            conn.execute(f"ALTER TABLE quality_evaluation_cases ADD COLUMN {name} {sql_type}")
    conn.executescript("""
        CREATE INDEX IF NOT EXISTS idx_quality_queue_claim
          ON quality_evaluation_cases(mode,status,next_attempt_at,lease_until,created_at);
        CREATE TABLE IF NOT EXISTS quality_case_attempts (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          case_id TEXT NOT NULL,
          batch_id TEXT NOT NULL,
          started_at TEXT NOT NULL,
          finished_at TEXT,
          status TEXT NOT NULL,
          error_class TEXT,
          error TEXT,
          report_id TEXT,
          FOREIGN KEY(case_id) REFERENCES quality_evaluation_cases(case_id)
        );
        CREATE INDEX IF NOT EXISTS idx_quality_attempts_batch
          ON quality_case_attempts(batch_id,status);
        CREATE INDEX IF NOT EXISTS idx_quality_attempts_case
          ON quality_case_attempts(case_id,started_at);
        CREATE TABLE IF NOT EXISTS quality_case_reviews (
          case_id TEXT PRIMARY KEY,
          report_id TEXT NOT NULL,
          verdict TEXT NOT NULL,
          summary TEXT NOT NULL,
          reviewed_at TEXT NOT NULL,
          FOREIGN KEY(case_id) REFERENCES quality_evaluation_cases(case_id),
          FOREIGN KEY(report_id) REFERENCES quality_mode_reports(report_id)
        );
        CREATE TABLE IF NOT EXISTS scheduler_invocation_receipts (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          job_name TEXT NOT NULL,
          invocation_source TEXT NOT NULL,
          scheduled_at TEXT,
          actual_at TEXT NOT NULL,
          completed_at TEXT,
          status TEXT NOT NULL,
          data_quality TEXT,
          candidates_read INTEGER NOT NULL DEFAULT 0,
          state_changes INTEGER NOT NULL DEFAULT 0,
          setups_created INTEGER NOT NULL DEFAULT 0,
          warnings_json TEXT NOT NULL DEFAULT '[]',
          result_json TEXT NOT NULL DEFAULT '{}',
          error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_scheduler_receipts_job_time
          ON scheduler_invocation_receipts(job_name,actual_at);
        CREATE TABLE IF NOT EXISTS eit_notification_events (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          source_key TEXT NOT NULL UNIQUE,
          event_type TEXT NOT NULL,
          ticker TEXT,
          created_at TEXT NOT NULL,
          payload_json TEXT NOT NULL DEFAULT '{}',
          status TEXT NOT NULL DEFAULT 'PENDING',
          sent_at TEXT,
          last_error TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_eit_notifications_status
          ON eit_notification_events(status,created_at);
    """)


def _migrate_eit_shadow_v15(conn: sqlite3.Connection) -> None:
    additions = {
        "eit_candidates": {
            "decision_snapshot_id": "INTEGER",
        },
        "eit_setups": {
            "decision_snapshot_id": "INTEGER",
            "technical_source_json": "TEXT",
            "cluster_snapshot_json": "TEXT",
            "execution_json": "TEXT",
            "data_quality_state": "TEXT",
        },
        "eit_policy_trials": {
            "peak_r": "REAL", "time_to_1r_at": "TEXT",
            "time_to_2r_at": "TEXT", "time_to_3r_at": "TEXT",
            "giveback_r": "REAL",
        },
        "eit_rejections": {
            "rejection_stage": "TEXT", "source_run_id": "INTEGER",
            "ebd_version": "TEXT", "evidence_json": "TEXT",
            "scores_json": "TEXT", "hard_blocker_json": "TEXT",
            "classification": "TEXT",
        },
    }
    for table, fields in additions.items():
        existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for column, sql_type in fields.items():
            if column not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}")


def _migrate_quality_oversight_v1(conn: sqlite3.Connection) -> None:
    """Record the non-destructive quality-oversight schema installation."""
    name = "quality_oversight_v1"
    if conn.execute(
            "SELECT 1 FROM schema_migration_log WHERE name=?", (name,)
    ).fetchone():
        return
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_emerging_discovery_integrity(conn: sqlite3.Connection) -> None:
    """Keep research attribution point-in-time and preserve milestone changes."""
    columns = {
        row["name"] for row in conn.execute(
            "PRAGMA table_info(emerging_attribution)"
        ).fetchall()
    }
    additions = {
        "discovery_as_of": "TEXT",
        "baseline_price": "REAL",
        "baseline_market_as_of": "TEXT",
        "original_decision": "TEXT",
        "original_state": "TEXT",
        "original_thesis_status": "TEXT",
        "thesis_fingerprint": "TEXT",
        "baseline_json": "TEXT NOT NULL DEFAULT '{}'",
    }
    for name, sql_type in additions.items():
        if name not in columns:
            conn.execute(
                f"ALTER TABLE emerging_attribution ADD COLUMN {name} {sql_type}"
            )
    # Old rows were scheduled against a mutable candidate row. Preserve them
    # for audit, but never evaluate them as if their original baseline existed.
    conn.execute(
        """UPDATE emerging_attribution
           SET status='LEGACY_BASELINE_UNAVAILABLE'
           WHERE status='PENDING'
             AND (thesis_fingerprint IS NULL OR discovery_as_of IS NULL)"""
    )


def _migrate_emerging_expectations_nullable(conn: sqlite3.Connection) -> None:
    """Install a nullable canonical Expectations Gap without rewriting history.

    The original column is ``NOT NULL`` in production databases and converted
    an evidence-owned ``None`` into a misleading numeric zero. SQLite cannot
    relax that constraint in place safely while foreign-key audit tables are
    live, so v2 is canonical and the legacy value stays available for audit.
    """
    name = "emerging_expectations_nullable_v2"
    columns = {
        row["name"] for row in conn.execute(
            "PRAGMA table_info(emerging_candidates)"
        ).fetchall()
    }
    if "expectations_gap_score_v2" not in columns:
        conn.execute(
            "ALTER TABLE emerging_candidates ADD COLUMN expectations_gap_score_v2 REAL"
        )
    if conn.execute(
            "SELECT 1 FROM schema_migration_log WHERE name=?", (name,)
    ).fetchone():
        return

    unavailable = {
        "INSUFFICIENT_DATA", "UNAVAILABLE", "UNRATED", "EXPECTATIONS_UNAVAILABLE",
    }
    rows = conn.execute(
        """SELECT candidate_id,expectations_gap_score,candidate_pack_json,
                  analyst_review_json FROM emerging_candidates"""
    ).fetchall()
    for row in rows:
        try:
            pack = json.loads(row["candidate_pack_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            pack = {}
        try:
            analyst = json.loads(row["analyst_review_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            analyst = {}
        deterministic = ((pack.get("deterministic") or {}).get("expectations_gap") or {})
        status = str(
            deterministic.get("status")
            or analyst.get("expectations_gap_status")
            or pack.get("expectations_gap_status")
            or ""
        ).upper()
        score = (
            deterministic.get("score")
            if deterministic.get("score") is not None
            else analyst.get("expectations_gap_score")
        )
        if score is None and status == "AVAILABLE":
            score = row["expectations_gap_score"]
        canonical = (
            None
            if status in unavailable or status != "AVAILABLE" or score is None
            else float(score)
        )
        conn.execute(
            "UPDATE emerging_candidates SET expectations_gap_score_v2=? WHERE candidate_id=?",
            (canonical, row["candidate_id"]),
        )

    # Keep the incident rows for audit, but close alerts caused by the fixed
    # storage coercion so they do not keep paging on every oversight pass.
    conn.execute(
        """UPDATE quality_integrity_alerts SET status='RESOLVED'
           WHERE status='OPEN' AND mode='EMERGING'
             AND title='Numeric expectations score without evidence'"""
    )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_issuer_taxonomy_integrity(conn: sqlite3.Connection) -> None:
    """Install the issuer/security split and quarantine old inferred sectors.

    The old evidence remains in the audit log; it simply stops being an ACTIVE
    portfolio classification after the canonical taxonomy becomes available.
    """
    name = "issuer_taxonomy_integrity_v1"
    applied = conn.execute(
        "SELECT 1 FROM schema_migration_log WHERE name=?", (name,)
    ).fetchone()
    if not applied:
        conn.execute(
            """UPDATE opportunity_evidence_registry
               SET status='SUPERSEDED_CANONICAL_TAXONOMY_V1'
               WHERE metric='issuer_classification'
                 AND extraction_method='issuer_classification_service'
                 AND evidence_kind='INFERENCE' AND status='ACTIVE'"""
        )
        conn.execute(
            "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
            (name, _now()),
        )
    # Bootstrap is idempotent and also picks up newly refreshed universe rows.
    from services import issuer_identity
    issuer_identity.bootstrap(conn)


def _migrate_opportunity_web_evidence_columns(conn: sqlite3.Connection) -> None:
    columns = {
        row["name"] for row in conn.execute(
            "PRAGMA table_info(opportunity_evidence_registry)"
        ).fetchall()
    }
    additions = {
        "source_tier": "TEXT NOT NULL DEFAULT 'TIER_1'",
        "evidence_kind": "TEXT NOT NULL DEFAULT 'FACT'",
        "provenance_status": "TEXT NOT NULL DEFAULT 'VERIFIED'",
        "metadata_json": "TEXT NOT NULL DEFAULT '{}'",
    }
    for name, sql_type in additions.items():
        if name not in columns:
            conn.execute(
                f"ALTER TABLE opportunity_evidence_registry ADD COLUMN {name} {sql_type}"
            )
    conn.execute(
        """UPDATE opportunity_evidence_registry
           SET source_tier=CASE
             WHEN source_type IN ('sec_filing','company_release','company_ir','regulatory_filing')
               THEN 'TIER_1'
             WHEN source_type='trusted_media' THEN 'TIER_2'
             ELSE COALESCE(NULLIF(source_tier,''),'TIER_3') END"""
    )


def _migrate_mixed_provider_evidence_provenance(conn: sqlite3.Connection) -> None:
    """Quarantine facts whose mixed aggregator provenance was mislabeled Tier 1."""
    name = "opportunity_v34_quarantine_mixed_provider_tier1"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    conn.execute(
        """UPDATE opportunity_evidence_registry
           SET status='INVALIDATED_PROVENANCE_V1'
           WHERE status='ACTIVE'
             AND extraction_method IN (
               'normalized_provider_adapter','issuer_classification_service'
             )
             AND source_tier='TIER_1'
             AND (
               lower(source_document) LIKE '%yfinance_info%'
               OR lower(source_document) LIKE '%finnhub%'
               OR lower(source_document) LIKE '%quote_snapshot%'
             )"""
    )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_web_evidence_entity_integrity(conn: sqlite3.Connection) -> None:
    """Quarantine old public-web facts that cannot be tied to their issuer.

    Earlier enrichment associated every fetched finance page with the requested
    ticker.  The historic raw document is retained for forensic review, but it
    is removed from ACTIVE evidence and cannot feed business quality, capital
    safety, or future bundles.
    """
    name = "opportunity_v35_web_entity_integrity"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    from services import web_evidence_integrity

    def domains_for(issuer_id: str) -> set[str]:
        issuer_row = issuer(conn, issuer_id) or {}
        source = opportunity_issuer_source(conn, issuer_id) or {}
        values = [issuer_row.get("official_domain"), issuer_row.get("official_ir_domain"),
                  source.get("official_ir_domain"), source.get("official_ir_url"),
                  source.get("official_newsroom_url"), source.get("earnings_source_url")]
        output: set[str] = set()
        for value in values:
            text = str(value or "").strip()
            if not text:
                continue
            output.add(web_evidence_integrity.domain_of(text) if "://" in text else text.casefold().removeprefix("www."))
        return {value for value in output if value}

    rows = conn.execute(
        """SELECT evidence_id,ticker,issuer_id,source_document,source_type,
                  source_tier,extraction_method,metadata_json
             FROM opportunity_evidence_registry
             WHERE status='ACTIVE' AND issuer_id IS NOT NULL
               AND lower(source_document) LIKE 'http%'"""
    ).fetchall()
    cache: dict[str, tuple[dict[str, Any], set[str]]] = {}
    for row in rows:
        issuer_id = str(row["issuer_id"])
        if issuer_id not in cache:
            cache[issuer_id] = (issuer(conn, issuer_id) or {}, domains_for(issuer_id))
        issuer_row, domains = cache[issuer_id]
        source_url = str(row["source_document"])
        if web_evidence_integrity.domain_of(source_url).endswith("sec.gov") or \
                str(row["source_type"] or "").lower() == "sec_filing":
            continue
        doc = conn.execute(
            """SELECT content_text FROM opportunity_documents
               WHERE source_url=? ORDER BY retrieved_at DESC LIMIT 1""", (source_url,)
        ).fetchone()
        validation = web_evidence_integrity.validate_entity(
            ticker=str(row["ticker"]), company=str(issuer_row.get("common_name") or issuer_row.get("legal_name") or ""),
            issuer=issuer_row, final_url=source_url, title="",
            content=str(doc["content_text"] or "") if doc else "",
            official_domains=domains,
        )
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            metadata = {}
        metadata["entity_validation"] = validation
        if validation["status"] != "PASS":
            conn.execute(
                """UPDATE opportunity_evidence_registry
                   SET status='QUARANTINED_ENTITY_MISMATCH_V1',metadata_json=?
                   WHERE evidence_id=?""",
                (json.dumps(metadata, ensure_ascii=False), row["evidence_id"]),
            )
            continue
        tier = validation["source_tier"]
        source_type = str(row["source_type"] or "")
        if tier != "TIER_1" and source_type in {
                "company_release", "company_ir", "sec_filing", "regulatory_filing"}:
            source_type = "trusted_media" if tier == "TIER_2" else "web_secondary"
        conn.execute(
            """UPDATE opportunity_evidence_registry
               SET source_tier=?,source_type=?,metadata_json=? WHERE evidence_id=?""",
            (tier, source_type, json.dumps(metadata, ensure_ascii=False), row["evidence_id"]),
        )
    # Preserve the fetched document but make a rejected issuer association
    # visible to diagnostics.  The query is intentionally limited to web-ish
    # sources, not SEC/IR documents which have their own identity contract.
    docs = conn.execute(
        """SELECT document_id,ticker,issuer_id,source_url,content_text,metadata_json
             FROM opportunity_documents
             WHERE issuer_id IS NOT NULL AND lower(source_url) LIKE 'http%'"""
    ).fetchall()
    for doc in docs:
        issuer_id = str(doc["issuer_id"])
        if web_evidence_integrity.domain_of(str(doc["source_url"])).endswith("sec.gov"):
            continue
        if issuer_id not in cache:
            cache[issuer_id] = (issuer(conn, issuer_id) or {}, domains_for(issuer_id))
        issuer_row, domains = cache[issuer_id]
        validation = web_evidence_integrity.validate_entity(
            ticker=str(doc["ticker"]), company=str(issuer_row.get("common_name") or issuer_row.get("legal_name") or ""),
            issuer=issuer_row, final_url=str(doc["source_url"]), title="",
            content=str(doc["content_text"] or ""), official_domains=domains,
        )
        try:
            metadata = json.loads(doc["metadata_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            metadata = {}
        metadata["entity_validation"] = validation
        status = "QUARANTINED_ENTITY_MISMATCH_V1" if validation["status"] != "PASS" else None
        if status:
            conn.execute(
                """UPDATE opportunity_documents
                   SET extraction_status=?,metadata_json=? WHERE document_id=?""",
                (status, json.dumps(metadata, ensure_ascii=False), doc["document_id"]),
            )
        else:
            conn.execute(
                "UPDATE opportunity_documents SET metadata_json=? WHERE document_id=?",
                (json.dumps(metadata, ensure_ascii=False), doc["document_id"]),
            )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_trade_signal_delivery_contracts(conn: sqlite3.Connection) -> None:
    """Retire legacy pending proposals without canonical timestamps/traces."""
    name = "trade_signal_delivery_contract_v2"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    now = _now_utc()
    legacy_ids = [int(row["id"]) for row in conn.execute(
        """SELECT id FROM trade_signals
           WHERE status='pending' AND created_at_utc IS NULL"""
    ).fetchall()]
    if legacy_ids:
        placeholders = ",".join("?" for _ in legacy_ids)
        conn.execute(
            f"UPDATE trade_signals SET status='expired',status_updated_at=? WHERE id IN ({placeholders})",
            [now, *legacy_ids],
        )
        conn.execute(
            f"""UPDATE armed_watch
                SET status='READY_FOR_RECALCULATION',last_checked=?,
                    trigger_reason='legacy signal contract lacks canonical delivery evidence'
                WHERE source_signal_id IN ({placeholders})
                  AND status IN ('WATCHING','ACTIVE')""",
            [now, *legacy_ids],
        )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, now),
    )


def _migrate_legacy_armed_watch_activation_contract(conn: sqlite3.Connection) -> None:
    """Require a fresh plan for every watch created before delivery v2.

    A historical ``TRIGGERED`` row is not a live allocation instruction.  The
    older schema had neither an immutable sent-message record nor a current
    decision-contract fingerprint, so it cannot establish that an entry/stop/
    target plan is still valid.  Preserve the record and its original trigger
    reason, but prevent it from appearing capital-ready until a current scan
    creates a new v2 signal.
    """
    name = "armed_watch_activation_contract_v3"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    now = _now_utc()
    rows = conn.execute(
        """SELECT aw.id,aw.conditions_json
           FROM armed_watch aw
           JOIN trade_signals ts ON ts.id=aw.source_signal_id
           WHERE aw.status IN ('WATCHING','ACTIVE','TRIGGERED')
             AND instr(COALESCE(ts.source_payload_json,''),
                       '\"decision_contract_version\":\"trade_signal_v2\"')=0"""
    ).fetchall()
    for row in rows:
        try:
            conditions = json.loads(row["conditions_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            conditions = {}
        conditions["recalculation_required"] = True
        conditions["recalculation_contract"] = "armed_watch_activation_v3"
        conditions["legacy_trigger_preserved"] = True
        conn.execute(
            """UPDATE armed_watch
               SET conditions_json=?,status='READY_FOR_RECALCULATION',last_checked=?,
                   trigger_reason='legacy watch lacks v2 delivery/activation contract'
               WHERE id=?""",
            (json.dumps(conditions, ensure_ascii=False), now, int(row["id"])),
        )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, now),
    )


def _migrate_opportunity_timestamps_to_utc(conn: sqlite3.Connection) -> None:
    """One-time repair for v3.1 rows written with host-local naive timestamps."""
    name = "opportunity_v31_timestamps_utc"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    local_tz = datetime.now().astimezone().tzinfo
    targets = {
        "opportunity_changed_tickers": ("created_at",),
        "opportunity_evidence_registry": ("created_at", "retrieved_at"),
        "opportunity_estimate_snapshots": ("created_at",),
        "opportunity_pipeline_traces": ("created_at",),
        "discovery_miss_log": ("created_at",),
        "opportunity_provider_health": ("created_at",),
        "opportunity_expectation_events": ("created_at",),
        "business_change_snapshots": ("created_at",),
        "business_change_state": ("updated_at",),
        "opportunity_revision_state": ("updated_at",),
    }
    for table, columns in targets.items():
        for column in columns:
            rows = conn.execute(
                f"SELECT rowid AS _rowid,{column} AS stamp FROM {table} WHERE {column} IS NOT NULL"
            ).fetchall()
            for row in rows:
                stamp = str(row["stamp"] or "")
                try:
                    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
                except ValueError:
                    continue
                if parsed.tzinfo is not None:
                    continue
                normalized = parsed.replace(tzinfo=local_tz).astimezone(timezone.utc).isoformat(
                    timespec="seconds"
                )
                conn.execute(
                    f"UPDATE {table} SET {column}=? WHERE rowid=?",
                    (normalized, row["_rowid"]),
                )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_media_gap_noise(conn: sqlite3.Connection) -> None:
    """Remove v3.1 media rows that incorrectly modeled scope as disclosure.

    The old parser emitted a complete NOT_DISCLOSED vector for every trusted
    news item. Those rows are generated cache artifacts, not source facts.
    Primary SEC/IR evidence and explicit provider failures are untouched.
    """
    name = "opportunity_v31_remove_media_gap_noise"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    conn.execute(
        """DELETE FROM opportunity_evidence_registry
           WHERE source_type='trusted_media'
             AND extraction_method='field_state'
             AND field_state='NOT_DISCLOSED'"""
    )
    rows = conn.execute(
        "SELECT id,evidence_json FROM business_change_snapshots "
        "WHERE source_tier IN ('TIER_2','TIER_3')"
    ).fetchall()
    remove_ids = []
    for row in rows:
        try:
            evidence = json.loads(row["evidence_json"] or "[]")
        except json.JSONDecodeError:
            evidence = []
        source_types = {str(item.get("source_type") or "") for item in evidence
                        if isinstance(item, dict)}
        if source_types and source_types.issubset({"trusted_media"}):
            remove_ids.append(int(row["id"]))
    if remove_ids:
        conn.executemany(
            "DELETE FROM business_change_snapshots WHERE id=?",
            ((row_id,) for row_id in remove_ids),
        )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_document_duplicates(conn: sqlite3.Connection) -> None:
    """Collapse URL-fragment copies of the same immutable issuer document."""
    name = "opportunity_v32_document_content_dedupe"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    conn.execute(
        """DELETE FROM opportunity_documents
           WHERE rowid NOT IN (
             SELECT MIN(rowid) FROM opportunity_documents
             GROUP BY COALESCE(issuer_id,ticker),official_source,content_hash
           )"""
    )
    rows = conn.execute(
        "SELECT rowid,source_url FROM opportunity_documents WHERE instr(source_url,'#')>0"
    ).fetchall()
    for row in rows:
        conn.execute(
            "UPDATE opportunity_documents SET source_url=? WHERE rowid=?",
            (str(row["source_url"]).split("#", 1)[0], row["rowid"]),
        )
    conn.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_opportunity_document_content
           ON opportunity_documents(COALESCE(issuer_id,ticker),official_source,content_hash)"""
    )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_issuer_identity_sources(conn: sqlite3.Connection) -> None:
    """Carry verified sources forward when a name identity gains a CIK."""
    name = "opportunity_v31_issuer_identity_sources"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    securities = conn.execute(
        """SELECT ticker,issuer_id FROM global_discovery_universe
           WHERE issuer_id IS NOT NULL"""
    ).fetchall()
    for security in securities:
        current = str(security["issuer_id"])
        if conn.execute(
            "SELECT 1 FROM opportunity_issuer_sources WHERE issuer_id=?", (current,)
        ).fetchone():
            continue
        legacy = conn.execute(
            """SELECT s.* FROM opportunity_documents d
               JOIN opportunity_issuer_sources s ON s.issuer_id=d.issuer_id
               WHERE d.ticker=? AND d.issuer_id<>?
               ORDER BY s.last_verified DESC LIMIT 1""",
            (str(security["ticker"]).upper(), current),
        ).fetchone()
        if not legacy:
            continue
        conn.execute(
            """INSERT INTO opportunity_issuer_sources
               (issuer_id,company_name,official_ir_domain,official_ir_url,
                official_newsroom_url,earnings_source_url,source_confidence,
                last_verified,status,metadata_json)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (current, legacy["company_name"], legacy["official_ir_domain"],
             legacy["official_ir_url"], legacy["official_newsroom_url"],
             legacy["earnings_source_url"], legacy["source_confidence"],
             legacy["last_verified"], legacy["status"], legacy["metadata_json"]),
        )
        conn.execute(
            "UPDATE opportunity_documents SET issuer_id=? WHERE issuer_id=? AND ticker=?",
            (current, legacy["issuer_id"], str(security["ticker"]).upper()),
        )
        conn.execute(
            "UPDATE opportunity_evidence_registry SET issuer_id=? WHERE issuer_id=? AND ticker=?",
            (current, legacy["issuer_id"], str(security["ticker"]).upper()),
        )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_legacy_evidence_artifacts(conn: sqlite3.Connection) -> None:
    """Quarantine legacy URL and scope artifacts without deleting source history."""
    name = "opportunity_v32_quarantine_legacy_evidence_artifacts"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return

    conn.execute(
        """UPDATE opportunity_evidence_registry
           SET status='SUPERSEDED_DOCUMENT'
           WHERE status='ACTIVE' AND instr(source_document,'#')>0"""
    )
    conn.execute(
        """UPDATE opportunity_evidence_registry AS e
           SET status='SUPERSEDED_SOURCE_TIMESTAMP'
           WHERE e.status='ACTIVE'
             AND EXISTS (
               SELECT 1 FROM opportunity_documents AS d
               WHERE d.ticker=e.ticker
                 AND d.source_url=CASE
                   WHEN instr(e.source_document,'#')>0
                   THEN substr(e.source_document,1,instr(e.source_document,'#')-1)
                   ELSE e.source_document END
                 AND d.publication_timestamp<>e.source_timestamp
             )"""
    )
    rows = conn.execute(
        """SELECT evidence_id,entity FROM opportunity_evidence_registry
           WHERE status='ACTIVE' AND scope='segment'"""
    ).fetchall()
    invalid_ids: list[str] = []
    for row in rows:
        entity = " ".join(str(row["entity"] or "").split()).casefold()
        if (re.match(r"^(?:q[1-4]|fy\d{0,4})\b", entity)
                or any(term in entity for term in (
                    "fueled by", "fuelled by", "driven by", "report for", "results for"
                ))):
            invalid_ids.append(str(row["evidence_id"]))
    if invalid_ids:
        conn.executemany(
            "UPDATE opportunity_evidence_registry SET status='INVALIDATED_SCOPE' "
            "WHERE evidence_id=?",
            ((evidence_id,) for evidence_id in invalid_ids),
        )

    stale_snapshot_ids: list[int] = []
    snapshots = conn.execute(
        "SELECT id,evidence_json FROM business_change_snapshots"
    ).fetchall()
    invalid_set = set(invalid_ids)
    for row in snapshots:
        try:
            evidence = json.loads(row["evidence_json"] or "[]")
        except json.JSONDecodeError:
            evidence = []
        if any(
            isinstance(item, dict) and (
                "#" in str(item.get("source_document") or "")
                or str(item.get("evidence_id") or "") in invalid_set
            )
            for item in evidence
        ):
            stale_snapshot_ids.append(int(row["id"]))
    if stale_snapshot_ids:
        conn.executemany(
            "DELETE FROM business_change_snapshots WHERE id=?",
            ((row_id,) for row_id in stale_snapshot_ids),
        )

    conn.execute(
        """DELETE FROM opportunity_issuer_sources AS s
           WHERE NOT EXISTS (
             SELECT 1 FROM global_discovery_universe AS u WHERE u.issuer_id=s.issuer_id
           ) AND NOT EXISTS (
             SELECT 1 FROM opportunity_documents AS d WHERE d.issuer_id=s.issuer_id
           ) AND NOT EXISTS (
             SELECT 1 FROM opportunity_evidence_registry AS e
             WHERE e.issuer_id=s.issuer_id AND e.status='ACTIVE'
           )"""
    )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_listing_page_artifacts(conn: sqlite3.Connection) -> None:
    """Remove old IR indexes from the document corpus and quarantine their evidence."""
    name = "opportunity_v32_quarantine_ir_listing_pages_v2"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return

    listing_leaves = {
        "investors", "investor-relations", "newsroom", "earnings", "results-reports",
    }

    def is_listing(value: str | None) -> bool:
        path = urlparse(urldefrag(str(value or ""))[0]).path.rstrip("/").casefold()
        return path.rsplit("/", 1)[-1] in listing_leaves

    evidence_ids = [
        str(row["evidence_id"])
        for row in conn.execute(
            "SELECT evidence_id,source_document FROM opportunity_evidence_registry "
            "WHERE status='ACTIVE'"
        ).fetchall()
        if is_listing(row["source_document"])
    ]
    if evidence_ids:
        conn.executemany(
            "UPDATE opportunity_evidence_registry SET status='INVALIDATED_LISTING_PAGE' "
            "WHERE evidence_id=?",
            ((evidence_id,) for evidence_id in evidence_ids),
        )
    document_ids = [
        str(row["document_id"])
        for row in conn.execute(
            "SELECT document_id,source_url FROM opportunity_documents"
        ).fetchall()
        if is_listing(row["source_url"])
    ]
    if document_ids:
        conn.executemany(
            "DELETE FROM opportunity_documents WHERE document_id=?",
            ((document_id,) for document_id in document_ids),
        )

    invalid_set = set(evidence_ids)
    stale_snapshot_ids: list[int] = []
    for row in conn.execute(
        "SELECT id,evidence_json FROM business_change_snapshots"
    ).fetchall():
        try:
            evidence = json.loads(row["evidence_json"] or "[]")
        except json.JSONDecodeError:
            evidence = []
        if any(
            isinstance(item, dict) and str(item.get("evidence_id") or "") in invalid_set
            for item in evidence
        ):
            stale_snapshot_ids.append(int(row["id"]))
    if stale_snapshot_ids:
        conn.executemany(
            "DELETE FROM business_change_snapshots WHERE id=?",
            ((row_id,) for row_id in stale_snapshot_ids),
        )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_invalid_scope_labels(conn: sqlite3.Connection) -> None:
    """Quarantine table headings/non-values previously parsed as entities."""
    name = "opportunity_v33_quarantine_non_entity_scope_labels"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    rows = conn.execute(
        """SELECT evidence_id,ticker,entity FROM opportunity_evidence_registry
           WHERE status='ACTIVE' AND scope IN ('segment','customer_group','end_market')"""
    ).fetchall()
    invalid: list[tuple[str, str]] = []
    for row in rows:
        entity = " ".join(str(row["entity"] or "").split()).casefold().strip(" -")
        if (
            entity in {"y/y", "q/q", "not meaningful", "nm", "n/m", "n/a"}
            or "not a meaningful figure" in entity
            or re.match(r"^(?:y\s*/\s*y|q\s*/\s*q|20\d{2}(?:\s+20\d{2})?)\b", entity)
            or entity in {"revenue in millions", "revenue ($ in millions)"}
        ):
            invalid.append((str(row["evidence_id"]), str(row["ticker"])))
    invalid_ids = {evidence_id for evidence_id, _ in invalid}
    affected_tickers = {ticker for _, ticker in invalid}
    if invalid_ids:
        conn.executemany(
            "UPDATE opportunity_evidence_registry SET status='INVALIDATED_SCOPE_V2' "
            "WHERE evidence_id=?",
            ((evidence_id,) for evidence_id in invalid_ids),
        )
        stale_ids = []
        for row in conn.execute("SELECT id,evidence_json FROM business_change_snapshots").fetchall():
            try:
                evidence = json.loads(row["evidence_json"] or "[]")
            except json.JSONDecodeError:
                evidence = []
            if any(
                isinstance(item, dict)
                and str(item.get("evidence_id") or "") in invalid_ids
                for item in evidence
            ):
                stale_ids.append(int(row["id"]))
        if stale_ids:
            conn.executemany(
                "DELETE FROM business_change_snapshots WHERE id=?",
                ((row_id,) for row_id in stale_ids),
            )
        if affected_tickers:
            conn.executemany(
                "DELETE FROM business_change_state WHERE ticker=?",
                ((ticker,) for ticker in affected_tickers),
            )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_opportunity_telegram_hint_priority(conn: sqlite3.Connection) -> None:
    """Keep previously persisted Telegram events at their hint-only priority ceiling."""
    name = "opportunity_v32_clamp_telegram_hint_priority"
    if conn.execute("SELECT 1 FROM schema_migration_log WHERE name=?", (name,)).fetchone():
        return
    conn.execute(
        """UPDATE opportunity_changed_tickers
           SET priority_hint=40
           WHERE source LIKE 'Telegram:%' AND priority_hint>40"""
    )
    conn.execute(
        "INSERT INTO schema_migration_log(name,applied_at) VALUES (?,?)",
        (name, _now_utc()),
    )


def _migrate_core_capital_safety(conn: sqlite3.Connection) -> None:
    """Idempotent v3.1 safety metadata; existing queue capital is preserved."""
    queue_cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(core_accumulation_queue)"
    ).fetchall()}
    queue_additions = {
        "capital_intent_usd": "REAL DEFAULT 0",
        "preferred_universe_json": "TEXT DEFAULT '[]'",
        "intent_reason": "TEXT",
        "intent_version": "INTEGER DEFAULT 2",
        "previous_preferred_ticker": "TEXT",
    }
    for name, sql_type in queue_additions.items():
        if name not in queue_cols:
            conn.execute(f"ALTER TABLE core_accumulation_queue ADD COLUMN {name} {sql_type}")
    conn.execute(
        """UPDATE core_accumulation_queue
           SET capital_intent_usd=CASE
                 WHEN COALESCE(capital_intent_usd,0)<=0
                 THEN COALESCE(queued_amount_usd,queued_tranche_usd,0)
                 ELSE capital_intent_usd END,
               preferred_universe_json=COALESCE(preferred_universe_json,'[]'),
               intent_version=COALESCE(intent_version,2)"""
    )
    attribution_cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(decision_attribution)"
    ).fetchall()}
    attribution_additions = {
        "decision_before": "TEXT",
        "decision_after": "TEXT",
        "amount_before": "REAL",
        "amount_after": "REAL",
        "impact_type": "TEXT DEFAULT 'NONE'",
    }
    for name, sql_type in attribution_additions.items():
        if name not in attribution_cols:
            conn.execute(f"ALTER TABLE decision_attribution ADD COLUMN {name} {sql_type}")


def _migrate_core_portfolio_manager_lite(conn: sqlite3.Connection) -> None:
    """Expand the v3 advisory queue in place without losing live state."""
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(core_accumulation_queue)"
    ).fetchall()}
    additions = {
        "id": "INTEGER",
        "role": "TEXT",
        "queued_amount_usd": "REAL DEFAULT 0",
        "created_at": "TEXT",
        "status": "TEXT DEFAULT 'WAITING'",
        "trigger_conditions_json": "TEXT DEFAULT '{}'",
        "last_timing_score": "REAL",
        "last_checked_at": "TEXT",
        "last_alerted_at": "TEXT",
        "last_ready_fingerprint": "TEXT",
        "source_recommendation_id": "INTEGER",
    }
    for name, sql_type in additions.items():
        if name not in cols:
            conn.execute(
                f"ALTER TABLE core_accumulation_queue ADD COLUMN {name} {sql_type}"
            )
    now = _now()
    conn.execute(
        """UPDATE core_accumulation_queue
           SET id=COALESCE(id, rowid),
               created_at=COALESCE(created_at, updated_at, ?),
               status=CASE
                 WHEN status='CANCELLED' THEN 'CANCELLED'
                 WHEN status='COMPLETED' THEN 'COMPLETED'
                 WHEN COALESCE(queued_tranche_usd,0)<=0 THEN 'COMPLETED'
                 WHEN status='READY' THEN 'READY'
                 ELSE 'WAITING' END,
               queued_amount_usd=CASE
                 WHEN COALESCE(queued_amount_usd,0)=0 AND COALESCE(queued_tranche_usd,0)>0
                   THEN queued_tranche_usd
                 ELSE COALESCE(queued_amount_usd, queued_tranche_usd, 0) END,
               last_timing_score=COALESCE(last_timing_score, timing_score),
               trigger_conditions_json=COALESCE(trigger_conditions_json, '{}')""",
        (now,),
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_core_queue_status "
        "ON core_accumulation_queue(status, updated_at)"
    )


def _migrate_armed_watch_lifecycle_statuses(conn: sqlite3.Connection) -> None:
    """Expand the old four-state CHECK constraint without losing live watches."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='armed_watch'"
    ).fetchone()
    sql = str(row["sql"] or "") if row else ""
    if "EVENT_BLOCKED" in sql:
        return
    conn.execute("DROP INDEX IF EXISTS idx_armed_watch_status_expires")
    conn.execute("DROP INDEX IF EXISTS idx_armed_watch_ticker_created")
    conn.execute("DROP INDEX IF EXISTS idx_armed_watch_one_active_setup")
    conn.execute("ALTER TABLE armed_watch RENAME TO armed_watch__legacy")
    conn.execute("""
        CREATE TABLE armed_watch (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          ticker TEXT NOT NULL,
          mode TEXT NOT NULL,
          setup_type TEXT NOT NULL,
          created_at TEXT NOT NULL,
          expires_at TEXT NOT NULL,
          status TEXT NOT NULL CHECK(status IN (
            'WATCHING','EVENT_BLOCKED','LEVELS_STALE','READY_FOR_RECALCULATION','ACTIVE',
            'TRIGGERED','EXPIRED','CANCELLED'
          )),
          conditions_json TEXT NOT NULL DEFAULT '{}',
          preferred_entry REAL,
          confirmation_entry REAL,
          stop_level REAL,
          targets_json TEXT,
          last_checked TEXT,
          last_price REAL,
          trigger_reason TEXT,
          source_signal_id INTEGER,
          triggered_at TEXT,
          FOREIGN KEY(source_signal_id) REFERENCES trade_signals(id)
        )
    """)
    conn.execute("""
        INSERT INTO armed_watch (
          id,ticker,mode,setup_type,created_at,expires_at,status,conditions_json,
          preferred_entry,confirmation_entry,stop_level,targets_json,last_checked,
          last_price,trigger_reason,source_signal_id,triggered_at
        )
        SELECT
          id,ticker,mode,setup_type,created_at,expires_at,status,conditions_json,
          preferred_entry,confirmation_entry,stop_level,targets_json,last_checked,
          last_price,trigger_reason,source_signal_id,triggered_at
        FROM armed_watch__legacy
    """)
    conn.execute("DROP TABLE armed_watch__legacy")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_armed_watch_status_expires "
                 "ON armed_watch(status, expires_at)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_armed_watch_ticker_created "
                 "ON armed_watch(ticker, created_at)")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_armed_watch_one_active_setup "
                 "ON armed_watch(ticker, mode, setup_type) WHERE status='WATCHING'")


def _migrate_event_trigger_priority(conn: sqlite3.Connection) -> None:
    cols = {
        row["name"] for row in conn.execute(
            "PRAGMA table_info(event_trigger_runs)"
        ).fetchall()
    }
    if "priority_class" not in cols:
        conn.execute(
            "ALTER TABLE event_trigger_runs "
            "ADD COLUMN priority_class TEXT NOT NULL DEFAULT 'general'"
        )


def _migrate_trade_signal_sector(conn: sqlite3.Connection) -> None:
    """Persist sector ownership for pacing and audit without rebuilding history."""
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(trade_signals)"
    ).fetchall()}
    if "sector" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN sector TEXT")


def _migrate_trade_signals_price_columns(conn: sqlite3.Connection) -> None:
    """entry_price/stop_price/target_prices were computed on every TradeSignal
    (see services/trade_signals.py) but silently dropped at persistence time
    — save_trade_signal only ever wrote a subset of as_dict()'s keys. Trade
    Replay Engine (v3.0) needs them to know what to compare a later price
    against, so they're promoted to real columns here rather than staying
    trapped in the (mostly unpopulated) source_payload_json blob."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(trade_signals)").fetchall()}
    if "entry_price" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN entry_price REAL")
    if "stop_price" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN stop_price REAL")
    if "target_prices_json" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN target_prices_json TEXT")
    if "market_regime" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN market_regime TEXT")
    if "setup_type" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN setup_type TEXT")
    outcome_cols = {row["name"] for row in
                    conn.execute("PRAGMA table_info(trade_signal_outcomes)").fetchall()}
    if "reason_code" not in outcome_cols:
        conn.execute("ALTER TABLE trade_signal_outcomes ADD COLUMN reason_code TEXT")
    post_mortem_cols = {row["name"] for row in
                        conn.execute("PRAGMA table_info(speculative_post_mortems)").fetchall()}
    if "module_failed" not in post_mortem_cols:
        conn.execute("ALTER TABLE speculative_post_mortems ADD COLUMN module_failed TEXT")


def _migrate_trade_signals_market_data_columns(conn: sqlite3.Connection) -> None:
    """Batch 17.9 — same 'silently dropped' pattern as entry_price/setup_type
    above: Module 16/17's multi_timeframe_alignment/technical_score/
    intraday_conflict/data_freshness were computed on every speculative
    TradeSignal but never reached the DB, so trade_replay_snapshots'
    MFE/MAE and trade_signal_outcomes' win/loss had nothing to correlate
    them against. The 4 fields analytics actually buckets/averages by get
    real columns; everything else (full technical_score breakdown,
    structure/FVG/liquidity/order-block/intraday detail, live-quote
    source/timestamp/conflict) goes into one JSON catch-all — same
    source_payload_json-style convention already used elsewhere here."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(trade_signals)").fetchall()}
    if "multi_timeframe_alignment" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN multi_timeframe_alignment TEXT")
    if "technical_score_total" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN technical_score_total REAL")
    if "intraday_conflict" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN intraday_conflict INTEGER DEFAULT 0")
    if "data_freshness" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN data_freshness TEXT")
    if "market_data_json" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN market_data_json TEXT")


def _migrate_trade_signal_lifecycle_columns(conn: sqlite3.Connection) -> None:
    """Canonical idea identity and UTC creation time for safe lifecycle/replay.

    Action is a state of an idea, not a second unrelated proposal.  The two
    additive columns let new rows move from WATCH -> ARMED WATCH -> BUY in
    place and let replay avoid guessing the timezone of historical rows.
    """
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(trade_signals)").fetchall()}
    if "idea_key" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN idea_key TEXT")
    if "created_at_utc" not in cols:
        conn.execute("ALTER TABLE trade_signals ADD COLUMN created_at_utc TEXT")
    conn.execute(
        "UPDATE trade_signals SET idea_key=UPPER(mode || ':' || ticker) "
        "WHERE idea_key IS NULL OR idea_key=''"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trade_signals_idea_pending "
        "ON trade_signals(idea_key, mode, status, created_at)"
    )


def _migrate_trade_replay_integrity_columns(conn: sqlite3.Connection) -> None:
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(trade_replay_snapshots)"
    ).fetchall()}
    if "observed_at_utc" not in cols:
        conn.execute("ALTER TABLE trade_replay_snapshots ADD COLUMN observed_at_utc TEXT")
    if "price_source" not in cols:
        conn.execute("ALTER TABLE trade_replay_snapshots ADD COLUMN price_source TEXT")
    for name, sql_type in {
        "reference_at_utc": "TEXT",
        "entry_state": "TEXT",
        "measurement_quality": "TEXT",
    }.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE trade_replay_snapshots ADD COLUMN {name} {sql_type}")


def _migrate_company_facts_period_columns(conn: sqlite3.Connection) -> None:
    """Make duration semantics durable for pre-existing SEC snapshot tables."""
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(company_facts_snapshots)"
    ).fetchall()}
    if "period_start" not in cols:
        conn.execute("ALTER TABLE company_facts_snapshots ADD COLUMN period_start TEXT")
    if "period_kind" not in cols:
        conn.execute("ALTER TABLE company_facts_snapshots ADD COLUMN period_kind TEXT")


def _migrate_global_market_risk_component_columns(conn: sqlite3.Connection) -> None:
    """Persist structural heat separately from trade-timing stress."""
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(global_market_risk_snapshots)"
    ).fetchall()}
    additions = {
        "structural_score": "REAL",
        "tactical_score": "REAL",
        "tactical_regime": "TEXT",
        "blended_raw_regime": "TEXT",
    }
    for name, sql_type in additions.items():
        if name not in cols:
            conn.execute(
                f"ALTER TABLE global_market_risk_snapshots ADD COLUMN {name} {sql_type}"
            )


def _migrate_llm_usage_columns(conn: sqlite3.Connection) -> None:
    """Add budget/accounting fields without resetting an existing database."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(llm_usage_logs)").fetchall()}
    if "model_role" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN model_role TEXT")
    if "reasoning_tokens" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN reasoning_tokens INTEGER DEFAULT 0")
    if "finish_reason" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN finish_reason TEXT")
    if "request_id" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN request_id TEXT")
    if "selected_tier" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN selected_tier TEXT")
    if "task_type" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN task_type TEXT")
    if "retry_index" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN retry_index INTEGER DEFAULT 0")
    if "is_review" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN is_review INTEGER DEFAULT 0")
    if "is_shadow" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN is_shadow INTEGER DEFAULT 0")
    if "latency_ms" not in cols:
        conn.execute("ALTER TABLE llm_usage_logs ADD COLUMN latency_ms REAL")


def _migrate_routine_runs_llm_columns(conn: sqlite3.Connection) -> None:
    """Backward-compatible column add for DBs created before the file-handoff
    LLM columns existed on `routine_runs`. Safe to call every init_db()."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(routine_runs)").fetchall()}
    for col in ("ai_provider", "ai_status", "request_id", "prompt_path", "response_path",
               "auto_applied_request_id", "auto_apply_status", "auto_apply_error", "llm_applied_at",
               "auto_apply_would_send_json"):
        if col not in cols:
            conn.execute(f"ALTER TABLE routine_runs ADD COLUMN {col} TEXT")
    for col in ("auto_apply_signals_sent", "auto_apply_would_send_count"):
        if col not in cols:
            conn.execute(f"ALTER TABLE routine_runs ADD COLUMN {col} INTEGER DEFAULT 0")


def _migrate_alerts_fingerprint(conn: sqlite3.Connection) -> None:
    """Backward-compatible column add for DBs created before `fingerprint`
    existed on `alerts` (SQLite CREATE TABLE IF NOT EXISTS doesn't add columns
    to an already-existing table). Safe to call every init_db()."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(alerts)").fetchall()}
    if "fingerprint" not in cols:
        conn.execute("ALTER TABLE alerts ADD COLUMN fingerprint TEXT")


def _migrate_research_brief_context(conn: sqlite3.Connection) -> None:
    """Version cached briefs so changed evidence contracts cannot reuse stale output."""
    cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(research_briefs)"
    ).fetchall()}
    if "context_version" not in cols:
        conn.execute(
            "ALTER TABLE research_briefs ADD COLUMN context_version INTEGER NOT NULL DEFAULT 1"
        )


def _migrate_news_columns_and_dedup(conn: sqlite3.Connection) -> None:
    """Add source provenance and enforce durable news identity constraints."""
    news_cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(news_items)"
    ).fetchall()}
    if "source_tier" not in news_cols:
        conn.execute("ALTER TABLE news_items ADD COLUMN source_tier TEXT")
    if "ingest_provider" not in news_cols:
        conn.execute("ALTER TABLE news_items ADD COLUMN ingest_provider TEXT")
    if "freshness_status" not in news_cols:
        conn.execute("ALTER TABLE news_items ADD COLUMN freshness_status TEXT")
    if "age_minutes" not in news_cols:
        conn.execute("ALTER TABLE news_items ADD COLUMN age_minutes REAL")

    review_cols = {row["name"] for row in conn.execute(
        "PRAGMA table_info(news_event_reviews)"
    ).fetchall()}
    if "source_tier" not in review_cols:
        conn.execute("ALTER TABLE news_event_reviews ADD COLUMN source_tier TEXT")
    if "ingest_provider" not in review_cols:
        conn.execute("ALTER TABLE news_event_reviews ADD COLUMN ingest_provider TEXT")

    # Keep the earliest immutable observation for each stable story identity.
    conn.execute(
        """DELETE FROM news_items
           WHERE id NOT IN (
             SELECT MIN(id) FROM news_items
             GROUP BY COALESCE(ticker,''),
               CASE WHEN COALESCE(url,'') <> '' THEN 'url:' || url
                    ELSE 'headline:' || COALESCE(headline,'') || '|' || COALESCE(published_at,'')
               END
           )"""
    )
    conn.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_news_ticker_url_unique
           ON news_items(ticker, url) WHERE COALESCE(url,'') <> ''"""
    )
    conn.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_news_ticker_headline_unique
           ON news_items(ticker, headline, COALESCE(published_at,''))
           WHERE COALESCE(url,'') = ''"""
    )


# --- holdings / transactions ------------------------------------------------
def get_holding(conn: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM holdings WHERE ticker = ?", (ticker.upper(),)
    ).fetchone()


def get_holdings(
    conn: sqlite3.Connection, mode: str | None = None, include_zero: bool = False
) -> list[sqlite3.Row]:
    q = "SELECT * FROM holdings"
    conds, params = [], []
    if mode:
        conds.append("mode = ?")
        params.append(mode)
    if not include_zero:
        conds.append("quantity > 0")
    if conds:
        q += " WHERE " + " AND ".join(conds)
    q += " ORDER BY sector, ticker"
    return conn.execute(q, params).fetchall()


def record_buy(
    conn: sqlite3.Connection,
    ticker: str,
    price: float,
    quantity: float,
    *,
    sector: str | None = None,
    mode: str = "core",
    broker: str | None = None,
    note: str | None = None,
    executed_at: str | None = None,
    source: str = "broker",
) -> None:
    """Insert a buy transaction and upsert the holding (weighted-avg cost).

    Cash accounting model (deliberately explicit, see README "Cash model"):
    `cash_ledger` (target_allocations.cash_gold_reserve) and core/speculative
    buys are INDEPENDENT pools by default (`source="broker"` — money assumed
    to come from outside the tracked reserve, e.g. a fresh bank transfer
    straight to the broker). Pass `source="cash"` when this buy is actually
    funded FROM the tracked reserve — it atomically records a matching
    `cash_ledger` withdrawal so book value and monthly net_contributions don't
    double-count the same dollars as both "cash on hand" and "stock bought".

    Mixed-mode safety (`holdings.ticker` is UNIQUE — one row per ticker, not
    per (ticker, mode)): buying a ticker that already has an OPEN position
    (quantity > 0) in a DIFFERENT mode is REJECTED with ValueError rather than
    silently merging the quantity/avg_price and overwriting the holding's
    mode — that would corrupt sector-weight/budget attribution (e.g. shares
    bought with an opportunity thesis silently becoming "core" forever, or
    vice versa). A closed/zero-quantity position (fully sold, or a `planned`
    placeholder) has nothing to conflict with, so a fresh mode is allowed
    freely — see README "Mixed-mode holdings" for the full rationale and the
    alternatives considered (composite (ticker, mode) uniqueness, silent
    aggregate) and why this was judged safest.
    """
    if price <= 0:
        raise ValueError("price must be > 0")
    if quantity <= 0:
        raise ValueError("quantity must be > 0")
    if source not in ("broker", "cash"):
        raise ValueError("source must be 'broker' or 'cash'")
    if mode not in ("core", "opportunity", "speculative"):
        raise ValueError("mode must be 'core', 'opportunity' or 'speculative'")
    ticker = ticker.upper()
    ts = _now()
    amount = price * quantity

    row = get_holding(conn, ticker)
    if row is not None and (row["quantity"] or 0) > 0 and row["mode"] != mode:
        raise ValueError(
            f"{ticker} already has an open {row['mode']} position "
            f"({row['quantity']:g} shares) — can't also buy it as {mode}. "
            f"Sell/close the existing position first, or buy with mode={row['mode']} to add to it."
        )

    transaction_cur = conn.execute(
        """INSERT INTO transactions
           (ticker, sector, mode, action, price, quantity, amount, broker, note, executed_at, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (ticker, sector, mode, "buy", price, quantity, amount, broker, note,
         executed_at or ts, ts),
    )
    if row is None:
        conn.execute(
            """INSERT INTO holdings
               (ticker, sector, mode, quantity, avg_price, status, broker, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (ticker, sector, mode, quantity, price, "confirmed_bought", broker, ts, ts),
        )
    else:
        old_qty = row["quantity"] or 0.0
        old_avg = row["avg_price"] or 0.0
        new_qty = old_qty + quantity
        new_avg = ((old_qty * old_avg) + (quantity * price)) / new_qty if new_qty else 0.0
        conn.execute(
            """UPDATE holdings SET quantity=?, avg_price=?, status='confirmed_bought',
               sector=COALESCE(?, sector), mode=?, broker=COALESCE(?, broker), updated_at=?
               WHERE ticker=?""",
            (new_qty, new_avg, sector, mode, broker, ts, ticker),
        )
    if source == "cash":
        conn.execute(
            """INSERT INTO cash_ledger (action, amount, note, executed_at, created_at)
               VALUES ('withdraw', ?, ?, ?, ?)""",
            (amount, note or f"funded {ticker} buy", executed_at or ts, ts),
        )
    transaction_id = int(transaction_cur.lastrowid)
    if mode == "core":
        _reconcile_core_purchase(
            conn, ticker=ticker, sector=sector, amount_usd=amount,
            transaction_id=transaction_id, confirmed_at=executed_at or ts,
        )
    conn.commit()


def _migrate_opportunity_agent_telemetry(conn: sqlite3.Connection) -> None:
    """Backfill bounded decision-impact telemetry on existing agent_runs."""
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()}
    additions = {
        "latency_ms": "REAL",
        "input_tokens": "INTEGER NOT NULL DEFAULT 0",
        "output_tokens": "INTEGER NOT NULL DEFAULT 0",
        "cache_hit": "INTEGER NOT NULL DEFAULT 0",
        "decision_before": "TEXT",
        "decision_after": "TEXT",
        "amount_before": "REAL",
        "amount_after": "REAL",
        "confidence_before": "REAL",
        "confidence_after": "REAL",
        "impact_type": "TEXT",
        "confidence_raw": "REAL",
        "confidence_scale": "TEXT NOT NULL DEFAULT 'UNAVAILABLE'",
    }
    for name, sql_type in additions.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE agent_runs ADD COLUMN {name} {sql_type}")
    conn.commit()


def record_sell(
    conn: sqlite3.Connection,
    ticker: str,
    price: float,
    quantity: float,
    *,
    note: str | None = None,
    executed_at: str | None = None,
) -> tuple[bool, str]:
    ticker = ticker.upper()
    row = get_holding(conn, ticker)
    if row is None or (row["quantity"] or 0) <= 0:
        return False, f"No open position in {ticker}."
    held = row["quantity"]
    sell_qty = min(quantity, held)
    ts = _now()
    conn.execute(
        """INSERT INTO transactions
           (ticker, sector, mode, action, price, quantity, amount, note, executed_at, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (ticker, row["sector"], row["mode"], "sell", price, sell_qty, price * sell_qty,
         note, executed_at or ts, ts),
    )
    new_qty = held - sell_qty
    status = "closed" if new_qty <= 1e-9 else row["status"]
    conn.execute(
        "UPDATE holdings SET quantity=?, status=?, updated_at=? WHERE ticker=?",
        (max(new_qty, 0.0), status, ts, ticker),
    )
    if row["mode"] == "speculative" and new_qty <= 1e-9:
        close_speculative_risk_plan(conn, ticker)
    conn.commit()
    return True, f"Sold {sell_qty:g} {ticker} @ {price:g}. Remaining: {max(new_qty,0):g}."


# --- speculative risk plans -------------------------------------------------
def get_speculative_risk_plan(conn: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM speculative_risk_plans WHERE ticker=?", (ticker.upper(),)
    ).fetchone()


def open_speculative_risk_plans(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM speculative_risk_plans WHERE status='active' ORDER BY ticker"
    ).fetchall()


# --- public MEXC stock-futures universe -----------------------------------
def upsert_mexc_stock_futures(conn: sqlite3.Connection, rows: Iterable[dict[str, Any]]) -> None:
    """Persist MEXC contract metadata without treating MEXC as market data.

    An instrument absent from one response is not silently deactivated: MEXC
    can be briefly degraded.  Its own explicit ``active`` value is authoritative.
    """
    now = _now()
    for row in rows:
        conn.execute(
            """INSERT INTO mexc_stock_futures
               (symbol, ticker, underlying_ticker, quote_coin, active, contract_size,
                max_leverage, last_price, bid_price, ask_price, amount24, volume24,
                daily_change_pct, funding_rate, index_price, fair_price,
                market_timestamp, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
               ON CONFLICT(symbol) DO UPDATE SET
                 ticker=excluded.ticker,
                 underlying_ticker=excluded.underlying_ticker,
                 quote_coin=excluded.quote_coin,
                 active=excluded.active,
                 contract_size=excluded.contract_size,
                 max_leverage=excluded.max_leverage,
                 last_price=excluded.last_price,
                 bid_price=excluded.bid_price,
                 ask_price=excluded.ask_price,
                 amount24=excluded.amount24,
                 volume24=excluded.volume24,
                 daily_change_pct=excluded.daily_change_pct,
                 funding_rate=excluded.funding_rate,
                 index_price=excluded.index_price,
                 fair_price=excluded.fair_price,
                 market_timestamp=excluded.market_timestamp,
                 updated_at=excluded.updated_at""",
            (str(row["symbol"]).upper(), str(row["ticker"]).upper(),
             str(row["underlying_ticker"]).upper(), str(row["quote_coin"]).upper(),
             int(bool(row.get("active"))), row.get("contract_size"), row.get("max_leverage"),
             row.get("last_price"), row.get("bid_price"), row.get("ask_price"),
             row.get("amount24"), row.get("volume24"), row.get("daily_change_pct"),
             row.get("funding_rate"), row.get("index_price"), row.get("fair_price"),
             row.get("market_timestamp"), now),
        )
    conn.commit()


def active_mexc_stock_futures(conn: sqlite3.Connection, *, min_amount24: float = 0.0) -> list[dict[str, Any]]:
    """Return listed contracts only.

    ``min_amount24`` is retained for API compatibility but intentionally has
    no effect: MEXC turnover must never decide whether an instrument is
    analyzed or tradable in this advisory system.
    """
    rows = conn.execute(
        """SELECT * FROM mexc_stock_futures
           WHERE active=1
           ORDER BY underlying_ticker, quote_coin, symbol"""
    ).fetchall()
    return rows_to_dicts(rows)


def deactivate_mexc_stock_futures(conn: sqlite3.Connection, symbols: Iterable[str]) -> int:
    """Deactivate contracts excluded by the current instrument policy."""
    normalized = sorted({str(symbol).upper() for symbol in symbols if symbol})
    if not normalized:
        return 0
    placeholders = ",".join("?" for _ in normalized)
    cur = conn.execute(
        f"UPDATE mexc_stock_futures SET active=0, updated_at=? WHERE symbol IN ({placeholders})",
        (_now(), *normalized),
    )
    conn.commit()
    return cur.rowcount


def upsert_speculative_risk_plan(
    conn: sqlite3.Connection, payload: dict[str, Any], *, reset_progress: bool = False
) -> None:
    """Persist the deterministic stop/TP contract after a manual spec buy."""
    ts = _now()
    existing = get_speculative_risk_plan(conn, payload["ticker"])
    if existing is None:
        conn.execute(
            """INSERT INTO speculative_risk_plans
               (ticker, asset_type, entry_price, initial_stop_price, active_stop_price,
                tp1_price, tp2_price, trailing_stop_pct, highest_price, tp1_reached,
                opened_at, max_holding_until, status, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,0,?,?, 'active',?,?)""",
            (payload["ticker"].upper(), payload["asset_type"], payload["entry_price"],
             payload["initial_stop_price"], payload["active_stop_price"], payload["tp1_price"],
             payload["tp2_price"], payload["trailing_stop_pct"], payload["highest_price"],
             payload["opened_at"], payload["max_holding_until"], ts, ts),
        )
    else:
        keep_progress = not reset_progress
        conn.execute(
            """UPDATE speculative_risk_plans
               SET asset_type=?, entry_price=?, initial_stop_price=?, active_stop_price=?,
                   tp1_price=?, tp2_price=?, trailing_stop_pct=?, highest_price=?,
                   tp1_reached=?, opened_at=?, max_holding_until=?, status='active',
                   last_alert_event=NULL, last_alert_at=NULL, updated_at=?
               WHERE ticker=?""",
            (payload["asset_type"], payload["entry_price"], payload["initial_stop_price"],
             max(float(existing["active_stop_price"] or 0), payload["active_stop_price"]),
             payload["tp1_price"], payload["tp2_price"],
             payload["trailing_stop_pct"], max(float(existing["highest_price"] or 0), payload["highest_price"]),
             int(bool(existing["tp1_reached"])) if keep_progress else 0,
             payload["opened_at"], payload["max_holding_until"], ts, payload["ticker"].upper()),
        )
    conn.commit()


def update_speculative_risk_plan(conn: sqlite3.Connection, ticker: str, fields: dict[str, Any]) -> None:
    allowed = {"active_stop_price", "highest_price", "tp1_reached", "last_alert_event",
               "last_alert_at", "status"}
    values = {key: value for key, value in fields.items() if key in allowed}
    if not values:
        return
    values["updated_at"] = _now()
    clause = ", ".join(f"{key}=?" for key in values)
    conn.execute(
        f"UPDATE speculative_risk_plans SET {clause} WHERE ticker=?",
        [*values.values(), ticker.upper()],
    )
    conn.commit()


def close_speculative_risk_plan(conn: sqlite3.Connection, ticker: str) -> None:
    conn.execute(
        """UPDATE speculative_risk_plans SET status='closed', updated_at=?
           WHERE ticker=? AND status='active'""", (_now(), ticker.upper())
    )


def add_speculative_risk_event(
    conn: sqlite3.Connection, ticker: str, event_type: str, price: float | None,
    message: str, sent_to_telegram: bool,
) -> None:
    conn.execute(
        """INSERT INTO speculative_risk_events
           (created_at, ticker, event_type, price, message, sent_to_telegram)
           VALUES (?,?,?,?,?,?)""",
        (_now(), ticker.upper(), event_type, price, message, int(bool(sent_to_telegram))),
    )
    conn.commit()


def recent_speculative_risk_events(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM speculative_risk_events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def add_planned(
    conn: sqlite3.Connection, ticker: str, sector: str, note: str | None = None
) -> None:
    ticker = ticker.upper()
    ts = _now()
    row = get_holding(conn, ticker)
    if row is None:
        conn.execute(
            """INSERT INTO holdings (ticker, sector, mode, quantity, avg_price, status, thesis, created_at, updated_at)
               VALUES (?,?,?,0,0,'planned',?,?,?)""",
            (ticker, sector, "core", note, ts, ts),
        )
    else:
        conn.execute(
            "UPDATE holdings SET status='planned', sector=?, thesis=COALESCE(?, thesis), updated_at=? WHERE ticker=?",
            (sector, note, ts, ticker),
        )
    conn.commit()


# --- watchlist --------------------------------------------------------------
def add_watch(conn: sqlite3.Connection, ticker: str, sector: str, note: str | None = None) -> None:
    conn.execute(
        """INSERT INTO watchlist_items (ticker, sector, note, created_at)
           VALUES (?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET sector=excluded.sector, note=excluded.note""",
        (ticker.upper(), sector, note, _now()),
    )
    conn.commit()


def remove_watch(conn: sqlite3.Connection, ticker: str) -> bool:
    cur = conn.execute("DELETE FROM watchlist_items WHERE ticker=?", (ticker.upper(),))
    conn.commit()
    return cur.rowcount > 0


def get_watch_items(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM watchlist_items ORDER BY sector, ticker").fetchall()


def get_watch_item(conn: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM watchlist_items WHERE ticker = ?", (ticker.upper(),)
    ).fetchone()


# --- theses -----------------------------------------------------------------
def set_thesis(conn: sqlite3.Connection, ticker: str, thesis: str, sector: str | None = None) -> None:
    ts = _now()
    conn.execute(
        """INSERT INTO thesis_notes (ticker, sector, thesis, alive, created_at, updated_at)
           VALUES (?,?,?,1,?,?)""",
        (ticker.upper(), sector, thesis, ts, ts),
    )
    conn.execute("UPDATE holdings SET thesis=? WHERE ticker=?", (thesis, ticker.upper()))
    conn.commit()


def get_theses(conn: sqlite3.Connection, ticker: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM thesis_notes WHERE ticker=? ORDER BY updated_at DESC", (ticker.upper(),)
    ).fetchall()


# --- prices / reports / alerts ---------------------------------------------
def save_price_snapshot(conn: sqlite3.Connection, q: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO price_snapshots
           (ticker, price, high_52w, low_52w, rsi, ma20, ma50, ma200, drawdown_pct, forward_pe, beta, source, snapshot_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (q.get("ticker"), q.get("price"), q.get("high_52w"), q.get("low_52w"), q.get("rsi"),
         q.get("ma20"), q.get("ma50"), q.get("ma200"), q.get("drawdown_pct"),
         q.get("forward_pe"), q.get("beta"), q.get("source"), _now()),
    )
    conn.commit()


def save_daily_report(conn: sqlite3.Connection, report_date: str, payload_json: str) -> None:
    conn.execute(
        """INSERT INTO daily_reports (report_date, payload_json, created_at)
           VALUES (?,?,?)
           ON CONFLICT(report_date) DO UPDATE SET payload_json=excluded.payload_json""",
        (report_date, payload_json, _now()),
    )
    conn.commit()


def add_alert(
    conn: sqlite3.Connection,
    *,
    mode: str,
    ticker: str | None,
    sector: str | None,
    alert_type: str,
    message: str,
    score: float | None = None,
    sent_to_telegram: int = 0,
    fingerprint: str | None = None,
) -> int:
    """Upsert, not a plain insert (§16 feedback loop): if an alert with the
    same (mode, ticker, sector, alert_type, fingerprint) is already open
    ('pending') from TODAY, refresh it in place instead of adding a duplicate
    — otherwise every digest/analyze run would pile up a fresh identical row
    for the same recurring signal and none of them would ever get an outcome.
    Once a prior alert has been given an outcome (followed/ignored/
    result_win/result_loss) it's a resolved, historical decision, so a fresh
    occurrence of the same signal opens a new row rather than overwriting the
    decided one.

    `sector` is part of the key (not just COALESCE'd in) so a ticker relevant
    to two different sector contexts on the same day — e.g. TSM as an
    ai_semiconductors quality_dip vs an emerging_markets quality_dip — gets
    two distinct alerts instead of silently collapsing into one. `fingerprint`
    is an optional extra refinement for a caller that knows two alerts share
    every other field but represent genuinely different reasons (e.g. two
    independent breaches of the same limit rule) — pass a stable string per
    distinct reason; omit it (default None) for the common case."""
    today = _now()[:10]
    existing = conn.execute(
        "SELECT id FROM alerts WHERE mode=? AND alert_type=? AND ticker IS ? "
        "AND sector IS ? AND fingerprint IS ? AND outcome='pending' "
        "AND substr(created_at,1,10)=? ORDER BY id DESC LIMIT 1",
        (mode, alert_type, ticker, sector, fingerprint, today),
    ).fetchone()
    if existing is not None:
        conn.execute(
            """UPDATE alerts SET message=?, score=?, sent_to_telegram=?, created_at=?
               WHERE id=?""",
            (message, score, sent_to_telegram, _now(), existing["id"]),
        )
        conn.commit()
        return int(existing["id"])
    cur = conn.execute(
        """INSERT INTO alerts
           (mode, ticker, sector, alert_type, message, score, sent_to_telegram, outcome, fingerprint, created_at)
           VALUES (?,?,?,?,?,?,?, 'pending', ?, ?)""",
        (mode, ticker, sector, alert_type, message, score, sent_to_telegram, fingerprint, _now()),
    )
    conn.commit()
    return int(cur.lastrowid)


def cleanup_duplicate_pending_alerts(conn: sqlite3.Connection) -> int:
    """Idempotent maintenance: collapses historical duplicate PENDING alerts
    that predate the add_alert() upsert fix (same mode/ticker/sector/
    alert_type/fingerprint/day, all still 'pending' — i.e. never resolved
    into an INSERT-only era). Keeps the newest id as the live pending alert;
    the rest are marked 'ignored' with a note tagging them as superseded —
    never deleted, no user data lost. Safe to run repeatedly: once collapsed,
    a second run finds no group left with COUNT(*) > 1 and changes nothing.
    Returns the number of rows resolved this run."""
    groups = conn.execute(
        "SELECT mode, ticker, sector, alert_type, fingerprint, "
        "substr(created_at,1,10) AS day, MAX(id) AS keep_id "
        "FROM alerts WHERE outcome='pending' "
        "GROUP BY mode, ticker, sector, alert_type, fingerprint, day "
        "HAVING COUNT(*) > 1"
    ).fetchall()
    resolved = 0
    for g in groups:
        cur = conn.execute(
            "UPDATE alerts SET outcome='ignored', outcome_updated_at=?, "
            "message = message || ' [duplicate, superseded by #' || ? || ']' "
            "WHERE mode IS ? AND ticker IS ? AND sector IS ? AND alert_type IS ? "
            "AND fingerprint IS ? AND substr(created_at,1,10)=? "
            "AND outcome='pending' AND id != ?",
            (_now(), g["keep_id"], g["mode"], g["ticker"], g["sector"], g["alert_type"],
             g["fingerprint"], g["day"], g["keep_id"]),
        )
        resolved += cur.rowcount
    conn.commit()
    return resolved


def recent_alerts(conn: sqlite3.Connection, limit: int = 10) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def set_alert_outcome(conn: sqlite3.Connection, alert_id: int, outcome: str) -> bool:
    """Returns False (no exception) when `alert_id` doesn't exist, so callers
    (CLI/Telegram) can report "Alert #ID not found" instead of silently
    no-op'ing a typo'd id."""
    cur = conn.execute(
        "UPDATE alerts SET outcome=?, outcome_updated_at=? WHERE id=?",
        (outcome, _now(), alert_id),
    )
    conn.commit()
    return cur.rowcount > 0


# --- news / whale (Phase 2) -------------------------------------------------
def save_news_item(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    ticker = str(item.get("ticker") or "").upper()
    url = str(item.get("url") or "").strip()
    headline = str(item.get("headline") or "").strip()
    conn.execute(
        """INSERT OR IGNORE INTO news_items
           (ticker, sector, headline, url, source, source_tier, ingest_provider,
            freshness_status, age_minutes, relevance, sentiment, published_at, created_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ticker, item.get("sector"), headline, url,
         item.get("source"), item.get("source_tier"), item.get("ingest_provider"),
         item.get("freshness_status"), item.get("age_minutes"), item.get("relevance"),
         item.get("sentiment"), item.get("published_at"), _now()),
    )
    conn.commit()


def recent_news(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM news_items ORDER BY relevance DESC, id DESC LIMIT ?", (limit,)
    ).fetchall()


def save_whale_event(conn: sqlite3.Connection, ev: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO whale_events
           (ticker, event_type, actor, direction, detail, filed_at, created_at)
           VALUES (?,?,?,?,?,?,?)""",
        (ev.get("ticker"), ev.get("event_type"), ev.get("actor"), ev.get("direction"),
         ev.get("detail"), ev.get("filed_at"), _now()),
    )
    conn.commit()


def recent_whale_events(conn: sqlite3.Connection, limit: int = 30) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM whale_events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def save_smart_money_event(conn: sqlite3.Connection, event: dict[str, Any]) -> tuple[int, bool]:
    """Persist one SEC-derived ownership change exactly once."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO smart_money_events
           (created_at, ticker, source, actor, event_type, direction, shares,
            delta_shares, delta_pct, value_usd, filed_at, accession, detail, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), str(event.get("ticker", "")).upper(), event.get("source"),
         event.get("actor"), event.get("event_type"), event.get("direction"),
         event.get("shares"), event.get("delta_shares"), event.get("delta_pct"),
         event.get("value_usd"), event.get("filed_at"), event.get("accession"),
         event.get("detail"), event.get("fingerprint")),
    )
    row = conn.execute(
        "SELECT id FROM smart_money_events WHERE fingerprint=?",
        (event.get("fingerprint"),),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def recent_smart_money_events(conn: sqlite3.Connection, *, ticker: str | None = None,
                              limit: int = 50) -> list[sqlite3.Row]:
    if ticker:
        return conn.execute(
            "SELECT * FROM smart_money_events WHERE ticker=? ORDER BY id DESC LIMIT ?",
            (ticker.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM smart_money_events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def smart_money_since(conn: sqlite3.Connection, since_iso: str,
                      *, positive_only: bool = False) -> list[sqlite3.Row]:
    sql = "SELECT * FROM smart_money_events WHERE created_at>=?"
    params: list[Any] = [since_iso]
    if positive_only:
        sql += " AND direction IN ('new_position','increased','buy')"
    sql += " ORDER BY id DESC"
    return conn.execute(sql, params).fetchall()


# --- settings (live overrides of strategy.yaml seed values) ----------------
def get_setting(conn: sqlite3.Connection, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row["value"] if row is not None else default


def set_setting(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        """INSERT INTO settings (key, value, updated_at) VALUES (?,?,?)
           ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at""",
        (key, value, _now()),
    )
    conn.commit()


# --- social watch (Reddit) ---------------------------------------------------
def save_social_mentions(conn: sqlite3.Connection, ticker: str, source: str,
                         count: int, counted_date: str) -> None:
    conn.execute(
        """INSERT INTO social_mentions (ticker, source, mention_count, counted_date, created_at)
           VALUES (?,?,?,?,?)
           ON CONFLICT(ticker, source, counted_date)
           DO UPDATE SET mention_count=excluded.mention_count""",
        (ticker.upper(), source, count, counted_date, _now()),
    )
    conn.commit()


def social_mentions_history(conn: sqlite3.Connection, ticker: str, source: str,
                            before_date: str, limit: int = 14) -> list[int]:
    """Mention counts strictly BEFORE `before_date` (today's own count is
    never part of its own baseline)."""
    rows = conn.execute(
        "SELECT mention_count FROM social_mentions "
        "WHERE ticker = ? AND source = ? AND counted_date < ? "
        "ORDER BY counted_date DESC LIMIT ?",
        (ticker.upper(), source, before_date, limit),
    ).fetchall()
    return [r["mention_count"] for r in rows]


def save_narrative_snapshot(conn: sqlite3.Connection, item: dict[str, Any]) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO narrative_snapshots
           (observed_at, ticker, source, window_minutes, mention_count, source_count,
            positive_count, negative_count, baseline_per_hour, velocity_ratio,
            accelerating, payload_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (item["observed_at"], item["ticker"].upper(), item["source"],
         int(item["window_minutes"]), int(item.get("mention_count", 0)),
         int(item.get("source_count", 0)), int(item.get("positive_count", 0)),
         int(item.get("negative_count", 0)), float(item.get("baseline_per_hour", 0.0)),
         item.get("velocity_ratio"), int(bool(item.get("accelerating"))),
         item.get("payload_json"), item["fingerprint"]),
    )
    row = conn.execute(
        "SELECT id FROM narrative_snapshots WHERE fingerprint=?", (item["fingerprint"],)
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def recent_narrative_snapshots(conn: sqlite3.Connection, *, ticker: str | None = None,
                               limit: int = 50) -> list[sqlite3.Row]:
    if ticker:
        return conn.execute(
            "SELECT * FROM narrative_snapshots WHERE ticker=? ORDER BY id DESC LIMIT ?",
            (ticker.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM narrative_snapshots ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def save_options_activity_snapshot(conn: sqlite3.Connection,
                                   item: dict[str, Any]) -> tuple[int, bool]:
    import json
    fingerprint = str(item["fingerprint"])
    cur = conn.execute(
        """INSERT OR IGNORE INTO options_activity_snapshots
           (created_at, ticker, expiration, call_volume, put_volume,
            put_call_volume_ratio, call_open_interest, put_open_interest,
            put_call_oi_ratio, payload_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), item["ticker"].upper(), item.get("expiration"), item.get("call_volume"),
         item.get("put_volume"), item.get("put_call_volume_ratio"),
         item.get("call_open_interest"), item.get("put_open_interest"),
         item.get("put_call_oi_ratio"), json.dumps(item, ensure_ascii=False, default=str),
         fingerprint),
    )
    row = conn.execute(
        "SELECT id FROM options_activity_snapshots WHERE fingerprint=?", (fingerprint,)
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def save_calendar_event(conn: sqlite3.Connection,
                        item: dict[str, Any]) -> tuple[int, bool]:
    import json
    now = _now()
    existing = conn.execute(
        "SELECT id FROM corporate_calendar_events WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.execute(
        """INSERT INTO corporate_calendar_events
           (created_at, last_seen_at, ticker, event_type, event_date, event_time,
            source, confidence, payload_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             last_seen_at=excluded.last_seen_at,
             event_time=excluded.event_time,
             confidence=excluded.confidence,
             payload_json=excluded.payload_json""",
        (now, now, item["ticker"].upper(), item["event_type"], item["event_date"],
         item.get("event_time"), item["source"], item.get("confidence", "medium"),
         json.dumps(item.get("payload", item), ensure_ascii=False, default=str),
         item["fingerprint"]),
    )
    row = conn.execute(
        "SELECT id FROM corporate_calendar_events WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), existing is None


def upcoming_calendar_events(conn: sqlite3.Connection, ticker: str, start_date: str,
                             end_date: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM corporate_calendar_events
           WHERE ticker=? AND event_date BETWEEN ? AND ?
           ORDER BY event_date, event_type""",
        (ticker.upper(), start_date, end_date),
    ).fetchall()


def save_discovered_ticker(conn: sqlite3.Connection,
                           item: dict[str, Any]) -> tuple[int, bool]:
    import json
    now = item.get("observed_at") or _now()
    existing = conn.execute(
        "SELECT id FROM discovered_tickers WHERE fingerprint=?", (item["fingerprint"],)
    ).fetchone()
    conn.execute(
        """INSERT INTO discovered_tickers
           (discovered_at, last_seen_at, ticker, sector, source, price, change_pct,
            day_volume, avg_volume_3m, market_cap, discovery_score, eligible,
            reason, payload_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             last_seen_at=excluded.last_seen_at,
             price=excluded.price,
             change_pct=excluded.change_pct,
             day_volume=excluded.day_volume,
             avg_volume_3m=excluded.avg_volume_3m,
             market_cap=excluded.market_cap,
             discovery_score=excluded.discovery_score,
             eligible=excluded.eligible,
             reason=excluded.reason,
             payload_json=excluded.payload_json""",
        (now, now, item["ticker"].upper(), item["sector"], item["source"],
         item.get("price"), item.get("change_pct"), item.get("day_volume"),
         item.get("avg_volume_3m"), item.get("market_cap"), item.get("discovery_score"),
         int(bool(item.get("eligible"))), item.get("reason"),
         json.dumps(item.get("payload", item), ensure_ascii=False, default=str),
         item["fingerprint"]),
    )
    row = conn.execute(
        "SELECT id FROM discovered_tickers WHERE fingerprint=?", (item["fingerprint"],)
    ).fetchone()
    conn.commit()
    return int(row["id"]), existing is None


def recent_discovered_tickers(conn: sqlite3.Connection, *, hours: float = 36,
                              eligible_only: bool = True, limit: int = 100,
                              now: datetime | None = None) -> list[sqlite3.Row]:
    """Return fresh discoveries; ``now`` keeps backtests and tests deterministic."""
    since = ((now or datetime.now()) - timedelta(hours=hours)).isoformat(timespec="seconds")
    eligible_sql = "AND d.eligible=1" if eligible_only else ""
    return conn.execute(
        f"""SELECT d.* FROM discovered_tickers d
            JOIN (SELECT ticker, MAX(id) AS max_id FROM discovered_tickers
                  WHERE last_seen_at>=? GROUP BY ticker) latest ON latest.max_id=d.id
            WHERE d.last_seen_at>=? {eligible_sql}
            ORDER BY d.discovery_score DESC, d.last_seen_at DESC LIMIT ?""",
        (since, since, limit),
    ).fetchall()


def upsert_source_health(conn: sqlite3.Connection, *, source: str, status: str,
                         data_as_of: str | None = None, age_minutes: float | None = None,
                         error: str | None = None,
                         metadata: dict[str, Any] | None = None) -> None:
    import json
    conn.execute(
        """INSERT INTO source_health
           (source, checked_at, data_as_of, status, age_minutes, error, metadata_json)
           VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(source) DO UPDATE SET
             checked_at=excluded.checked_at,
             data_as_of=excluded.data_as_of,
             status=excluded.status,
             age_minutes=excluded.age_minutes,
             error=excluded.error,
             metadata_json=excluded.metadata_json""",
        (source, _now(), data_as_of, status, age_minutes, error,
         json.dumps(metadata or {}, ensure_ascii=False, default=str)),
    )
    conn.commit()


def source_health_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute("SELECT * FROM source_health ORDER BY source").fetchall()


def record_provider_usage(conn: sqlite3.Connection, *, provider: str,
                          operation: str, status: str, calls: int = 0,
                          items: int = 0, estimated_cost_usd: float = 0.0,
                          quota_remaining: float | None = None,
                          metadata: dict[str, Any] | None = None) -> int:
    """Persist safe, aggregate external-provider consumption telemetry."""
    cur = conn.execute(
        """INSERT INTO provider_usage_logs
           (created_at, provider, operation, status, calls, items,
            estimated_cost_usd, quota_remaining, metadata_json)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (_now(), str(provider), str(operation), str(status), max(int(calls), 0),
         max(int(items), 0), max(float(estimated_cost_usd), 0.0), quota_remaining,
         json.dumps(metadata or {}, ensure_ascii=False, default=str)),
    )
    conn.commit()
    return int(cur.lastrowid)


def provider_usage_summary(conn: sqlite3.Connection, since_iso: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT provider, operation, status, COUNT(*) AS samples,
                  SUM(calls) AS calls, SUM(items) AS items,
                  SUM(estimated_cost_usd) AS estimated_cost_usd,
                  MAX(created_at) AS last_seen_at
           FROM provider_usage_logs WHERE created_at>=?
           GROUP BY provider, operation, status
           ORDER BY estimated_cost_usd DESC, calls DESC, provider""",
        (since_iso,),
    ).fetchall()


def save_company_facts_snapshot(conn: sqlite3.Connection,
                                item: dict[str, Any]) -> tuple[int, bool]:
    import json
    existing = conn.execute(
        "SELECT id FROM company_facts_snapshots WHERE fingerprint=?", (item["fingerprint"],)
    ).fetchone()
    conn.execute(
        """INSERT INTO company_facts_snapshots
           (created_at, ticker, cik, filed_at, period_start, period_end, period_kind, fiscal_year, fiscal_period,
            revenue, net_income, operating_cash_flow, capex, free_cash_flow, cash,
            debt, shares_outstanding, stockholders_equity, source, payload_json,
            fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             created_at=CASE WHEN company_facts_snapshots.created_at > excluded.created_at
                             THEN excluded.created_at ELSE company_facts_snapshots.created_at END,
             filed_at=excluded.filed_at,
             period_start=excluded.period_start,
             period_end=excluded.period_end,
             period_kind=excluded.period_kind,
             fiscal_year=excluded.fiscal_year,
             fiscal_period=excluded.fiscal_period,
             revenue=excluded.revenue,
             net_income=excluded.net_income,
             operating_cash_flow=excluded.operating_cash_flow,
             capex=excluded.capex,
             free_cash_flow=excluded.free_cash_flow,
             cash=excluded.cash,
             debt=excluded.debt,
             shares_outstanding=excluded.shares_outstanding,
             stockholders_equity=excluded.stockholders_equity,
             source=excluded.source,
             payload_json=excluded.payload_json""",
        (_now_utc(), item["ticker"].upper(), item["cik"], item.get("filed_at"),
         item.get("period_start"), item.get("period_end"), item.get("period_kind"),
         item.get("fiscal_year"), item.get("fiscal_period"),
         item.get("revenue"), item.get("net_income"), item.get("operating_cash_flow"),
         item.get("capex"), item.get("free_cash_flow"), item.get("cash"),
         item.get("debt"), item.get("shares_outstanding"), item.get("stockholders_equity"),
         item.get("source", "SEC Company Facts"),
         json.dumps(item.get("payload", item), ensure_ascii=False, default=str),
         item["fingerprint"]),
    )
    row = conn.execute(
        "SELECT id FROM company_facts_snapshots WHERE fingerprint=?", (item["fingerprint"],)
    ).fetchone()
    conn.commit()
    return int(row["id"]), existing is None


def latest_company_facts(conn: sqlite3.Connection,
                         ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT * FROM company_facts_snapshots WHERE ticker=?
           ORDER BY COALESCE(filed_at, created_at) DESC, id DESC LIMIT 1""",
        (ticker.upper(),),
    ).fetchone()


# --- macro watch (Telegram) --------------------------------------------------
def save_macro_signal(conn: sqlite3.Connection, sig: dict[str, Any]) -> None:
    """Dedupes on `url` (t.me/<channel>/<msg_id>) — re-ingest is a no-op."""
    conn.execute(
        """INSERT INTO macro_signals
           (channel, headline, url, categories, severity, kill_switch_candidate, published_at, created_at)
           VALUES (?,?,?,?,?,?,?,?)
           ON CONFLICT(url) DO NOTHING""",
        (sig.get("channel"), sig.get("headline"), sig.get("url"),
         ",".join(sig.get("categories", [])), sig.get("severity", 0.0),
         int(bool(sig.get("kill_switch_candidate"))), sig.get("published_at"), _now()),
    )
    conn.commit()


def recent_macro_signals(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM macro_signals ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def macro_signals_since(conn: sqlite3.Connection, since_iso: str,
                        candidates_only: bool = False) -> list[sqlite3.Row]:
    q = "SELECT * FROM macro_signals WHERE created_at >= ?"
    params: list[Any] = [since_iso]
    if candidates_only:
        q += " AND kill_switch_candidate = 1"
    q += " ORDER BY severity DESC, id DESC"
    return conn.execute(q, params).fetchall()


def core_buy_total_since(conn: sqlite3.Connection, since_iso: str) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS total FROM transactions "
        "WHERE mode='core' AND action='buy' AND executed_at >= ?", (since_iso,)
    ).fetchone()
    return float(row["total"] or 0.0)


def core_sell_total_since(conn: sqlite3.Connection, since_iso: str) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS total FROM transactions "
        "WHERE mode='core' AND action='sell' AND executed_at >= ?", (since_iso,)
    ).fetchone()
    return float(row["total"] or 0.0)


def long_term_buy_total_since(conn: sqlite3.Connection, since_iso: str) -> float:
    """External stock-side additions for the CORE + OPPORTUNITY book only."""
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS total FROM transactions "
        "WHERE mode IN ('core', 'opportunity') AND action='buy' AND executed_at >= ?",
        (since_iso,),
    ).fetchone()
    return float(row["total"] or 0.0)


def long_term_sell_total_since(conn: sqlite3.Connection, since_iso: str) -> float:
    """Stock-side withdrawals for the CORE + OPPORTUNITY book only."""
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS total FROM transactions "
        "WHERE mode IN ('core', 'opportunity') AND action='sell' AND executed_at >= ?",
        (since_iso,),
    ).fetchone()
    return float(row["total"] or 0.0)


# --- cash / gold reserve (target_allocations.cash_gold_reserve, §5) --------
def record_cash(conn: sqlite3.Connection, action: str, amount: float,
                *, note: str | None = None, executed_at: str | None = None) -> None:
    if action not in ("deposit", "withdraw"):
        raise ValueError("action must be 'deposit' or 'withdraw'")
    if amount <= 0:
        raise ValueError("amount must be > 0")
    ts = _now()
    conn.execute(
        """INSERT INTO cash_ledger (action, amount, note, executed_at, created_at)
           VALUES (?,?,?,?,?)""",
        (action, amount, note, executed_at or ts, ts),
    )
    conn.commit()


def cash_balance(conn: sqlite3.Connection) -> float:
    row = conn.execute(
        "SELECT COALESCE(SUM(CASE WHEN action='deposit' THEN amount "
        "WHEN action='withdraw' THEN -amount ELSE 0 END), 0) AS bal FROM cash_ledger"
    ).fetchone()
    return float(row["bal"] or 0.0)


def cash_ledger_recent(conn: sqlite3.Connection, limit: int = 15) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM cash_ledger ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def cash_net_since(conn: sqlite3.Connection, since_iso: str) -> float:
    """Net deposits minus withdrawals since `since_iso` — the cash-side
    contribution to back out of a contribution-adjusted return (§20)."""
    row = conn.execute(
        "SELECT COALESCE(SUM(CASE WHEN action='deposit' THEN amount "
        "WHEN action='withdraw' THEN -amount ELSE 0 END), 0) AS net "
        "FROM cash_ledger WHERE executed_at >= ?", (since_iso,)
    ).fetchone()
    return float(row["net"] or 0.0)


# --- reports aggregation (Phase 3) ------------------------------------------
def daily_reports_recent(conn: sqlite3.Connection, limit: int = 40) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT report_date, payload_json FROM daily_reports "
        "ORDER BY report_date DESC LIMIT ?", (limit,)
    ).fetchall()


def alerts_since(conn: sqlite3.Connection, since_iso: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM alerts WHERE created_at >= ? ORDER BY id DESC", (since_iso,)
    ).fetchall()


def price_snapshots_for(conn: sqlite3.Connection, ticker: str,
                        since_iso: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT price, snapshot_at FROM price_snapshots "
        "WHERE ticker = ? AND snapshot_at >= ? ORDER BY snapshot_at ASC",
        (ticker.upper(), since_iso),
    ).fetchall()


def rows_to_dicts(rows: Iterable[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def buy_total_since(conn: sqlite3.Connection, mode: str, since_iso: str) -> float:
    """Generalized `core_buy_total_since` — spend tracking per mode (core /
    opportunity / speculative). NOTE: /bought only ever tags a transaction
    mode='core' or mode='speculative' (quantum_speculative sector) today, so
    mode='opportunity' will read $0 until something actually writes that tag
    — this is real, honest infrastructure, not a populated feature yet."""
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS total FROM transactions "
        "WHERE mode=? AND action='buy' AND executed_at >= ?", (mode, since_iso)
    ).fetchone()
    return float(row["total"] or 0.0)


# --- trade signals (services/trade_signals.py) -------------------------------
def _market_data_columns(sig: dict[str, Any]) -> tuple[str | None, float | None, int, str | None, str | None]:
    """Batch 17.9 — splits TradeSignal.as_dict()'s Module 16/17 fields into
    the 4 real columns analytics buckets/averages by, plus one JSON blob
    for everything else (full technical_score breakdown, structure/FVG/
    liquidity/order-block/intraday detail, live-quote source/timestamp/
    conflict) — same source_payload_json-style catch-all convention
    already used elsewhere in this table."""
    import json
    technical_score = sig.get("technical_score") or {}
    rest = {
        "market_structure_pattern": sig.get("market_structure_pattern"),
        "breakout_event": sig.get("breakout_event"),
        "fvg_nearest": sig.get("fvg_nearest"),
        "technical_score": technical_score or None,
        "liquidity_zones": sig.get("liquidity_zones"),
        "order_blocks": sig.get("order_blocks") or None,
        "intraday_timeframes": sig.get("intraday_timeframes") or None,
        "corporate_action_flag": sig.get("corporate_action_flag"),
        "data_source": sig.get("data_source"),
        "data_timestamp": sig.get("data_timestamp"),
        "data_age_seconds": sig.get("data_age_seconds"),
        "market_session": sig.get("market_session"),
        "data_conflict": sig.get("data_conflict"),
    }
    market_data_json = json.dumps(rest, ensure_ascii=False) if any(rest.values()) else None
    return (
        sig.get("multi_timeframe_alignment"),
        technical_score.get("total"),
        int(bool(sig.get("intraday_conflict"))),
        sig.get("data_freshness"),
        market_data_json,
    )


def save_trade_signal(conn: sqlite3.Connection, sig: dict[str, Any]) -> int:
    import json
    target_prices = sig.get("target_prices")
    alignment, tech_score_total, intraday_conflict, freshness, market_data_json = _market_data_columns(sig)
    cur = conn.execute(
        """INSERT INTO trade_signals
           (created_at, created_at_utc, ticker, mode, idea_key, sector, action, amount_usd, score, confidence, horizon,
            thesis, risks, tradingview_url, status, source_payload_json, sent_to_telegram,
            fingerprint, entry_price, stop_price, target_prices_json, market_regime, setup_type,
            multi_timeframe_alignment, technical_score_total, intraday_conflict,
            data_freshness, market_data_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'pending', ?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), _now_utc(), sig["ticker"], sig["mode"], sig.get("idea_key"), sig.get("sector"),
         sig.get("action", "buy"), sig["amount_usd"],
         sig.get("score"), sig.get("confidence"), sig.get("horizon"), sig.get("thesis"),
         sig.get("risks"), sig.get("tradingview_url"),
         sig.get("source_payload_json"), int(sig.get("sent_to_telegram", 0)),
         sig.get("fingerprint"), sig.get("entry_price"), sig.get("stop_price"),
         json.dumps(target_prices, ensure_ascii=False) if target_prices else None,
         sig.get("market_regime"), sig.get("setup_type"),
         alignment, tech_score_total, intraday_conflict, freshness, market_data_json),
    )
    conn.commit()
    return int(cur.lastrowid)


def pending_trade_signal(conn: sqlite3.Connection, ticker: str, mode: str, action: str,
                         since_iso: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM trade_signals WHERE ticker=? AND mode=? AND action=? "
        "AND status='pending' AND created_at >= ? ORDER BY id DESC LIMIT 1",
        (ticker.upper(), mode, action, since_iso),
    ).fetchone()


def pending_trade_idea(conn: sqlite3.Connection, idea_key: str, mode: str,
                       since_iso: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM trade_signals WHERE idea_key=? AND mode=? "
        "AND status='pending' AND created_at >= ? ORDER BY id DESC LIMIT 1",
        (idea_key, mode, since_iso),
    ).fetchone()


def expire_pending_trade_signals_before(conn: sqlite3.Connection, cutoff_iso: str) -> int:
    """Close stale pending proposals before opening a fresh dedupe window."""
    cur = conn.execute(
        """UPDATE trade_signals SET status='expired', status_updated_at=?
           WHERE status='pending' AND created_at<?""",
        (_now(), cutoff_iso),
    )
    conn.commit()
    return int(cur.rowcount)


def upsert_core_accumulation_queue(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    """Persist one idempotent, advisory-only queue row per target sector."""
    sector = str(item.get("sector") or "")
    if not sector:
        raise ValueError("core queue sector is required")
    existing = conn.execute(
        "SELECT ticker FROM core_accumulation_queue WHERE sector=?", (sector,)
    ).fetchone()
    displayed_queue = max(float(item.get("queued_tranche_usd") or 0), 0.0)
    queued = max(float(
        item["queued_amount_usd"] if item.get("queued_amount_usd") is not None
        else displayed_queue
    ), 0.0)
    requested_status = str(item.get("status") or "WAITING").upper()
    if requested_status not in {"WAITING", "READY", "COMPLETED", "CANCELLED"}:
        requested_status = "WAITING"
    if queued <= 0 and requested_status not in {"CANCELLED"}:
        requested_status = "COMPLETED"
    now = _now()
    conn.execute(
        """INSERT INTO core_accumulation_queue
           (sector, id, ticker, role, strategic_need_score, timing_score,
            timing_multiplier, planned_tranche_usd, recommended_now_usd,
            queued_tranche_usd, queued_amount_usd, required_remaining_usd, decision,
            status, trigger_conditions_json, last_timing_score, last_checked_at,
            source_recommendation_id, payload_json, created_at, updated_at)
           VALUES (?,COALESCE((SELECT id FROM core_accumulation_queue WHERE sector=?),
                    (SELECT COALESCE(MAX(id),0)+1 FROM core_accumulation_queue)),
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(sector) DO UPDATE SET
             ticker=excluded.ticker,
             role=excluded.role,
             strategic_need_score=excluded.strategic_need_score,
             timing_score=excluded.timing_score,
             timing_multiplier=excluded.timing_multiplier,
             planned_tranche_usd=excluded.planned_tranche_usd,
             recommended_now_usd=excluded.recommended_now_usd,
             queued_tranche_usd=excluded.queued_tranche_usd,
             queued_amount_usd=excluded.queued_amount_usd,
             required_remaining_usd=excluded.required_remaining_usd,
             decision=excluded.decision,
             status=excluded.status,
             trigger_conditions_json=excluded.trigger_conditions_json,
             last_timing_score=excluded.last_timing_score,
             last_checked_at=excluded.last_checked_at,
             source_recommendation_id=COALESCE(excluded.source_recommendation_id,
                                               source_recommendation_id),
             payload_json=excluded.payload_json,
             updated_at=excluded.updated_at""",
        (
            sector, sector, item.get("ticker"), item.get("asset_role") or item.get("role"),
            item.get("strategic_need_score"), item.get("current_entry_timing_score"),
            item.get("timing_multiplier"), item.get("planned_tranche_usd"),
            item.get("executed_tranche_usd"), displayed_queue, queued,
            item.get("required_remaining_usd"), item.get("decision"),
            requested_status,
            json.dumps(item.get("trigger_conditions") or {}, ensure_ascii=False),
            item.get("current_entry_timing_score"), item.get("last_checked_at"),
            item.get("source_recommendation_id"),
            json.dumps(item, ensure_ascii=False, default=str), now, now,
        ),
    )
    previous_ticker = (
        str(existing["ticker"]).upper()
        if existing is not None and existing["ticker"]
        and str(existing["ticker"]).upper() != str(item.get("ticker") or "").upper()
        else item.get("previous_preferred_ticker")
    )
    conn.execute(
        """UPDATE core_accumulation_queue
           SET capital_intent_usd=?, preferred_universe_json=?, intent_reason=?,
               intent_version=2, previous_preferred_ticker=COALESCE(?,previous_preferred_ticker)
           WHERE sector=?""",
        (
            max(float(item.get("capital_intent_usd")
                      if item.get("capital_intent_usd") is not None else queued), 0.0),
            json.dumps(item.get("preferred_universe") or [], ensure_ascii=False),
            item.get("intent_reason") or "sector underweight; preserve undeployed CORE capital",
            previous_ticker, sector,
        ),
    )
    conn.commit()


def upsert_core_thesis_status(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    status = str(item.get("status") or "UNKNOWN").upper()
    if status not in {"ALIVE", "WATCH", "DAMAGED", "BROKEN", "UNKNOWN"}:
        status = "UNKNOWN"
    now = _now()
    conn.execute(
        """INSERT INTO core_thesis_status
           (ticker,status,reason,assessed_at,source,freshness,material_events_json,
            agent_run_id,updated_at) VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET
             status=excluded.status, reason=excluded.reason,
             assessed_at=excluded.assessed_at, source=excluded.source,
             freshness=excluded.freshness,
             material_events_json=excluded.material_events_json,
             agent_run_id=excluded.agent_run_id, updated_at=excluded.updated_at""",
        (
            str(item.get("ticker") or "").upper(), status, item.get("reason"),
            item.get("assessed_at") or now, item.get("source") or "unknown",
            item.get("freshness") or "CURRENT",
            json.dumps(item.get("material_events") or [], ensure_ascii=False, default=str),
            item.get("agent_run_id"), now,
        ),
    )
    conn.commit()


def latest_core_thesis_status(conn: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM core_thesis_status WHERE ticker=? ORDER BY assessed_at DESC LIMIT 1",
        (ticker.upper(),),
    ).fetchone()


def get_core_accumulation_queue(
    conn: sqlite3.Connection, status: str | None = None
) -> list[sqlite3.Row]:
    if status:
        return conn.execute(
            "SELECT * FROM core_accumulation_queue WHERE status=? "
            "ORDER BY strategic_need_score DESC, sector", (status.upper(),)
        ).fetchall()
    return conn.execute(
        "SELECT * FROM core_accumulation_queue ORDER BY strategic_need_score DESC, sector"
    ).fetchall()


def save_core_recommendation(conn: sqlite3.Connection, item: dict[str, Any]) -> int:
    """Persist a recommendation, never a transaction."""
    cur = conn.execute(
        """INSERT INTO core_recommendations
           (created_at,ticker,sector,strategic_need,strategic_entry_quality,
            current_timing,diversification_impact,base_tranche_usd,
            recommended_amount_usd,queued_amount_usd,global_risk_multiplier,
            decision,status,details_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            _now(), str(item.get("ticker") or "").upper(), item.get("sector"),
            item.get("strategic_need_score"), item.get("strategic_entry_quality_score"),
            item.get("current_entry_timing_score"),
            (item.get("diversification") or {}).get("level"),
            item.get("planned_tranche_usd", 0), item.get("executed_tranche_usd", 0),
            item.get("queued_tranche_usd", 0), item.get("global_multiplier", 1),
            item.get("decision", "REVIEW"), item.get("recommendation_status", "RECOMMENDED"),
            json.dumps(item, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_core_recommendation(
    conn: sqlite3.Connection, ticker: str | None = None, *, active_only: bool = False,
) -> sqlite3.Row | None:
    where = " WHERE status='RECOMMENDED'" if active_only else ""
    if ticker:
        return conn.execute(
            f"SELECT * FROM core_recommendations WHERE ticker=?"
            f"{' AND status=\'RECOMMENDED\'' if active_only else ''} ORDER BY id DESC LIMIT 1",
            (ticker.upper(),),
        ).fetchone()
    return conn.execute(
        f"SELECT * FROM core_recommendations{where} ORDER BY id DESC LIMIT 1"
    ).fetchone()


def reject_core_recommendation(
    conn: sqlite3.Connection, ticker: str, *, cancel_queue: bool = False
) -> bool:
    row = conn.execute(
        """SELECT id,sector FROM core_recommendations
           WHERE ticker=? AND status='RECOMMENDED' ORDER BY id DESC LIMIT 1""",
        (ticker.upper(),),
    ).fetchone()
    if row is None:
        return False
    conn.execute(
        "UPDATE core_recommendations SET status='REJECTED' WHERE id=?", (row["id"],)
    )
    if cancel_queue:
        conn.execute(
            "UPDATE core_accumulation_queue SET status='CANCELLED', updated_at=? WHERE sector=?",
            (_now(), row["sector"]),
        )
    conn.commit()
    return True


def expire_core_recommendations_before(conn: sqlite3.Connection, cutoff_iso: str) -> int:
    cur = conn.execute(
        """UPDATE core_recommendations SET status='EXPIRED'
           WHERE status='RECOMMENDED' AND created_at<?""", (cutoff_iso,)
    )
    conn.commit()
    return int(cur.rowcount)


def update_core_queue_status(
    conn: sqlite3.Connection, sector: str, status: str, *,
    timing_score: float | None = None, checked_at: str | None = None,
    alerted_at: str | None = None, fingerprint: str | None = None,
) -> None:
    if status not in {"WAITING", "READY", "COMPLETED", "CANCELLED"}:
        raise ValueError("invalid core queue status")
    conn.execute(
        """UPDATE core_accumulation_queue
           SET status=?, last_timing_score=COALESCE(?,last_timing_score),
               last_checked_at=COALESCE(?,last_checked_at),
               last_alerted_at=COALESCE(?,last_alerted_at),
               last_ready_fingerprint=COALESCE(?,last_ready_fingerprint), updated_at=?
           WHERE sector=?""",
        (status, timing_score, checked_at, alerted_at, fingerprint, _now(), sector),
    )
    conn.commit()


def _reconcile_core_purchase(
    conn: sqlite3.Connection, *, ticker: str, sector: str | None,
    amount_usd: float, transaction_id: int, confirmed_at: str,
) -> None:
    """Consume deferred capital only after an explicit, recorded CORE buy."""
    recommendation = conn.execute(
        """SELECT * FROM core_recommendations
           WHERE ticker=? AND status='RECOMMENDED'
           ORDER BY id DESC LIMIT 1""", (ticker.upper(),)
    ).fetchone()
    recommendation_details: dict[str, Any] = {}
    if recommendation is not None:
        try:
            recommendation_details = json.loads(recommendation["details_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            recommendation_details = {}
    row = conn.execute(
        """SELECT * FROM core_accumulation_queue
           WHERE ticker=? OR (? IS NOT NULL AND sector=?)
           ORDER BY CASE WHEN ticker=? THEN 0 ELSE 1 END, updated_at DESC LIMIT 1""",
        (ticker.upper(), sector, sector, ticker.upper()),
    ).fetchone()
    if row is not None:
        old = float(row["queued_amount_usd"] or row["queued_tranche_usd"] or 0.0)
        actual = max(float(amount_usd), 0.0)
        from_existing_queue = float(
            recommendation_details.get("existing_queued_amount_usd") or 0.0
        ) > 0 or bool(recommendation_details.get("queue_trigger_reason"))
        if recommendation is None or from_existing_queue:
            remaining = round(max(old - actual, 0.0), 2)
        else:
            expected = max(float(recommendation["recommended_amount_usd"] or 0.0), 0.0)
            remaining = round(old + max(expected - actual, 0.0), 2)
        status = "COMPLETED" if remaining <= 0.004 else "WAITING"
        conn.execute(
            """UPDATE core_accumulation_queue
               SET queued_amount_usd=?, queued_tranche_usd=?, status=?,
                   recommended_now_usd=0, decision='CONFIRMED', updated_at=?
               WHERE sector=?""",
            (remaining, remaining, status, _now(), row["sector"]),
        )
    if recommendation is not None:
        conn.execute(
            """UPDATE core_recommendations
               SET status='CONFIRMED', transaction_id=?, confirmed_at=? WHERE id=?""",
            (transaction_id, confirmed_at, recommendation["id"]),
        )


def upsert_trade_signal(conn: sqlite3.Connection, sig: dict[str, Any],
                        since_iso: str, upgrade_score_delta: float) -> tuple[int, bool, bool]:
    """Dedupe within `since_iso` (typically now - dedupe_window_hours): a
    pending signal for the same (ticker, mode, action) is refreshed in place.
    Returns (signal_id, is_new, is_upgrade) — `is_new or is_upgrade` is
    whether the caller should actually push this to Telegram; a same-or-
    weaker refresh updates the row silently (no repeat spam)."""
    ticker = sig["ticker"].upper()
    idea_key = str(sig.get("idea_key") or f"{sig['mode']}:{ticker}").upper()
    existing = pending_trade_idea(conn, idea_key, sig["mode"], since_iso)
    if existing is None:
        # Compatibility with rows created before idea_key existed.
        existing = pending_trade_signal(conn, ticker, sig["mode"], sig.get("action", "buy"), since_iso)
    if existing is None:
        new_id = save_trade_signal(conn, {**sig, "ticker": ticker, "idea_key": idea_key})
        return new_id, True, False

    import json
    old_score = float(existing["score"] or 0.0)
    new_score = float(sig.get("score") or 0.0)
    old_action = str(existing["action"] or "").lower()
    new_action = str(sig.get("action", "buy")).lower()
    is_upgrade = (new_score - old_score) >= upgrade_score_delta or old_action != new_action
    target_prices = sig.get("target_prices")
    alignment, tech_score_total, intraday_conflict, freshness, market_data_json = _market_data_columns(sig)
    conn.execute(
        """UPDATE trade_signals SET action=?, idea_key=?, sector=COALESCE(?, sector), amount_usd=?, score=?, confidence=?, horizon=?,
           thesis=?, risks=?, tradingview_url=?, source_payload_json=?, status_updated_at=?,
           fingerprint=?, entry_price=?, stop_price=?, target_prices_json=?,
           market_regime=?, setup_type=?, multi_timeframe_alignment=?,
           technical_score_total=?, intraday_conflict=?, data_freshness=?,
           market_data_json=? WHERE id=?""",
        (new_action, idea_key, sig.get("sector"), sig["amount_usd"], sig.get("score"),
         sig.get("confidence"), sig.get("horizon"),
         sig.get("thesis"), sig.get("risks"), sig.get("tradingview_url"),
          sig.get("source_payload_json"), _now_utc(), sig.get("fingerprint"),
         sig.get("entry_price"), sig.get("stop_price"),
         json.dumps(target_prices, ensure_ascii=False) if target_prices else None,
         sig.get("market_regime"), sig.get("setup_type"),
         alignment, tech_score_total, intraday_conflict, freshness, market_data_json,
         existing["id"]),
    )
    conn.commit()
    return int(existing["id"]), False, is_upgrade


# --- portfolio intelligence layer -------------------------------------------
def upsert_armed_watch(conn: sqlite3.Connection, item: dict[str, Any]) -> tuple[int, bool]:
    """Create or refresh one active conditional-entry watch.

    A matching WATCHING row is updated in place, preserving its identity so
    repeated routine runs cannot create duplicate monitors or alerts.
    """
    import json

    ticker = str(item["ticker"]).upper()
    mode = str(item["mode"]).lower()
    setup_type = str(item.get("setup_type") or "conditional_entry")
    validation = (item.get("conditions") or {}).get("validation") or {}
    manual_directional_plan = bool(validation.get("manual_directional_plan"))
    swing_research_plan = str(validation.get("spec_style") or "").upper() == "SWING"
    rearm_reviewed_post_event_plan = bool(
        manual_directional_plan
        and validation.get("post_event_reviewed")
        and validation.get("post_event_event_date")
    )
    statuses = ["WATCHING"]
    if manual_directional_plan:
        # Manual plans are configuration-owned. Keep one lifecycle row even
        # when it is temporarily event-blocked or waiting for a rebuild.
        statuses.extend(["EVENT_BLOCKED", "LEVELS_STALE", "READY_FOR_RECALCULATION", "ACTIVE"])
    elif swing_research_plan:
        # A fresh daily Swing scan owns revalidation after an event or stale
        # state. Reuse the lifecycle row; never leave a blocked twin beside a
        # newly armed copy of the same setup.
        statuses.extend(["EVENT_BLOCKED", "LEVELS_STALE", "READY_FOR_RECALCULATION", "ACTIVE"])
    elif rearm_reviewed_post_event_plan:
        # A manual post-event rebuild may have been temporarily suspended by
        # an earlier lifecycle pass. Refresh its existing row rather than
        # creating a duplicate or reviving an ordinary signal-derived watch.
        statuses.append("READY_FOR_RECALCULATION")
    placeholders = ",".join("?" for _ in statuses)
    existing = conn.execute(
        f"""SELECT id, status FROM armed_watch
           WHERE ticker=? AND mode=? AND setup_type=? AND status IN ({placeholders})
           ORDER BY id DESC LIMIT 1""",
        (ticker, mode, setup_type, *statuses),
    ).fetchone()
    conditions = json.dumps(item.get("conditions") or {}, ensure_ascii=False)
    targets = json.dumps(item.get("targets") or [], ensure_ascii=False)
    if existing:
        rearm = (
            rearm_reviewed_post_event_plan
            and str(existing["status"]).upper() == "READY_FOR_RECALCULATION"
        ) or (
            swing_research_plan
            and str(existing["status"]).upper() in {
                "EVENT_BLOCKED", "LEVELS_STALE", "READY_FOR_RECALCULATION", "ACTIVE"
            }
        )
        status_sql = ", status='WATCHING', trigger_reason=NULL" if rearm else ""
        conn.execute(
            f"""UPDATE armed_watch
               SET expires_at=?, conditions_json=?, preferred_entry=?{status_sql},
                   confirmation_entry=?, stop_level=?, targets_json=?,
                   source_signal_id=COALESCE(?, source_signal_id)
               WHERE id=?""",
            (item["expires_at"], conditions, item.get("preferred_entry"),
             item.get("confirmation_entry"), item.get("stop_level"), targets,
             item.get("source_signal_id"), existing["id"]),
        )
        conn.commit()
        return int(existing["id"]), False
    if manual_directional_plan:
        # A manually reviewed thesis is configuration-owned, but a terminal
        # lifecycle is still terminal.  Without this guard every scheduled
        # seed recreates an identical watch after it triggers/cancels/expires.
        # Changing the reviewed levels creates a different fingerprint and is
        # therefore an explicit, auditable re-arm.
        plan_fingerprint = str(validation.get("manual_plan_fingerprint") or "")
        if plan_fingerprint:
            terminal_rows = conn.execute(
                """SELECT id, conditions_json FROM armed_watch
                   WHERE ticker=? AND mode=? AND setup_type=?
                     AND status IN ('TRIGGERED','CANCELLED','EXPIRED')
                   ORDER BY id DESC""",
                (ticker, mode, setup_type),
            ).fetchall()
            for terminal in terminal_rows:
                try:
                    prior_conditions = json.loads(terminal["conditions_json"] or "{}")
                except (TypeError, ValueError):
                    continue
                prior_validation = prior_conditions.get("validation") or {}
                if prior_validation.get("manual_plan_fingerprint") == plan_fingerprint:
                    return int(terminal["id"]), False
    cur = conn.execute(
        """INSERT INTO armed_watch
           (ticker, mode, setup_type, created_at, expires_at, status,
            conditions_json, preferred_entry, confirmation_entry, stop_level,
            targets_json, source_signal_id)
           VALUES (?,?,?,?,?,'WATCHING',?,?,?,?,?,?)""",
        (ticker, mode, setup_type, item.get("created_at") or _now_utc(),
         item["expires_at"], conditions, item.get("preferred_entry"),
         item.get("confirmation_entry"), item.get("stop_level"), targets,
         item.get("source_signal_id")),
    )
    conn.commit()
    return int(cur.lastrowid), True


def armed_watches(conn: sqlite3.Connection, *, status: str | list[str] | tuple[str, ...] | None = "WATCHING",
                  limit: int = 100) -> list[sqlite3.Row]:
    if isinstance(status, (list, tuple, set)):
        statuses = [str(item).upper() for item in status]
        if not statuses:
            return []
        placeholders = ",".join("?" for _ in statuses)
        return conn.execute(
            f"""SELECT * FROM armed_watch WHERE status IN ({placeholders})
               ORDER BY created_at ASC LIMIT ?""",
            [*statuses, limit],
        ).fetchall()
    if status:
        return conn.execute(
            """SELECT * FROM armed_watch WHERE status=?
               ORDER BY created_at ASC LIMIT ?""",
            (status.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM armed_watch ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def update_armed_watch_conditions(conn: sqlite3.Connection, watch_id: int, *,
                                  conditions: dict[str, Any], status: str | None = None,
                                  reason: str | None = None,
                                  checked_at: str | None = None) -> None:
    """Persist lifecycle diagnostics without treating them as a trigger."""
    now = checked_at or _now()
    if status:
        conn.execute(
            """UPDATE armed_watch
               SET conditions_json=?, status=?, trigger_reason=?, last_checked=?
               WHERE id=?""",
            (json.dumps(conditions, ensure_ascii=False), status.upper(), reason, now, watch_id),
        )
    else:
        conn.execute(
            "UPDATE armed_watch SET conditions_json=?, last_checked=? WHERE id=?",
            (json.dumps(conditions, ensure_ascii=False), now, watch_id),
        )
    conn.commit()


def armed_watch_by_id(conn: sqlite3.Connection, watch_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM armed_watch WHERE id=?", (watch_id,)).fetchone()


def update_armed_watch_check(conn: sqlite3.Connection, watch_id: int, *,
                             last_price: float | None, checked_at: str,
                             status: str | None = None,
                             trigger_reason: str | None = None) -> None:
    triggered_at = (
        _canonical_utc_timestamp(checked_at, field="armed watch trigger timestamp")
        if str(status or "").upper() == "TRIGGERED" else checked_at
    )
    if status:
        conn.execute(
            """UPDATE armed_watch
               SET last_checked=?, last_price=?, status=?, trigger_reason=?,
                   triggered_at=CASE WHEN ?='TRIGGERED' THEN ? ELSE triggered_at END
               WHERE id=?""",
            (triggered_at, last_price, status.upper(), trigger_reason,
             status.upper(), triggered_at, watch_id),
        )
    else:
        conn.execute(
            "UPDATE armed_watch SET last_checked=?, last_price=? WHERE id=?",
            (checked_at, last_price, watch_id),
        )
    conn.commit()


def trigger_armed_watch_with_plan(conn: sqlite3.Connection, watch_id: int, *,
                                  checked_at: str, reason: str,
                                  plan: dict[str, Any],
                                  conditions: dict[str, Any]) -> None:
    """Atomically persist the exact plan that produced ENTRY READY."""
    triggered_at = _canonical_utc_timestamp(
        checked_at, field="armed watch trigger timestamp"
    )
    conn.execute(
        """UPDATE armed_watch
           SET last_checked=?, last_price=?, status='TRIGGERED', trigger_reason=?,
               triggered_at=?, preferred_entry=?, stop_level=?, targets_json=?,
               conditions_json=?
           WHERE id=? AND status='WATCHING'""",
        (
            triggered_at, plan.get("entry"), reason, triggered_at, plan.get("entry"),
            plan.get("stop"), json.dumps(plan.get("targets") or [], ensure_ascii=False),
            json.dumps(conditions, ensure_ascii=False), watch_id,
        ),
    )
    conn.commit()


def expire_armed_watches(conn: sqlite3.Connection, now_iso: str, *,
                         ticker_prefix: str | None = None,
                         exclude_ticker_prefix: str | None = None) -> int:
    """Expire only one watch family when their clocks differ by market."""
    clauses = [
        "status IN ('WATCHING','EVENT_BLOCKED','LEVELS_STALE','READY_FOR_RECALCULATION','ACTIVE')",
        "expires_at<=?",
    ]
    params: list[Any] = [now_iso]
    if ticker_prefix:
        clauses.append("ticker LIKE ?")
        params.append(f"{ticker_prefix}%")
    if exclude_ticker_prefix:
        clauses.append("ticker NOT LIKE ?")
        params.append(f"{exclude_ticker_prefix}%")
    cur = conn.execute(
        f"""UPDATE armed_watch
            SET status='EXPIRED', last_checked=?,
                trigger_reason=CASE
                  WHEN trigger_reason IS NOT NULL THEN trigger_reason
                  WHEN UPPER(COALESCE(json_extract(
                       conditions_json, '$.validation.watch_stage'), ''))='WARM'
                    THEN 'RESEARCH_QUEUE_EXPIRED_BEFORE_REVIEW'
                  ELSE 'WATCH_HORIZON_EXPIRED'
                END
            WHERE {' AND '.join(clauses)}""",
        [now_iso, *params],
    )
    conn.commit()
    return int(cur.rowcount)


def cancel_armed_watch(conn: sqlite3.Connection, watch_id: int) -> bool:
    cur = conn.execute(
        """UPDATE armed_watch SET status='CANCELLED', last_checked=?
           WHERE id=? AND status='WATCHING'""",
        (_now(), watch_id),
    )
    conn.commit()
    return cur.rowcount > 0


def cancel_armed_watches_for_signal(conn: sqlite3.Connection, signal_id: int) -> int:
    """Close a superseded conditional monitor when its idea changes state."""
    cur = conn.execute(
        """UPDATE armed_watch SET status='CANCELLED', last_checked=?
           WHERE source_signal_id=? AND status='WATCHING'""",
        (_now(), int(signal_id)),
    )
    conn.commit()
    return int(cur.rowcount)


def cancel_inactive_source_armed_watches(conn: sqlite3.Connection) -> int:
    """Prevent an expired/superseded source signal from firing later."""
    cur = conn.execute(
        """UPDATE armed_watch SET status='CANCELLED', last_checked=?
           WHERE status='WATCHING' AND source_signal_id IS NOT NULL
             AND EXISTS (
               SELECT 1 FROM trade_signals s
               WHERE s.id=armed_watch.source_signal_id AND s.status!='pending'
             )""",
        (_now(),),
    )
    conn.commit()
    return int(cur.rowcount)


def upsert_mexc_spec_qualified_queue(conn: sqlite3.Connection, item: dict[str, Any]) -> tuple[int, bool]:
    """Create or refresh one queued-but-capacity-blocked speculative idea.

    A matching QUEUED row is updated in place (same reason/evidence may
    legitimately change run to run), preserving its identity so repeated
    scans never duplicate the same idea."""
    ticker = str(item["ticker"]).upper()
    mode = str(item.get("mode") or "speculative").lower()
    setup_type = str(item.get("setup_type") or "mexc_spec")
    existing = conn.execute(
        """SELECT id FROM mexc_spec_qualified_queue
           WHERE ticker=? AND mode=? AND setup_type=? AND status='QUEUED'
           ORDER BY id DESC LIMIT 1""",
        (ticker, mode, setup_type),
    ).fetchone()
    now = item.get("updated_at") or _now()
    occupying_tickers = json.dumps(item.get("occupying_tickers") or [], ensure_ascii=False)
    evidence_refs = json.dumps(item.get("evidence_refs") or [], ensure_ascii=False)
    payload = json.dumps(item.get("payload"), ensure_ascii=False, default=str) if item.get("payload") else None
    if existing:
        conn.execute(
            """UPDATE mexc_spec_qualified_queue
               SET updated_at=?, expires_at=?, reason=?, occupying_watch_id=?,
                   occupying_tickers_json=?, catalyst_summary=?, evidence_refs_json=?,
                   payload_json=COALESCE(?, payload_json), last_checked_at=?
               WHERE id=?""",
            (now, item["expires_at"], item["reason"], item.get("occupying_watch_id"),
             occupying_tickers, item.get("catalyst_summary"), evidence_refs, payload,
             now, existing["id"]),
        )
        conn.commit()
        return int(existing["id"]), False
    cur = conn.execute(
        """INSERT INTO mexc_spec_qualified_queue
           (ticker, contract, underlying_ticker, mode, setup_type, sector, source_job,
            created_at, updated_at, expires_at, status, reason, occupying_watch_id,
            occupying_tickers_json, catalyst_summary, evidence_refs_json, payload_json,
            last_checked_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,'QUEUED',?,?,?,?,?,?,?)""",
        (ticker, item.get("contract"), item.get("underlying_ticker"), mode, setup_type,
         item.get("sector"), item["source_job"], item.get("created_at") or now, now,
         item["expires_at"], item["reason"], item.get("occupying_watch_id"),
         occupying_tickers, item.get("catalyst_summary"), evidence_refs, payload, now),
    )
    conn.commit()
    return int(cur.lastrowid), True


def mexc_spec_qualified_queue(conn: sqlite3.Connection, *,
                              status: str | None = "QUEUED",
                              limit: int = 200) -> list[sqlite3.Row]:
    if status:
        return conn.execute(
            """SELECT * FROM mexc_spec_qualified_queue WHERE status=?
               ORDER BY created_at ASC LIMIT ?""",
            (status.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM mexc_spec_qualified_queue ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def expire_mexc_spec_qualified_queue(conn: sqlite3.Connection, now_iso: str) -> int:
    cur = conn.execute(
        """UPDATE mexc_spec_qualified_queue SET status='EXPIRED', last_checked_at=?
           WHERE status='QUEUED' AND expires_at<=?""",
        (now_iso, now_iso),
    )
    conn.commit()
    return int(cur.rowcount)


def cancel_unreviewed_auto_spec_watches(
        conn: sqlite3.Connection,
        *,
        reason: str = "automatic speculative research was incomplete; retained internally for re-review",
) -> list[int]:
    """Retire legacy automatic *Momentum* WARM watches.

    Swing now owns a durable, explicitly non-activatable WARM lifecycle: a
    later reviewed Swing scan upgrades the same row in place. It must not be
    cancelled by the adjacent Momentum scheduler merely because research is
    still pending. Older Momentum WARM rows remain retired because that lane
    has no equivalent durable research/review lifecycle.
    """
    rows = conn.execute(
        """SELECT id, conditions_json FROM armed_watch
           WHERE mode='speculative' AND status='WATCHING'"""
    ).fetchall()
    cancelled: list[int] = []
    checked_at = _now()
    for row in rows:
        try:
            conditions = json.loads(row["conditions_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        validation = conditions.get("validation") or {}
        trace = validation.get("decision_trace") or conditions.get("decision_trace") or {}
        origin = str(
            validation.get("spec_origin") or conditions.get("origin") or ""
        ).upper()
        stage = str(validation.get("watch_stage") or "").upper()
        spec_style = str(validation.get("spec_style") or "").upper()
        pipeline = str(
            validation.get("agent_pipeline_status") or trace.get("agent_pipeline_status") or ""
        ).lower()
        event = validation.get("event_check") or conditions.get("event_check") or {}
        event_status = str(event.get("status") or "").upper()
        if not (
            origin.startswith("AUTO_")
            and stage == "WARM"
            and spec_style != "SWING"
            and (pipeline == "pending_warm_watch" or event_status == "PENDING_RESEARCH")
        ):
            continue
        conn.execute(
            """UPDATE armed_watch
               SET status='CANCELLED', last_checked=?, trigger_reason=?
               WHERE id=? AND status='WATCHING'""",
            (checked_at, reason, int(row["id"])),
        )
        cancelled.append(int(row["id"]))
    if cancelled:
        conn.commit()
    return cancelled


def resolve_mexc_spec_qualified_queue_entry(conn: sqlite3.Connection, entry_id: int,
                                            status: str) -> bool:
    """Mark one queued idea PROMOTED (became a real watch) or CANCELLED."""
    cur = conn.execute(
        """UPDATE mexc_spec_qualified_queue SET status=?, last_checked_at=?
           WHERE id=? AND status='QUEUED'""",
        (status.upper(), _now(), entry_id),
    )
    conn.commit()
    return cur.rowcount > 0


def archive_speculative_runtime_state(
        conn: sqlite3.Connection, *,
        reason: str = "Momentum and Swing archived by user; background runtime disabled",
) -> dict[str, int]:
    """Close every live Momentum/Swing work item while preserving history.

    Both archived strategies share ``mode='speculative'`` in legacy tables,
    so their live rows are retired together. Historical signals, reports,
    audits and replay snapshots are deliberately retained.
    """
    now = _now_utc()
    live_watch_statuses = (
        "WATCHING", "EVENT_BLOCKED", "LEVELS_STALE",
        "READY_FOR_RECALCULATION", "ACTIVE",
    )
    placeholders = ",".join("?" for _ in live_watch_statuses)
    watch_cur = conn.execute(
        f"""UPDATE armed_watch
               SET status='CANCELLED',last_checked=?,trigger_reason=?
             WHERE mode='speculative' AND status IN ({placeholders})
               AND UPPER(ticker) NOT LIKE 'CRYPTO:%'""",
        (now, reason, *live_watch_statuses),
    )
    signal_cur = conn.execute(
        """UPDATE trade_signals SET status='expired',status_updated_at=?
             WHERE mode='speculative' AND status='pending'""",
        (now,),
    )
    queue_cur = conn.execute(
        """UPDATE mexc_spec_qualified_queue
              SET status='CANCELLED',last_checked_at=?
            WHERE status='QUEUED'""",
        (now,),
    )
    cases_cur = conn.execute(
        """UPDATE quality_evaluation_cases
              SET status='ARCHIVED',processed_at=?,updated_at=?
            WHERE mode IN ('MOMENTUM','SWING') AND status='PENDING'""",
        (now, now),
    )
    alerts_cur = conn.execute(
        """UPDATE quality_integrity_alerts SET status='ARCHIVED'
            WHERE mode IN ('MOMENTUM','SWING') AND status='OPEN'"""
    )
    risk_cur = conn.execute(
        """UPDATE speculative_risk_plans SET status='archived',updated_at=?
            WHERE LOWER(status)='active'""",
        (now,),
    )
    reservation_cur = conn.execute(
        """UPDATE llm_budget_reservations SET status='released',released_at=?
            WHERE status='active' AND (
                agent_name IN (
                    'speculative_catalyst_validator',
                    'speculative_position_monitor',
                    'speculative_post_mortem',
                    'momentum_quality_auditor',
                    'swing_quality_auditor'
                )
                OR LOWER(COALESCE(job_name,'')) LIKE 'mexc_spec_%'
                OR LOWER(COALESCE(job_name,'')) LIKE 'spec_swing_%'
                OR LOWER(COALESCE(job_name,'')) IN (
                    'mid_session',
                    'speculative_daily_scan',
                    'manual_speculative_research',
                    'speculative_position_monitor',
                    'speculative_risk_monitor',
                    'spec_consult_replay',
                    'spec_consult_replay_monitor',
                    'quality_momentum_auditor',
                    'quality_swing_auditor'
                )
            )""",
        (now,),
    )
    deferred_event_cur = conn.execute(
        """UPDATE event_trigger_runs
              SET status='ARCHIVED',finished_at=COALESCE(finished_at,?),
                  error=COALESCE(error,?)
            WHERE status IN (
                'running','deferred','run_limit','daily_limit','agent_unavailable'
            )
              AND LOWER(REPLACE(modes_json,' ','')) IN (
                  '["speculative"]','["momentum"]','["swing"]'
              )""",
        (now, reason),
    )
    lease_cur = conn.execute(
        """DELETE FROM routine_execution_leases
            WHERE LOWER(owner_job_name) LIKE 'mexc_spec_%'
               OR LOWER(owner_job_name) LIKE 'spec_swing_%'
               OR LOWER(owner_job_name) IN (
                   'mid_session','speculative_daily_scan',
                   'manual_speculative_research','speculative_position_monitor',
                   'speculative_risk_monitor','spec_consult_replay',
                   'spec_consult_replay_monitor','quality_momentum_auditor',
                   'quality_swing_auditor'
               )"""
    )
    conn.commit()
    return {
        "armed_watches_cancelled": int(watch_cur.rowcount),
        "pending_signals_expired": int(signal_cur.rowcount),
        "qualified_queue_cancelled": int(queue_cur.rowcount),
        "quality_cases_archived": int(cases_cur.rowcount),
        "integrity_alerts_archived": int(alerts_cur.rowcount),
        "risk_plans_archived": int(risk_cur.rowcount),
        "budget_reservations_released": int(reservation_cur.rowcount),
        "deferred_events_archived": int(deferred_event_cur.rowcount),
        "execution_leases_released": int(lease_cur.rowcount),
    }


def save_portfolio_snapshot(conn: sqlite3.Connection, snapshot: dict[str, Any]) -> int:
    import json

    conn.execute(
        """INSERT INTO portfolio_snapshots
           (created_at, date, portfolio_value, cash, positions, sector_weights,
            daily_change, monthly_change, drawdown)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(date) DO UPDATE SET
             created_at=excluded.created_at,
             portfolio_value=excluded.portfolio_value,
             cash=excluded.cash,
             positions=excluded.positions,
             sector_weights=excluded.sector_weights,
             daily_change=excluded.daily_change,
             monthly_change=excluded.monthly_change,
             drawdown=excluded.drawdown""",
        (snapshot.get("created_at") or _now(), snapshot["date"],
         snapshot.get("portfolio_value", 0.0), snapshot.get("cash", 0.0),
         json.dumps(snapshot.get("positions") or [], ensure_ascii=False),
         json.dumps(snapshot.get("sector_weights") or [], ensure_ascii=False),
         snapshot.get("daily_change"), snapshot.get("monthly_change"),
         snapshot.get("drawdown")),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM portfolio_snapshots WHERE date=?", (snapshot["date"],)
    ).fetchone()
    return int(row["id"])


def portfolio_snapshots(conn: sqlite3.Connection, limit: int = 40) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM portfolio_snapshots ORDER BY date DESC LIMIT ?", (limit,)
    ).fetchall()


def latest_portfolio_snapshot(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM portfolio_snapshots ORDER BY date DESC LIMIT 1"
    ).fetchone()


def add_portfolio_alert(conn: sqlite3.Connection, alert: dict[str, Any]) -> tuple[int, bool]:
    """Daily dedupe for Guardian/Armed Watch notifications."""
    today = str(alert.get("created_at") or _now())[:10]
    fingerprint = str(alert["fingerprint"])
    existing = conn.execute(
        """SELECT id FROM portfolio_alerts
           WHERE fingerprint=? AND status='OPEN' AND substr(created_at,1,10)=?
           ORDER BY id DESC LIMIT 1""",
        (fingerprint, today),
    ).fetchone()
    if existing:
        conn.execute(
            """UPDATE portfolio_alerts
               SET severity=?, title=?, message=?, action=?, source_id=COALESCE(?, source_id)
               WHERE id=?""",
            (alert["severity"], alert["title"], alert["message"], alert["action"],
             alert.get("source_id"), existing["id"]),
        )
        conn.commit()
        return int(existing["id"]), False
    cur = conn.execute(
        """INSERT INTO portfolio_alerts
           (created_at, category, ticker, sector, severity, title, message,
            action, fingerprint, source_id, status, sent_to_telegram)
           VALUES (?,?,?,?,?,?,?,?,?,?,'OPEN',0)""",
        (alert.get("created_at") or _now(), alert["category"],
         str(alert.get("ticker") or "").upper() or None, alert.get("sector"),
         alert["severity"], alert["title"], alert["message"], alert["action"],
         fingerprint, alert.get("source_id")),
    )
    conn.commit()
    return int(cur.lastrowid), True


def recent_portfolio_alerts(conn: sqlite3.Connection, limit: int = 20,
                            *, category: str | None = None) -> list[sqlite3.Row]:
    if category:
        return conn.execute(
            """SELECT * FROM portfolio_alerts WHERE category=?
               ORDER BY id DESC LIMIT ?""",
            (category, limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM portfolio_alerts ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def unsent_portfolio_alerts(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM portfolio_alerts
           WHERE sent_to_telegram=0 AND status='OPEN'
           ORDER BY id ASC LIMIT ?""",
        (limit,),
    ).fetchall()


def mark_portfolio_alert_sent(conn: sqlite3.Connection, alert_id: int) -> None:
    conn.execute(
        """UPDATE portfolio_alerts
           SET sent_to_telegram=1, sent_at=? WHERE id=?""",
        (_now(), alert_id),
    )
    conn.commit()


# --- global market risk ------------------------------------------------------
def save_global_market_risk_snapshot(conn: sqlite3.Connection,
                                     snapshot: dict[str, Any]) -> int:
    import json

    cur = conn.execute(
        """INSERT INTO global_market_risk_snapshots
           (created_at, report_type, global_score, structural_score,
            tactical_score, tactical_regime, blended_raw_regime, regime, raw_regime,
            previous_score, previous_regime, regime_changed, change_reasons_json,
            blocks_json, policy_json, portfolio_risk_json, data_quality_json,
            metrics_json, latency_ms, telegram_sent)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            snapshot.get("created_at") or _now(),
            snapshot.get("report_type", "manual"),
            float(snapshot.get("global_score") or 0.0),
            snapshot.get("structural_score"),
            snapshot.get("tactical_score"),
            snapshot.get("tactical_regime"),
            snapshot.get("blended_raw_regime"),
            snapshot.get("regime", "ELEVATED"),
            snapshot.get("raw_regime"),
            snapshot.get("previous_score"),
            snapshot.get("previous_regime"),
            int(bool(snapshot.get("regime_changed"))),
            json.dumps(snapshot.get("change_reasons") or [], ensure_ascii=False),
            json.dumps(snapshot.get("blocks") or {}, ensure_ascii=False),
            json.dumps(snapshot.get("policy") or {}, ensure_ascii=False),
            json.dumps(snapshot.get("portfolio_risk") or {}, ensure_ascii=False),
            json.dumps(snapshot.get("data_quality") or {}, ensure_ascii=False),
            json.dumps(snapshot.get("metrics") or {}, ensure_ascii=False),
            snapshot.get("latency_ms"),
            int(bool(snapshot.get("telegram_sent"))),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_global_market_risk_snapshot(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM global_market_risk_snapshots ORDER BY id DESC LIMIT 1"
    ).fetchone()


def latest_global_market_risk_snapshot_as_of(
        conn: sqlite3.Connection, as_of: str) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT * FROM global_market_risk_snapshots
           WHERE created_at<=? ORDER BY created_at DESC,id DESC LIMIT 1""",
        (as_of,),
    ).fetchone()


def global_market_risk_snapshots(conn: sqlite3.Connection,
                                 limit: int = 30) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM global_market_risk_snapshots ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()


def mark_global_market_risk_snapshot_sent(conn: sqlite3.Connection,
                                          snapshot_id: int) -> None:
    conn.execute(
        "UPDATE global_market_risk_snapshots SET telegram_sent=1 WHERE id=?",
        (snapshot_id,),
    )
    conn.commit()


def save_global_market_risk_llm_review(
    conn: sqlite3.Connection, *, snapshot_id: int | None,
    agent_run_id: int | None, provider: str, model: str | None,
    verdict: str | None, confidence: float | None, output: dict[str, Any] | None,
    bundle_hash: str | None, latency_ms: float | None, status: str,
    error: str | None = None,
) -> int:
    import json

    cur = conn.execute(
        """INSERT INTO global_market_risk_llm_reviews
           (snapshot_id, agent_run_id, provider, model, verdict, confidence,
            output_json, bundle_hash, created_at, latency_ms, status, error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            snapshot_id, agent_run_id, provider, model, verdict, confidence,
            json.dumps(output, ensure_ascii=False) if output is not None else None,
            bundle_hash, _now(), latency_ms, status, error,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def global_market_risk_llm_review_for_hash(
    conn: sqlite3.Connection, bundle_hash: str, since_iso: str,
) -> sqlite3.Row | None:
    return conn.execute(
        """SELECT * FROM global_market_risk_llm_reviews
           WHERE bundle_hash=? AND created_at>=? AND status='ok'
           ORDER BY id DESC LIMIT 1""",
        (bundle_hash, since_iso),
    ).fetchone()


def global_market_risk_llm_calls_since(conn: sqlite3.Connection,
                                       since_iso: str) -> int:
    row = conn.execute(
        """SELECT COUNT(*) AS n FROM global_market_risk_llm_reviews
           WHERE created_at>=?
             AND status NOT IN ('budget_exceeded','missing_api_key','disabled',
                                'not_required','deduped','daily_limit')""",
        (since_iso,),
    ).fetchone()
    return int(row["n"] if row else 0)


def latest_global_market_risk_llm_review(
    conn: sqlite3.Connection,
) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM global_market_risk_llm_reviews ORDER BY id DESC LIMIT 1"
    ).fetchone()


def add_global_market_risk_alert(
    conn: sqlite3.Connection, *, snapshot_id: int | None, alert_type: str,
    severity: str, message: str, dedupe_key: str,
) -> tuple[int, bool]:
    existing = conn.execute(
        "SELECT id FROM global_market_risk_alerts WHERE dedupe_key=?",
        (dedupe_key,),
    ).fetchone()
    if existing:
        return int(existing["id"]), False
    cur = conn.execute(
        """INSERT INTO global_market_risk_alerts
           (snapshot_id, alert_type, severity, message, telegram_sent,
            created_at, dedupe_key)
           VALUES (?,?,?,?,0,?,?)""",
        (snapshot_id, alert_type, severity, message, _now(), dedupe_key),
    )
    conn.commit()
    return int(cur.lastrowid), True


def mark_global_market_risk_alert_sent(conn: sqlite3.Connection,
                                       alert_id: int) -> None:
    conn.execute(
        "UPDATE global_market_risk_alerts SET telegram_sent=1 WHERE id=?",
        (alert_id,),
    )
    conn.commit()


def set_investment_thesis(conn: sqlite3.Connection, ticker: str, thesis: str, *,
                          sector: str | None = None,
                          bull_case: list[str] | None = None,
                          invalidation_conditions: list[str] | None = None,
                          monitoring_keywords: list[str] | None = None) -> None:
    import json

    ts = _now()
    conn.execute(
        """INSERT INTO investment_thesis
           (ticker, sector, investment_thesis, bull_case_json,
            invalidation_conditions_json, monitoring_keywords_json,
            created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET
             sector=COALESCE(excluded.sector, investment_thesis.sector),
             investment_thesis=excluded.investment_thesis,
             bull_case_json=excluded.bull_case_json,
             invalidation_conditions_json=excluded.invalidation_conditions_json,
             monitoring_keywords_json=excluded.monitoring_keywords_json,
             updated_at=excluded.updated_at""",
        (ticker.upper(), sector, thesis,
         json.dumps(bull_case or [], ensure_ascii=False),
         json.dumps(invalidation_conditions or [], ensure_ascii=False),
         json.dumps(monitoring_keywords or [], ensure_ascii=False), ts, ts),
    )
    conn.commit()


def get_investment_thesis(conn: sqlite3.Connection, ticker: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM investment_thesis WHERE ticker=?", (ticker.upper(),)
    ).fetchone()


def backfill_investment_theses(conn: sqlite3.Connection) -> int:
    """Promote only real legacy holding thesis text; never invent missing theses."""
    rows = conn.execute(
        """SELECT ticker, sector, thesis FROM holdings
           WHERE quantity>0 AND COALESCE(TRIM(thesis),'')<>''
             AND NOT EXISTS (
               SELECT 1 FROM investment_thesis i WHERE i.ticker=holdings.ticker
             )"""
    ).fetchall()
    for row in rows:
        set_investment_thesis(
            conn, row["ticker"], row["thesis"], sector=row["sector"],
            bull_case=[], invalidation_conditions=[], monitoring_keywords=[],
        )
    return len(rows)


def save_portfolio_review_bundle(conn: sqlite3.Connection, *,
                                 period_start: str, period_end: str,
                                 payload_json: str) -> int:
    cur = conn.execute(
        """INSERT INTO portfolio_review_bundles
           (created_at, period_start, period_end, payload_json)
           VALUES (?,?,?,?)""",
        (_now(), period_start, period_end, payload_json),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_portfolio_review_bundle(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM portfolio_review_bundles ORDER BY id DESC LIMIT 1"
    ).fetchone()


def trade_signals_due_for_replay(conn: sqlite3.Connection, lookback_days: int = 25,
                                 *, now: datetime | None = None,
                                 exclude_modes: Iterable[str] | None = None,
                                 ) -> list[sqlite3.Row]:
    """Delivered signals (sent_to_telegram=1) with an entry_price to compare
    against, from the last `lookback_days` — bounds the scan; whether any
    offset is actually due yet is decided in services/trade_replay.py."""
    point = now or datetime.now(timezone.utc)
    if point.tzinfo is None:
        point = point.replace(tzinfo=timezone.utc)
    since_utc = (point.astimezone(timezone.utc) - timedelta(days=lookback_days)).isoformat(timespec="seconds")
    excluded = [str(mode).lower() for mode in (exclude_modes or [])]
    mode_clause = ""
    params: list[Any] = [since_utc]
    if excluded:
        mode_clause = f" AND LOWER(ts.mode) NOT IN ({','.join('?' for _ in excluded)})"
        params.extend(excluded)
    return conn.execute(
        f"""SELECT ts.*,aw.triggered_at AS armed_watch_triggered_at,
                  deliveries.first_sent_at AS delivery_sent_at_utc
           FROM trade_signals ts
           LEFT JOIN armed_watch aw ON aw.source_signal_id=ts.id AND aw.status='TRIGGERED'
           LEFT JOIN (
             SELECT signal_id,MIN(sent_at_utc) AS first_sent_at
             FROM trade_signal_deliveries WHERE delivery_status='SENT'
             GROUP BY signal_id
           ) deliveries ON deliveries.signal_id=ts.id
           WHERE ts.sent_to_telegram=1
             AND ts.created_at_utc IS NOT NULL AND ts.created_at_utc>=?
             AND ts.amount_usd>0 AND ts.entry_price IS NOT NULL
             AND ts.stop_price IS NOT NULL AND ts.target_prices_json IS NOT NULL
             AND ts.action IN ('buy','partial','send','armed_watch')
             AND (ts.action!='armed_watch' OR aw.triggered_at IS NOT NULL)
             {mode_clause}
           ORDER BY ts.created_at_utc ASC""",
        params,
    ).fetchall()


def replay_offsets_taken(conn: sqlite3.Connection, signal_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT offset_label FROM trade_replay_snapshots WHERE signal_id=?", (signal_id,)
    ).fetchall()
    return {row["offset_label"] for row in rows}


def latest_replay_snapshot(conn: sqlite3.Connection, signal_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM trade_replay_snapshots WHERE signal_id=? ORDER BY id DESC LIMIT 1",
        (signal_id,),
    ).fetchone()


def save_trade_replay_snapshot(conn: sqlite3.Connection, *, signal_id: int, ticker: str,
                               mode: str, offset_label: str, status: str = "ok",
                               price: float | None = None, price_change_pct: float | None = None,
                               mfe_pct: float | None = None, mae_pct: float | None = None,
                               stop_hit: bool = False, tp1_hit: bool = False,
                               tp2_hit: bool = False, observed_at_utc: str | None = None,
                               price_source: str | None = None,
                               reference_at_utc: str | None = None,
                               entry_state: str | None = None,
                               measurement_quality: str | None = None) -> int:
    cur = conn.execute(
        """INSERT OR IGNORE INTO trade_replay_snapshots
           (created_at, observed_at_utc, reference_at_utc, entry_state, measurement_quality,
            signal_id, ticker, mode, price_source, offset_label, price, price_change_pct,
            mfe_pct, mae_pct, stop_hit, tp1_hit, tp2_hit, status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), observed_at_utc or _now_utc(), reference_at_utc, entry_state, measurement_quality,
         signal_id, ticker.upper(), mode, price_source, offset_label, price, price_change_pct,
         mfe_pct, mae_pct, int(stop_hit), int(tp1_hit), int(tp2_hit), status),
    )
    conn.commit()
    return int(cur.lastrowid)


def replay_snapshots_for_signal(conn: sqlite3.Connection, signal_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM trade_replay_snapshots WHERE signal_id=?
           ORDER BY CASE offset_label WHEN '15m' THEN 1 WHEN '1h' THEN 2 WHEN '4h' THEN 3
                                      WHEN 'eod' THEN 4 WHEN '24h' THEN 5 WHEN '2d' THEN 6
                                      WHEN '5d' THEN 7 WHEN '7d' THEN 8
                                      WHEN '14d' THEN 9 WHEN '20d' THEN 10 ELSE 11 END""",
        (signal_id,),
    ).fetchall()


def set_trade_signal_model_outcome(conn: sqlite3.Connection, *, signal_id: int,
                                   outcome: str, reason: str,
                                   observed_at_utc: str,
                                   observed_price: float | None,
                                   measurement_quality: str,
                                   source: str = "trade_replay",
                                   payload: dict[str, Any] | None = None) -> bool:
    """Persist a machine-observed result without touching manual feedback."""
    import json
    valid = {"result_win", "result_loss", "expired", "unresolved"}
    if outcome not in valid:
        raise ValueError(f"invalid model trade signal outcome: {outcome}")
    watch = conn.execute(
        "SELECT id FROM armed_watch WHERE source_signal_id=? ORDER BY id DESC LIMIT 1",
        (signal_id,),
    ).fetchone()
    exists = conn.execute("SELECT 1 FROM trade_signals WHERE id=?", (signal_id,)).fetchone()
    if exists is None:
        return False
    conn.execute(
        """INSERT INTO trade_signal_model_outcomes
           (signal_id,watch_id,outcome,reason,observed_at_utc,observed_price,
            measurement_quality,source,payload_json,recorded_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(signal_id) DO UPDATE SET
             watch_id=excluded.watch_id, outcome=excluded.outcome,
             reason=excluded.reason, observed_at_utc=excluded.observed_at_utc,
             observed_price=excluded.observed_price,
             measurement_quality=excluded.measurement_quality,
             source=excluded.source, payload_json=excluded.payload_json,
             recorded_at=excluded.recorded_at""",
        (signal_id, int(watch["id"]) if watch else None, outcome, reason,
         observed_at_utc, observed_price, measurement_quality, source,
         json.dumps(payload or {}, ensure_ascii=False, sort_keys=True), _now()),
    )
    conn.commit()
    return True


def trade_signal_model_outcome(conn: sqlite3.Connection,
                               signal_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM trade_signal_model_outcomes WHERE signal_id=?", (signal_id,)
    ).fetchone()


def save_signal_quality_audit(conn: sqlite3.Connection, *, signal_id: int,
                              audit_version: str, mode: str,
                              classification: str, measurement_quality: str,
                              metrics: dict[str, Any] | None = None,
                              evidence: dict[str, Any] | None = None) -> int:
    """Persist one reproducible research audit without changing the signal."""
    import json
    cur = conn.execute(
        """INSERT INTO signal_quality_audits
           (signal_id,audit_version,audited_at,mode,classification,
            measurement_quality,metrics_json,evidence_json)
           VALUES (?,?,?,?,?,?,?,?)
           ON CONFLICT(signal_id,audit_version) DO UPDATE SET
             audited_at=excluded.audited_at, mode=excluded.mode,
             classification=excluded.classification,
             measurement_quality=excluded.measurement_quality,
             metrics_json=excluded.metrics_json, evidence_json=excluded.evidence_json""",
        (signal_id, audit_version, _now(), mode, classification,
         measurement_quality, json.dumps(metrics or {}, ensure_ascii=False, sort_keys=True),
         json.dumps(evidence or {}, ensure_ascii=False, sort_keys=True)),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def signal_quality_audits_since(conn: sqlite3.Connection, since_utc: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT a.*, s.ticker, s.created_at_utc, s.action, s.score
           FROM signal_quality_audits a
           JOIN trade_signals s ON s.id=a.signal_id
           WHERE s.created_at_utc>=?
           ORDER BY s.created_at_utc ASC, a.id ASC""",
        (since_utc,),
    ).fetchall()


def save_armed_watch_quality_audit(conn: sqlite3.Connection, *, watch_id: int,
                                   audit_version: str, classification: str,
                                   measurement_quality: str,
                                   metrics: dict[str, Any] | None = None,
                                   evidence: dict[str, Any] | None = None) -> int:
    """Persist a shadow outcome for a triggered Watch without inventing a fill."""
    import json
    cur = conn.execute(
        """INSERT INTO armed_watch_quality_audits
           (watch_id,audit_version,audited_at,classification,measurement_quality,
            metrics_json,evidence_json)
           VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(watch_id,audit_version) DO UPDATE SET
             audited_at=excluded.audited_at, classification=excluded.classification,
             measurement_quality=excluded.measurement_quality,
             metrics_json=excluded.metrics_json, evidence_json=excluded.evidence_json""",
        (watch_id, audit_version, _now(), classification, measurement_quality,
         json.dumps(metrics or {}, ensure_ascii=False, sort_keys=True),
         json.dumps(evidence or {}, ensure_ascii=False, sort_keys=True)),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def calibration_signal_outcomes_since(conn: sqlite3.Connection,
                                      since_iso: str) -> list[sqlite3.Row]:
    """One auditable terminal result per delivered signal.

    A manual win/loss takes precedence.  Otherwise only high-integrity model
    observations participate; unresolved/expired rows remain visible in the
    lifecycle ledger but are not silently converted into losses.
    """
    return conn.execute(
        """SELECT s.id, s.created_at, s.ticker, s.mode, s.score, s.confidence,
                  s.sent_to_telegram,
                  COALESCE(
                    CASE WHEN mo.outcome IN ('result_win','result_loss') THEN mo.outcome END,
                    CASE WHEN mm.outcome IN ('result_win','result_loss') THEN mm.outcome END
                  ) AS outcome,
                  CASE WHEN mo.outcome IN ('result_win','result_loss')
                       THEN 'MANUAL' ELSE mm.measurement_quality END AS measurement_quality,
                  COALESCE(mo.recorded_at, mm.recorded_at) AS recorded_at
           FROM trade_signals s
           LEFT JOIN trade_signal_outcomes mo ON mo.signal_id=s.id
           LEFT JOIN trade_signal_model_outcomes mm ON mm.signal_id=s.id
           WHERE s.sent_to_telegram=1
             AND COALESCE(mo.recorded_at, mm.recorded_at)>=?
             AND COALESCE(
                   CASE WHEN mo.outcome IN ('result_win','result_loss') THEN mo.outcome END,
                   CASE WHEN mm.outcome IN ('result_win','result_loss') THEN mm.outcome END
                 ) IS NOT NULL
           ORDER BY COALESCE(mo.recorded_at, mm.recorded_at) DESC""",
        (since_iso,),
    ).fetchall()


def save_spec_check_snapshot(conn: sqlite3.Connection, snapshot: dict[str, Any]) -> int:
    """Batch 19 — persists one trade_signals.spec_check() call. Called
    automatically from spec_check() itself whenever a `conn` is given
    (the real CLI/manual-chat path always passes one) — fail-open at the
    call site, not here: a DB write failure must never break the check
    the user is actually waiting on."""
    import json
    entry_tiers = snapshot.get("entry_tiers")
    data_conflict = snapshot.get("data_conflict")
    cur = conn.execute(
        """INSERT INTO spec_check_log
           (created_at, ticker, ok, error, price, data_source, data_freshness,
            data_age_seconds, market_session, data_conflict_json, intraday_conflict,
            setup_type, idea_quality_score, entry_quality_score, entry_tiers_json,
            chase_risk, precision_allowed, precision_denied_reason, latency_ms)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), snapshot["ticker"].upper(), int(bool(snapshot.get("ok"))), snapshot.get("error"),
         snapshot.get("price"), snapshot.get("data_source"), snapshot.get("data_freshness"),
         snapshot.get("data_age_seconds"), snapshot.get("market_session"),
         json.dumps(data_conflict, ensure_ascii=False) if data_conflict else None,
         int(bool(snapshot.get("intraday_conflict"))) if "intraday_conflict" in snapshot else None,
         snapshot.get("setup_type"), snapshot.get("idea_quality_score"),
         snapshot.get("entry_quality_score"),
         json.dumps(entry_tiers, ensure_ascii=False) if entry_tiers else None,
         snapshot.get("chase_risk"),
         int(bool(snapshot.get("precision_allowed"))) if "precision_allowed" in snapshot else None,
         snapshot.get("precision_denied_reason"), snapshot.get("latency_ms")),
    )
    conn.commit()
    return int(cur.lastrowid)


def recent_spec_check_snapshots(conn: sqlite3.Connection, ticker: str | None = None,
                                limit: int = 20) -> list[sqlite3.Row]:
    """Most recent spec_check_log rows, optionally filtered to one ticker —
    for comparing a past manual recommendation against what price did
    after it (see `python -m app.main spec-check-history`)."""
    if ticker:
        return conn.execute(
            "SELECT * FROM spec_check_log WHERE ticker=? ORDER BY id DESC LIMIT ?",
            (ticker.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM spec_check_log ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def save_spec_consult_snapshot(conn: sqlite3.Connection, result: dict[str, Any]) -> int:
    """Batch 23 — persists one spec_consult.consult() call. Called from
    consult() itself whenever a `conn` is given — fail-open at the call
    site (same convention as save_spec_check_snapshot): a DB write failure
    must never break the analysis the user is waiting on. Returns the new
    row's id, used as the result's consult_id."""
    import json
    entry_tiers = result.get("entry_tiers")
    target_prices = result.get("target_prices")
    data_conflict = result.get("data_conflict")
    cur = conn.execute(
        """INSERT INTO spec_consult_log
           (created_at, ticker, mode, ok, error, price, deterministic_decision,
            idea_quality_score, entry_quality_score, setup_type, entry_tiers_json,
            stop_price, target_prices_json, data_source, data_freshness,
            data_age_seconds, market_session, data_conflict_json,
            modules_run_json, modules_skipped_json, modules_failed_json,
            manual_llm_api_calls, latency_ms, full_bundle_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), result["ticker"].upper(), result.get("mode", "full"),
         int(bool(result.get("ok"))), result.get("error"), result.get("price"),
         result.get("deterministic_decision"), result.get("idea_quality_score"),
         result.get("entry_quality_score"), result.get("setup_type"),
         json.dumps(entry_tiers, ensure_ascii=False) if entry_tiers else None,
         result.get("stop_price"),
         json.dumps(target_prices, ensure_ascii=False) if target_prices else None,
         result.get("data_source"), result.get("data_freshness"),
         result.get("data_age_seconds"), result.get("market_session"),
         json.dumps(data_conflict, ensure_ascii=False) if data_conflict else None,
         json.dumps(result.get("modules_run") or [], ensure_ascii=False),
         json.dumps(result.get("modules_skipped") or [], ensure_ascii=False),
         json.dumps(result.get("modules_failed") or [], ensure_ascii=False),
         int(result.get("manual_llm_api_calls", 0) or 0), result.get("latency_ms"),
         json.dumps(result, ensure_ascii=False, default=str)),
    )
    conn.commit()
    return int(cur.lastrowid)


def recent_spec_consult_snapshots(conn: sqlite3.Connection, ticker: str | None = None,
                                  limit: int = 20) -> list[sqlite3.Row]:
    """Most recent spec_consult_log rows, optionally filtered to one ticker
    — for `python -m app.main spec-consult-history`."""
    if ticker:
        return conn.execute(
            "SELECT * FROM spec_consult_log WHERE ticker=? ORDER BY id DESC LIMIT ?",
            (ticker.upper(), limit),
        ).fetchall()
    return conn.execute(
        "SELECT * FROM spec_consult_log ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def spec_consult_calls_due_for_replay(conn: sqlite3.Connection, lookback_days: int = 8,
                                      *, now: datetime | None = None) -> list[sqlite3.Row]:
    """Successful (ok=1) spec_consult_log rows with a real price, from the
    last `lookback_days` — bounds the scan; whether any offset is actually
    due yet is decided in services/spec_consult_replay.py."""
    since = ((now or datetime.now()) - timedelta(days=lookback_days)).isoformat(timespec="seconds")
    return conn.execute(
        """SELECT * FROM spec_consult_log
           WHERE ok=1 AND price IS NOT NULL AND created_at>=?
           ORDER BY created_at ASC""",
        (since,),
    ).fetchall()


def spec_consult_replay_offsets_taken(conn: sqlite3.Connection, consult_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT offset_label FROM spec_consult_replay_snapshots WHERE consult_id=?", (consult_id,)
    ).fetchall()
    return {row["offset_label"] for row in rows}


def latest_spec_consult_replay_snapshot(conn: sqlite3.Connection, consult_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM spec_consult_replay_snapshots WHERE consult_id=? ORDER BY id DESC LIMIT 1",
        (consult_id,),
    ).fetchone()


def save_spec_consult_replay_snapshot(conn: sqlite3.Connection, *, consult_id: int, ticker: str,
                                      offset_label: str, status: str = "ok",
                                      price: float | None = None, price_change_pct: float | None = None,
                                      mfe_pct: float | None = None, mae_pct: float | None = None,
                                      stop_hit: bool = False, tp1_hit: bool = False,
                                      tp2_hit: bool = False, r_multiple: float | None = None) -> int:
    cur = conn.execute(
        """INSERT OR IGNORE INTO spec_consult_replay_snapshots
           (created_at, consult_id, ticker, offset_label, price, price_change_pct,
            mfe_pct, mae_pct, stop_hit, tp1_hit, tp2_hit, r_multiple, status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), consult_id, ticker.upper(), offset_label, price, price_change_pct,
         mfe_pct, mae_pct, int(stop_hit), int(tp1_hit), int(tp2_hit), r_multiple, status),
    )
    conn.commit()
    return int(cur.lastrowid)


def replay_snapshots_for_consult(conn: sqlite3.Connection, consult_id: int) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM spec_consult_replay_snapshots WHERE consult_id=?
           ORDER BY CASE offset_label WHEN '1h' THEN 1 WHEN '6h' THEN 2
                    WHEN '24h' THEN 3 WHEN '7d' THEN 4 ELSE 5 END""",
        (consult_id,),
    ).fetchall()


def latest_trade_signal_for_ticker(conn: sqlite3.Connection, ticker: str,
                                   mode: str | None = None) -> sqlite3.Row | None:
    if mode:
        return conn.execute(
            "SELECT * FROM trade_signals WHERE ticker=? AND mode=? ORDER BY id DESC LIMIT 1",
            (ticker.upper(), mode),
        ).fetchone()
    return conn.execute(
        "SELECT * FROM trade_signals WHERE ticker=? ORDER BY id DESC LIMIT 1", (ticker.upper(),)
    ).fetchone()


def win_rate_by_regime(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Regime Memory (v3.0) aggregation: win rate grouped by the market
    regime active when each signal was created (trade_signals.market_regime,
    see services/market_regime.py). Only counts signals with a graded
    result_win/result_loss outcome — sparse until enough real history
    accumulates, by design; never fabricates a rate from too little data."""
    rows = conn.execute(
        """SELECT ts.market_regime AS regime,
                  SUM(CASE WHEN o.outcome='result_win' THEN 1 ELSE 0 END) AS wins,
                  SUM(CASE WHEN o.outcome='result_loss' THEN 1 ELSE 0 END) AS losses
           FROM trade_signals ts
           JOIN trade_signal_outcomes o ON o.signal_id = ts.id
           WHERE ts.market_regime IS NOT NULL
             AND o.outcome IN ('result_win','result_loss')
           GROUP BY ts.market_regime
           ORDER BY (wins + losses) DESC"""
    ).fetchall()
    out = []
    for row in rows:
        wins, losses = int(row["wins"]), int(row["losses"])
        total = wins + losses
        out.append({
            "regime": row["regime"], "total": total, "wins": wins, "losses": losses,
            "win_rate_pct": round(wins / total * 100.0, 1) if total > 0 else None,
        })
    return out


def win_rate_by_setup_type(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Setup Classification Memory (v3.0) aggregation: win rate grouped by
    setup_classifier.classify()'s setup_type (Momentum Breakout/Pullback
    Continuation/Mean Reversion/Catalyst Trade/Event Driven), same shape
    and same graded-outcomes-only honesty as win_rate_by_regime."""
    rows = conn.execute(
        """SELECT ts.setup_type AS setup_type,
                  SUM(CASE WHEN o.outcome='result_win' THEN 1 ELSE 0 END) AS wins,
                  SUM(CASE WHEN o.outcome='result_loss' THEN 1 ELSE 0 END) AS losses
           FROM trade_signals ts
           JOIN trade_signal_outcomes o ON o.signal_id = ts.id
           WHERE ts.setup_type IS NOT NULL
             AND o.outcome IN ('result_win','result_loss')
           GROUP BY ts.setup_type
           ORDER BY (wins + losses) DESC"""
    ).fetchall()
    out = []
    for row in rows:
        wins, losses = int(row["wins"]), int(row["losses"])
        total = wins + losses
        out.append({
            "setup_type": row["setup_type"], "total": total, "wins": wins, "losses": losses,
            "win_rate_pct": round(wins / total * 100.0, 1) if total > 0 else None,
        })
    return out


def technical_score_performance(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Batch 17.9 aggregation: win rate + average MFE/MAE/R-multiple grouped
    by technical_score_total bucket (<40 / 40-60 / 60-80 / 80+) — lets you
    check whether Module 16's Technical Score actually predicts better
    outcomes, not just that it's computed. R-multiple = (latest replay
    snapshot price - entry_price) / (entry_price - stop_price); only
    signals with a graded win/loss outcome AND at least one replay
    snapshot contribute — sparse until real history accumulates, same
    honesty convention as win_rate_by_regime/win_rate_by_setup_type."""
    rows = conn.execute(
        """SELECT ts.technical_score_total AS score, ts.entry_price AS entry_price,
                  ts.stop_price AS stop_price, o.outcome AS outcome,
                  r.price AS replay_price, r.mfe_pct AS mfe_pct, r.mae_pct AS mae_pct
           FROM trade_signals ts
           JOIN trade_signal_outcomes o ON o.signal_id = ts.id
           LEFT JOIN (
               SELECT signal_id, price, mfe_pct, mae_pct,
                      ROW_NUMBER() OVER (PARTITION BY signal_id ORDER BY id DESC) AS rn
               FROM trade_replay_snapshots
           ) r ON r.signal_id = ts.id AND r.rn = 1
           WHERE ts.technical_score_total IS NOT NULL
             AND o.outcome IN ('result_win','result_loss')"""
    ).fetchall()

    def _bucket(score: float) -> str:
        if score < 40:
            return "<40"
        if score < 60:
            return "40-60"
        if score < 80:
            return "60-80"
        return "80+"

    buckets: dict[str, dict[str, Any]] = {}
    for row in rows:
        key = _bucket(float(row["score"]))
        b = buckets.setdefault(key, {"total": 0, "wins": 0, "losses": 0,
                                     "r_multiples": [], "mfe": [], "mae": []})
        b["total"] += 1
        b["wins" if row["outcome"] == "result_win" else "losses"] += 1
        entry, stop, replay = row["entry_price"], row["stop_price"], row["replay_price"]
        if entry is not None and stop is not None and replay is not None and entry != stop:
            b["r_multiples"].append((replay - entry) / (entry - stop))
        if row["mfe_pct"] is not None:
            b["mfe"].append(row["mfe_pct"])
        if row["mae_pct"] is not None:
            b["mae"].append(row["mae_pct"])

    def _avg(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 2) if values else None

    out = []
    for key in ("<40", "40-60", "60-80", "80+"):
        if key not in buckets:
            continue
        b = buckets[key]
        out.append({
            "bucket": key, "total": b["total"], "wins": b["wins"], "losses": b["losses"],
            "win_rate_pct": round(b["wins"] / b["total"] * 100.0, 1) if b["total"] else None,
            "avg_r_multiple": _avg(b["r_multiples"]),
            "avg_mfe_pct": _avg(b["mfe"]), "avg_mae_pct": _avg(b["mae"]),
        })
    return out


def average_agent_impact(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Strategy Analytics Dashboard (v3.0) aggregation: average score_impact
    per pipeline stage from decision_attribution (Decision Attribution
    Engine, Batch 3) — which stages actually move the needle, on average.
    Excludes rows with score_impact IS NULL (a stage that removed the
    candidate entirely has no 'after' score to diff)."""
    rows = conn.execute(
        """SELECT agent_name, COUNT(*) AS n, AVG(score_impact) AS avg_impact
           FROM decision_attribution
           WHERE score_impact IS NOT NULL
           GROUP BY agent_name
           ORDER BY ABS(AVG(score_impact)) DESC"""
    ).fetchall()
    return [{"agent_name": row["agent_name"], "count": int(row["n"]),
            "avg_impact": round(row["avg_impact"], 2)} for row in rows]


def recent_trade_signals(conn: sqlite3.Connection, limit: int = 10,
                         mode: str | None = None) -> list[sqlite3.Row]:
    q = "SELECT * FROM trade_signals"
    params: list[Any] = []
    if mode:
        q += " WHERE mode = ?"
        params.append(mode)
    q += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return conn.execute(q, params).fetchall()


def mark_trade_signal_sent(conn: sqlite3.Connection, signal_id: int) -> None:
    conn.execute("UPDATE trade_signals SET sent_to_telegram=1 WHERE id=?", (signal_id,))
    conn.commit()


def record_trade_signal_delivery(conn: sqlite3.Connection, *, signal_id: int,
                                 delivery_status: str, rendered_message: str | None,
                                 state_fingerprint: str | None,
                                 signal_snapshot: dict[str, Any] | None = None,
                                 error: str | None = None,
                                 provider_message_id: str | None = None,
                                 channel: str = "telegram") -> int:
    """Persist immutable delivery evidence independently of the mutable signal row."""
    message = str(rendered_message or "")
    message_hash = hashlib.sha256(message.encode("utf-8")).hexdigest() if message else None
    status = str(delivery_status or "UNKNOWN").upper()
    sent_at = _now_utc() if status == "SENT" else None
    snapshot = dict(signal_snapshot or {})
    source_payload = snapshot.get("source_payload") or {}
    if not source_payload and isinstance(snapshot.get("source_payload_json"), str):
        try:
            source_payload = json.loads(snapshot["source_payload_json"])
        except (TypeError, ValueError, json.JSONDecodeError):
            source_payload = {}
    contract = str((source_payload or {}).get("decision_contract_version")
                   or snapshot.get("decision_contract_version") or "")
    cur = conn.execute(
        """INSERT INTO trade_signal_deliveries
           (signal_id,created_at_utc,sent_at_utc,channel,delivery_status,rendered_message,
            message_hash,state_fingerprint,decision_contract_version,signal_snapshot_json,
            provider_message_id,error)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (int(signal_id), _now_utc(), sent_at, str(channel), status, message or None,
         message_hash, state_fingerprint, contract or None,
         json.dumps(snapshot, ensure_ascii=False, default=str), provider_message_id, error),
    )
    conn.commit()
    return int(cur.lastrowid)


def has_recent_material_delivery(conn: sqlite3.Connection, *, ticker: str, mode: str,
                                 state_fingerprint: str, since_utc: str) -> bool:
    row = conn.execute(
        """SELECT 1 FROM trade_signal_deliveries d
           JOIN trade_signals s ON s.id=d.signal_id
           WHERE s.ticker=? AND s.mode=? AND d.delivery_status='SENT'
             AND d.state_fingerprint=? AND d.sent_at_utc>=?
           ORDER BY d.id DESC LIMIT 1""",
        (ticker.upper(), str(mode), state_fingerprint, since_utc),
    ).fetchone()
    return row is not None


def recent_sent_delivery_snapshots(conn: sqlite3.Connection, *, ticker: str, mode: str,
                                   since_utc: str, limit: int = 10) -> list[str]:
    """Read immutable prior sends for notification-contract compatibility checks."""
    rows = conn.execute(
        """SELECT d.signal_snapshot_json FROM trade_signal_deliveries d
           JOIN trade_signals s ON s.id=d.signal_id
           WHERE s.ticker=? AND s.mode=? AND d.delivery_status='SENT'
             AND d.sent_at_utc>=? AND d.signal_snapshot_json IS NOT NULL
           ORDER BY d.id DESC LIMIT ?""",
        (ticker.upper(), str(mode), since_utc, max(int(limit), 1)),
    ).fetchall()
    return [str(row[0]) for row in rows]


def unsent_active_armed_watch_signals(
    conn: sqlite3.Connection, cutoff_iso: str, limit: int = 10,
) -> list[sqlite3.Row]:
    """Signals whose initial Telegram delivery failed but whose watch lives on.

    An ARMED WATCH is still useful after a transient Telegram failure, unlike a
    one-shot intraday buy. Limit this recovery path to active watches and a
    recent creation window so an old or cancelled plan can never be resurfaced.
    """
    return conn.execute(
        """SELECT ts.*
           FROM trade_signals ts
           JOIN armed_watch aw ON aw.source_signal_id=ts.id
           WHERE ts.status='pending'
             AND ts.sent_to_telegram=0
             AND ts.action='armed_watch'
             AND ts.created_at>=?
             AND aw.status='WATCHING'
             AND aw.expires_at>?
           ORDER BY ts.id ASC
           LIMIT ?""",
        (cutoff_iso, cutoff_iso, max(int(limit), 1)),
    ).fetchall()


def expire_precontract_pending_capital_signals(conn: sqlite3.Connection) -> int:
    """Close historic capital proposals that predate the current contract.

    The rows and any already-rendered Telegram messages remain intact for
    audit.  Only their *pending lifecycle* is closed, so an old process cannot
    later resurrect an unsupported capital plan through a watch/backfill path.
    """
    rows = conn.execute(
        """SELECT id,source_payload_json FROM trade_signals
           WHERE status='pending' AND COALESCE(amount_usd, 0) > 0"""
    ).fetchall()
    legacy_ids: list[int] = []
    for row in rows:
        try:
            payload = json.loads(row["source_payload_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            payload = {}
        if str(payload.get("decision_contract_version") or "") != "trade_signal_v2":
            legacy_ids.append(int(row["id"]))
    if not legacy_ids:
        return 0
    now = _now()
    placeholders = ",".join("?" for _ in legacy_ids)
    conn.execute(
        f"""UPDATE trade_signals SET status='expired',status_updated_at=?
            WHERE id IN ({placeholders})""",
        [now, *legacy_ids],
    )
    watch_rows = conn.execute(
        f"""SELECT id,conditions_json FROM armed_watch
            WHERE source_signal_id IN ({placeholders})
              AND status IN ('WATCHING','ACTIVE','TRIGGERED')""",
        legacy_ids,
    ).fetchall()
    for watch in watch_rows:
        try:
            conditions = json.loads(watch["conditions_json"] or "{}")
        except (TypeError, ValueError, json.JSONDecodeError):
            conditions = {}
        conditions["recalculation_required"] = True
        conditions["recalculation_contract"] = "armed_watch_activation_v3"
        conn.execute(
            """UPDATE armed_watch
               SET conditions_json=?,status='READY_FOR_RECALCULATION',last_checked=?,
                   trigger_reason='source signal lacks current decision/activation contract'
               WHERE id=?""",
            (json.dumps(conditions, ensure_ascii=False), now, int(watch["id"])),
        )
    conn.commit()
    return len(legacy_ids)


def set_trade_signal_status(conn: sqlite3.Connection, signal_id: int, status: str) -> bool:
    """Returns False when `signal_id` doesn't exist — mirrors set_alert_outcome."""
    cur = conn.execute(
        "UPDATE trade_signals SET status=?, status_updated_at=? WHERE id=?",
        (status, _now(), signal_id),
    )
    conn.commit()
    return cur.rowcount > 0


#: Human Feedback Loop (v3.0) — a small fixed vocabulary for WHY a
#: delivered signal was skipped, so patterns become countable instead of
#: living only in freeform notes. Optional: set_trade_signal_outcome still
#: accepts reason_code=None, matching this project's advisory-only
#: philosophy — the user is nudged, never required, to explain a skip.
SKIP_REASON_CODES = {
    "too_extended", "no_conviction", "bad_timing", "already_in_similar",
    "risk_too_high", "missed_window", "other",
}


def set_trade_signal_outcome(conn: sqlite3.Connection, signal_id: int, outcome: str,
                             note: str | None = None,
                             reason_code: str | None = None) -> bool:
    """Record manual feedback for a delivered signal without rewriting history."""
    valid = {"followed", "ignored", "result_win", "result_loss"}
    if outcome not in valid:
        raise ValueError(f"invalid trade signal outcome: {outcome}")
    if reason_code is not None and reason_code not in SKIP_REASON_CODES:
        raise ValueError(f"invalid skip reason_code: {reason_code}")
    exists = conn.execute("SELECT 1 FROM trade_signals WHERE id=?", (signal_id,)).fetchone()
    if exists is None:
        return False
    conn.execute(
        """INSERT INTO trade_signal_outcomes (signal_id, outcome, note, reason_code, recorded_at)
           VALUES (?,?,?,?,?)
           ON CONFLICT(signal_id) DO UPDATE SET
             outcome=excluded.outcome, note=excluded.note, reason_code=excluded.reason_code,
             recorded_at=excluded.recorded_at""",
        (signal_id, outcome, note, reason_code, _now()),
    )
    if outcome in {"followed", "ignored"}:
        conn.execute(
            "UPDATE trade_signals SET status=?, status_updated_at=? WHERE id=?",
            (outcome, _now(), signal_id),
        )
    conn.commit()
    return True


def trade_signal_outcomes_since(conn: sqlite3.Connection, since_iso: str) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT s.id, s.created_at, s.ticker, s.mode, s.score, s.confidence,
                  s.sent_to_telegram, o.outcome, o.note, o.reason_code, o.recorded_at
           FROM trade_signal_outcomes o
           JOIN trade_signals s ON s.id=o.signal_id
           WHERE o.recorded_at>=?
           ORDER BY o.recorded_at DESC""",
        (since_iso,),
    ).fetchall()


def delivered_trade_signal_feedback_since(conn: sqlite3.Connection,
                                          since_iso: str) -> list[sqlite3.Row]:
    """Delivered trade signals with their optional manual outcome.

    The older ``alerts`` table contains digest/reminder telemetry and must not
    be used as a performance sample for the newer three-lane trade-signal
    engine.  This view is the single report-facing contract: only messages
    that actually reached Telegram participate, and a missing outcome remains
    explicitly ungraded rather than becoming a loss by implication.
    """
    return conn.execute(
        """SELECT s.id, s.created_at, s.ticker, s.mode, s.status, s.score,
                  s.confidence, s.sent_to_telegram, o.outcome, o.note,
                  o.reason_code, o.recorded_at
           FROM trade_signals s
           LEFT JOIN trade_signal_outcomes o ON o.signal_id=s.id
           WHERE s.sent_to_telegram=1 AND s.created_at>=?
           ORDER BY s.created_at DESC, s.id DESC""",
        (since_iso,),
    ).fetchall()


def common_skip_reasons(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Human Feedback Loop (v3.0) aggregation: how often each reason_code
    was given for an 'ignored' outcome — surfaces repeating patterns in
    what the user actually declines, not just that they declined."""
    rows = conn.execute(
        """SELECT reason_code, COUNT(*) AS n FROM trade_signal_outcomes
           WHERE outcome='ignored' AND reason_code IS NOT NULL
           GROUP BY reason_code ORDER BY n DESC"""
    ).fetchall()
    return [{"reason_code": row["reason_code"], "count": int(row["n"])} for row in rows]


def save_signal_threshold_review(conn: sqlite3.Connection, lookback_days: int,
                                 payload_json: str) -> int:
    cur = conn.execute(
        "INSERT INTO signal_threshold_reviews (created_at, lookback_days, payload_json) VALUES (?,?,?)",
        (_now(), int(lookback_days), payload_json),
    )
    conn.commit()
    return int(cur.lastrowid)


def latest_signal_threshold_review(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM signal_threshold_reviews ORDER BY id DESC LIMIT 1"
    ).fetchone()


# --- routine job run history --------------------------------------------------
def save_speculative_shadow_candidate(conn: sqlite3.Connection, row: dict[str, Any]) -> int:
    """Upsert an audit-only near-miss; it never creates a live watch."""
    import json
    def optional_float(value: Any) -> float | None:
        try:
            return float(value) if value not in {None, ""} else None
        except (TypeError, ValueError):
            return None
    now = _now()
    fingerprint = str(row["fingerprint"])
    conn.execute(
        """INSERT INTO speculative_shadow_candidates
           (created_at, last_seen_at, run_id, job_name, ticker, underlying_ticker,
            setup_type, score, confidence, reason_code, reason, details_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             last_seen_at=excluded.last_seen_at, run_id=excluded.run_id,
             job_name=excluded.job_name, score=excluded.score,
             confidence=excluded.confidence, reason_code=excluded.reason_code,
             reason=excluded.reason, details_json=excluded.details_json""",
        (
            now, now, row.get("run_id"), row.get("job_name"),
            str(row.get("ticker") or "").upper(),
            str(row.get("underlying_ticker") or "").upper() or None,
            row.get("setup_type"), optional_float(row.get("score")),
            optional_float(row.get("confidence")), row.get("reason_code"),
            row.get("reason"), json.dumps(row.get("details") or {}, ensure_ascii=False, default=str),
            fingerprint,
        ),
    )
    conn.commit()
    saved = conn.execute(
        "SELECT id FROM speculative_shadow_candidates WHERE fingerprint=?", (fingerprint,)
    ).fetchone()
    return int(saved["id"])


def recent_speculative_shadow_candidates(conn: sqlite3.Connection, limit: int = 100) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM speculative_shadow_candidates ORDER BY last_seen_at DESC LIMIT ?",
        (max(int(limit), 1),),
    ).fetchall()


def start_routine_run(conn: sqlite3.Connection, job_name: str) -> int:
    reconcile_stale_routine_runs(conn)
    ts = _now()
    cur = conn.execute(
        "INSERT INTO routine_runs (job_name, started_at, status) VALUES (?,?,'running')",
        (job_name, ts),
    )
    conn.commit()
    return int(cur.lastrowid)


def acquire_routine_execution_lease(conn: sqlite3.Connection, run_id: int,
                                    job_name: str, *,
                                    stale_after_minutes: float = 120.0) -> dict[str, Any]:
    """Acquire the shared full-routine lease without blocking the scheduler.

    A live event/routine that arrives while another full refresh owns the
    lease is returned as ``deferred``.  Event-monitor callers preserve that
    state in their deferred queue and retry it within their own freshness
    window instead of manufacturing a partial analysis.
    """
    lease_name = "full_research_refresh"
    now = _now()
    cutoff = (datetime.now() - timedelta(
        minutes=max(float(stale_after_minutes), 1.0)
    )).isoformat(timespec="seconds")
    conn.execute(
        "DELETE FROM routine_execution_leases WHERE lease_name=? AND acquired_at<?",
        (lease_name, cutoff),
    )
    cur = conn.execute(
        """INSERT OR IGNORE INTO routine_execution_leases
           (lease_name, owner_run_id, owner_job_name, acquired_at)
           VALUES (?,?,?,?)""",
        (lease_name, int(run_id), str(job_name), now),
    )
    conn.commit()
    if cur.rowcount:
        return {"acquired": True, "lease_name": lease_name, "owner_run_id": int(run_id)}
    owner = conn.execute(
        "SELECT owner_run_id, owner_job_name, acquired_at FROM routine_execution_leases "
        "WHERE lease_name=?",
        (lease_name,),
    ).fetchone()
    owner_job = str(owner["owner_job_name"]) if owner else "another refresh"
    return {
        "acquired": False,
        "lease_name": lease_name,
        "owner_run_id": int(owner["owner_run_id"]) if owner else None,
        "owner_job_name": owner_job,
        "reason": f"full research refresh already running ({owner_job})",
    }


def release_routine_execution_lease(conn: sqlite3.Connection, run_id: int) -> None:
    conn.execute(
        "DELETE FROM routine_execution_leases WHERE lease_name='full_research_refresh' "
        "AND owner_run_id=?",
        (int(run_id),),
    )
    conn.commit()


def reconcile_routine_execution_leases(conn: sqlite3.Connection) -> int:
    """Release leases whose owner no longer has a live routine run.

    Scheduler startup first marks interrupted runs as errors, then calls this
    helper.  That makes a deliberate restart recover immediately instead of
    waiting for the defensive lease TTL after a process crash.
    """
    cur = conn.execute(
        """DELETE FROM routine_execution_leases
           WHERE owner_run_id NOT IN (
               SELECT id FROM routine_runs WHERE status='running'
           )"""
    )
    conn.commit()
    return int(cur.rowcount)


def reconcile_stale_routine_runs(conn: sqlite3.Connection,
                                 older_than_hours: float = 6.0) -> int:
    """Close orphaned `running` rows left by a crash or machine restart."""
    cutoff = (datetime.now() - timedelta(hours=max(older_than_hours, 0.0))).isoformat(
        timespec="seconds"
    )
    now = _now()
    cur = conn.execute(
        """UPDATE routine_runs
           SET status='error', finished_at=COALESCE(finished_at, ?),
               error=COALESCE(error, 'Recovered stale run after process interruption')
           WHERE status='running' AND started_at < ?""",
        (now, cutoff),
    )
    conn.commit()
    return int(cur.rowcount)


def finish_routine_run(conn: sqlite3.Connection, run_id: int, *, status: str,
                       candidates_count: int = 0, signals_generated_count: int = 0,
                       signals_sent_count: int = 0, ai_used: bool = False,
                       error: str | None = None, payload_json: str | None = None,
                       ai_provider: str | None = None, ai_status: str | None = None,
                       request_id: str | None = None, prompt_path: str | None = None,
                       response_path: str | None = None,
                       auto_applied_request_id: str | None = None,
                       auto_apply_status: str | None = None,
                       auto_apply_signals_sent: int = 0,
                       auto_apply_error: str | None = None,
                       llm_applied_at: str | None = None,
                       auto_apply_would_send_count: int = 0,
                       auto_apply_would_send_json: str | None = None) -> None:
    conn.execute(
        """UPDATE routine_runs SET finished_at=?, status=?, candidates_count=?,
           signals_generated_count=?, signals_sent_count=?, ai_used=?, error=?, payload_json=?,
           ai_provider=?, ai_status=?, request_id=?, prompt_path=?, response_path=?,
           auto_applied_request_id=?, auto_apply_status=?, auto_apply_signals_sent=?,
           auto_apply_error=?, llm_applied_at=?, auto_apply_would_send_count=?,
           auto_apply_would_send_json=?
           WHERE id=?""",
        (_now(), status, candidates_count, signals_generated_count, signals_sent_count,
         int(bool(ai_used)), error, payload_json,
         ai_provider, ai_status, request_id, prompt_path, response_path,
         auto_applied_request_id, auto_apply_status, int(auto_apply_signals_sent or 0),
         auto_apply_error, llm_applied_at, int(auto_apply_would_send_count or 0),
         auto_apply_would_send_json, run_id),
    )
    conn.commit()


def recent_routine_runs(conn: sqlite3.Connection, limit: int = 10,
                        job_name: str | None = None) -> list[sqlite3.Row]:
    q = "SELECT * FROM routine_runs"
    params: list[Any] = []
    if job_name:
        q += " WHERE job_name = ?"
        params.append(job_name)
    q += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return conn.execute(q, params).fetchall()


# --- hybrid news/market event monitor ---------------------------------------
def save_market_event(conn: sqlite3.Connection, event: dict[str, Any]) -> tuple[int, bool]:
    """Insert a deterministic event once. Returns `(id, is_new)`."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO market_events
           (created_at, occurred_at, event_kind, ticker, modes_json, event_type,
            severity, headline, url, source, payload_json, fingerprint,
            gate_status, trigger_reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (_now(), event.get("occurred_at"), event["event_kind"], event["ticker"].upper(),
         event["modes_json"], event["event_type"], event["severity"],
         event.get("headline"), event.get("url"), event.get("source"),
         event.get("payload_json"), event["fingerprint"], event["gate_status"],
         event.get("trigger_reason")),
    )
    is_new = cur.rowcount > 0
    row = conn.execute(
        "SELECT id FROM market_events WHERE fingerprint=?", (event["fingerprint"],)
    ).fetchone()
    conn.commit()
    return int(row["id"]), is_new


def recent_market_events(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM market_events ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def deferred_market_events(conn: sqlite3.Connection, since_iso: str,
                           limit: int = 10) -> list[sqlite3.Row]:
    """Eligible events that the bounded dispatcher has not yet reviewed.

    The newest trigger row is used as the state machine. This keeps a burst of
    simultaneous events from being silently discarded just because it exceeded
    one scheduler tick's review capacity. ``run_limit`` and ``daily_limit``
    are the pre-queue legacy states; accepting only recent rows lets a live
    deployment recover the current session without reviving old events.
    """
    return conn.execute(
        """SELECT e.* FROM market_events AS e
           JOIN event_trigger_runs AS r ON r.id = (
               SELECT r2.id FROM event_trigger_runs AS r2
               WHERE r2.event_id=e.id ORDER BY r2.id DESC LIMIT 1
           )
           WHERE e.gate_status='eligible' AND e.created_at>=?
             AND r.status IN ('deferred', 'run_limit', 'daily_limit', 'agent_unavailable')
           ORDER BY CASE e.severity WHEN 'critical' THEN 1 ELSE 0 END DESC, e.id ASC
           LIMIT ?""",
        (since_iso, max(int(limit), 1)),
    ).fetchall()


def recover_stale_event_trigger_runs(conn: sqlite3.Connection, before_iso: str) -> int:
    """Return orphaned event reviews to the bounded deferred queue.

    A host restart or externally interrupted worker must not leave the newest
    state of an otherwise-fresh market event as ``running`` forever. The
    dispatcher will fetch current data again before any later review.
    """
    cur = conn.execute(
        """UPDATE event_trigger_runs
           SET finished_at=?, status='deferred', error='stale_trigger_requeued',
               result_json=COALESCE(result_json, ?)
           WHERE status='running' AND started_at<=?""",
        (_now(), '{"analysis_mode":"deferred_agent_review",'
                 '"fallback_reason":"stale_trigger_requeued",'
                 '"telegram_sent":false}', before_iso),
    )
    conn.commit()
    return int(cur.rowcount or 0)


def market_events_for_ticker(conn: sqlite3.Connection, ticker: str, since_iso: str,
                             limit: int = 50, *, as_of: str | None = None
                             ) -> list[sqlite3.Row]:
    """Recent event-inbox records for a candidate, including suppressed risks.

    Negative SEC events are intentionally retained with gate_status=suppressed;
    they must remain visible to CORE eligibility rather than disappearing just
    because they did not wake a buy routine.
    """
    sql = "SELECT * FROM market_events WHERE ticker=? AND created_at>=?"
    params: list[Any] = [ticker.upper(), since_iso]
    if as_of:
        sql += " AND COALESCE(occurred_at,created_at)<=? AND created_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    return conn.execute(sql, params).fetchall()


def start_event_trigger_run(conn: sqlite3.Connection, *, event_id: int, ticker: str,
                            modes_json: str, rollout_stage: str,
                            status: str = "running", llm_requested: bool = False,
                            priority_class: str = "general") -> int:
    cur = conn.execute(
        """INSERT INTO event_trigger_runs
           (event_id, started_at, ticker, modes_json, rollout_stage, status,
            priority_class, llm_requested)
           VALUES (?,?,?,?,?,?,?,?)""",
        (event_id, _now(), ticker.upper(), modes_json, rollout_stage, status,
         str(priority_class or "general"), int(bool(llm_requested))),
    )
    conn.commit()
    return int(cur.lastrowid)


def finish_event_trigger_run(conn: sqlite3.Connection, trigger_id: int, *, status: str,
                             signals_count: int = 0, sent_count: int = 0,
                             error: str | None = None,
                             result_json: str | None = None) -> None:
    conn.execute(
        """UPDATE event_trigger_runs SET finished_at=?, status=?, signals_count=?,
           sent_count=?, error=?, result_json=? WHERE id=?""",
        (_now(), status, int(signals_count), int(sent_count), error, result_json, trigger_id),
    )
    conn.commit()


def recent_event_trigger_runs(conn: sqlite3.Connection,
                              limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM event_trigger_runs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()


def latest_event_trigger_for_ticker(conn: sqlite3.Connection, ticker: str,
                                    since_iso: str,
                                    priority_class: str | None = None) -> sqlite3.Row | None:
    sql = (
        "SELECT * FROM event_trigger_runs "
        "WHERE ticker=? AND started_at>=? "
        "AND status IN ('would_trigger','llm_dry_run','no_candidate','sent','evaluated',"
        "'rule_fallback','sent_rule_fallback')"
    )
    params: list[Any] = [ticker.upper(), since_iso]
    if priority_class:
        sql += " AND priority_class=?"
        params.append(priority_class)
    sql += " ORDER BY id DESC LIMIT 1"
    return conn.execute(sql, params).fetchone()


def event_llm_runs_since(conn: sqlite3.Connection, since_iso: str,
                         priority_class: str | None = None) -> int:
    sql = (
        "SELECT COUNT(*) AS n FROM event_trigger_runs "
        "WHERE llm_requested=1 AND started_at>=?"
    )
    params: list[Any] = [since_iso]
    if priority_class:
        sql += " AND priority_class=?"
        params.append(priority_class)
    row = conn.execute(sql, params).fetchone()
    return int(row["n"] or 0)


def upsert_overnight_event(conn: sqlite3.Connection,
                           item: dict[str, Any]) -> tuple[int, bool]:
    import json
    now = _now()
    ticker = str(item["ticker"]).upper()
    existing = conn.execute(
        """SELECT id FROM overnight_event_queue
           WHERE ticker=? AND event_type=? AND event_date=?""",
        (ticker, item["event_type"], item["event_date"]),
    ).fetchone()
    conn.execute(
        """INSERT INTO overnight_event_queue
           (created_at, updated_at, ticker, execution_ticker, event_type,
            event_date, event_time, source, source_event_id, status,
            priority_score, headline, sentiment, payload_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker, event_type, event_date) DO UPDATE SET
             updated_at=excluded.updated_at,
             execution_ticker=COALESCE(excluded.execution_ticker, execution_ticker),
             event_time=COALESCE(excluded.event_time, event_time),
             source=COALESCE(excluded.source, source),
             source_event_id=COALESCE(excluded.source_event_id, source_event_id),
             priority_score=MAX(priority_score, excluded.priority_score),
             headline=COALESCE(excluded.headline, headline),
             sentiment=COALESCE(excluded.sentiment, sentiment),
             payload_json=COALESCE(excluded.payload_json, payload_json)""",
        (
            now, now, ticker, item.get("execution_ticker"), item["event_type"],
            item["event_date"], item.get("event_time"), item.get("source"),
            item.get("source_event_id"), item.get("status", "scheduled"),
            float(item.get("priority_score") or 0), item.get("headline"),
            item.get("sentiment"),
            json.dumps(item.get("payload", {}), ensure_ascii=False, default=str),
        ),
    )
    row = conn.execute(
        """SELECT id FROM overnight_event_queue
           WHERE ticker=? AND event_type=? AND event_date=?""",
        (ticker, item["event_type"], item["event_date"]),
    ).fetchone()
    conn.commit()
    return int(row["id"]), existing is None


def update_overnight_event(conn: sqlite3.Connection, queue_id: int,
                           **values: Any) -> None:
    import json
    allowed = {
        "status", "priority_score", "headline", "sentiment", "gap_pct",
        "last_price", "previous_close", "quote_as_of", "quote_freshness",
        "action_state", "afterhours_alert_sent", "premarket_alert_sent",
        "opening_alert_sent", "execution_ticker",
    }
    parts = ["updated_at=?"]
    params: list[Any] = [_now()]
    for key, value in values.items():
        if key == "payload":
            parts.append("payload_json=?")
            params.append(json.dumps(value, ensure_ascii=False, default=str))
        elif key in allowed:
            parts.append(f"{key}=?")
            params.append(value)
    params.append(int(queue_id))
    conn.execute(
        f"UPDATE overnight_event_queue SET {', '.join(parts)} WHERE id=?",
        params,
    )
    conn.commit()


def overnight_events(conn: sqlite3.Connection, *, start_date: str,
                     end_date: str, statuses: Iterable[str] | None = None,
                     limit: int = 100) -> list[sqlite3.Row]:
    sql = (
        "SELECT * FROM overnight_event_queue "
        "WHERE event_date BETWEEN ? AND ?"
    )
    params: list[Any] = [start_date, end_date]
    status_values = [str(value) for value in (statuses or [])]
    if status_values:
        placeholders = ",".join("?" for _ in status_values)
        sql += f" AND status IN ({placeholders})"
        params.extend(status_values)
    sql += " ORDER BY priority_score DESC, event_date, ticker LIMIT ?"
    params.append(max(int(limit), 1))
    return conn.execute(sql, params).fetchall()


def save_overnight_update(conn: sqlite3.Connection,
                          item: dict[str, Any]) -> tuple[int, bool]:
    import json
    cur = conn.execute(
        """INSERT OR IGNORE INTO overnight_event_updates
           (created_at, queue_id, phase, status, price, previous_close, gap_pct,
            as_of, data_freshness, action_state, payload_json, fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            _now(), int(item["queue_id"]), item["phase"], item["status"],
            item.get("price"), item.get("previous_close"), item.get("gap_pct"),
            item.get("as_of"), item.get("data_freshness"),
            item.get("action_state"),
            json.dumps(item.get("payload", {}), ensure_ascii=False, default=str),
            item["fingerprint"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM overnight_event_updates WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def auto_applied_request_ids(conn: sqlite3.Connection, request_ids: list[str]) -> set[str]:
    """Which of `request_ids` were auto-applied for real (status='applied') —
    used by llm_file_handoff.list_requests()'s `applied` column as a fallback
    for `store_response_files: false`, where the response file itself no
    longer exists to prove it. dry_run_auto_apply rows are NOT included —
    a rehearsal isn't a real apply."""
    if not request_ids:
        return set()
    placeholders = ",".join("?" for _ in request_ids)
    rows = conn.execute(
        f"SELECT DISTINCT auto_applied_request_id FROM routine_runs "
        f"WHERE auto_apply_status='applied' AND auto_applied_request_id IN ({placeholders})",
        list(request_ids),
    ).fetchall()
    return {row["auto_applied_request_id"] for row in rows}


def save_opportunity_expectation_event(conn: sqlite3.Connection,
                                       event: dict[str, Any]) -> tuple[int, bool]:
    """Idempotently persist one material expectation-change event."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO opportunity_expectation_events
           (created_at,ticker,event_type,provider,institution,previous_value,
            new_value,pct_change,event_date,freshness,metadata_json,dedupe_key)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            _now_utc(), str(event.get("ticker") or "").upper(), event["event_type"],
            event.get("provider"), event.get("institution"),
            None if event.get("previous_value") is None else str(event.get("previous_value")),
            None if event.get("new_value") is None else str(event.get("new_value")),
            event.get("pct_change"), event.get("event_date"), event.get("freshness"),
            json.dumps(event.get("metadata") or {}, ensure_ascii=False, default=str),
            event["dedupe_key"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM opportunity_expectation_events WHERE dedupe_key=?",
        (event["dedupe_key"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def upsert_opportunity_revision_state(conn: sqlite3.Connection,
                                      state: dict[str, Any]) -> None:
    periods = (state.get("estimate_revisions") or {}).get("periods") or {}
    p7 = periods.get("7") or {}
    p30 = periods.get("30") or {}
    components = state.get("components") or {}
    conn.execute(
        """INSERT INTO opportunity_revision_state
           (ticker,eps_revision_7d,eps_revision_30d,revenue_revision_30d,
            target_revision_30d,rating_revision_score,expectation_score,
            price_divergence_score,state_json,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET
             eps_revision_7d=excluded.eps_revision_7d,
             eps_revision_30d=excluded.eps_revision_30d,
             revenue_revision_30d=excluded.revenue_revision_30d,
             target_revision_30d=excluded.target_revision_30d,
             rating_revision_score=excluded.rating_revision_score,
             expectation_score=excluded.expectation_score,
             price_divergence_score=excluded.price_divergence_score,
             state_json=excluded.state_json,updated_at=excluded.updated_at""",
        (
            str(state["ticker"]).upper(), p7.get("eps_pct"), p30.get("eps_pct"),
            p30.get("revenue_pct"), state.get("target_revision_30d"),
            components.get("analyst_revisions", components.get("expectation_change")),
            components.get("expectation_change"), state.get("divergence_score"),
             json.dumps(state, ensure_ascii=False, default=str), _now_utc(),
        ),
    )
    conn.commit()


def latest_opportunity_revision_state(conn: sqlite3.Connection,
                                      ticker: str, *, as_of: str | None = None
                                      ) -> dict[str, Any] | None:
    sql = "SELECT state_json FROM opportunity_revision_state WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND updated_at<=?"
        params.append(as_of)
    row = conn.execute(sql, params).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["state_json"] or "{}")
    except json.JSONDecodeError:
        return None


def save_business_change_snapshot(conn: sqlite3.Connection,
                                  item: dict[str, Any]) -> tuple[int, bool]:
    existing = conn.execute(
        "SELECT id FROM business_change_snapshots WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.execute(
        """INSERT OR IGNORE INTO business_change_snapshots
           (created_at,ticker,period_end,document_date,document_type,source,
            source_tier,metrics_json,evidence_json,data_quality_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (_now_utc(), str(item["ticker"]).upper(), item.get("period_end"),
         item.get("document_date"), item.get("document_type"), item.get("source"),
         item.get("source_tier", "UNKNOWN"),
         json.dumps(item.get("metrics") or {}, ensure_ascii=False, default=str),
         json.dumps(item.get("evidence") or [], ensure_ascii=False, default=str),
         json.dumps(item.get("data_quality") or {}, ensure_ascii=False, default=str),
         item["fingerprint"]),
    )
    row = conn.execute(
        "SELECT id FROM business_change_snapshots WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), existing is None


def business_change_snapshots(conn: sqlite3.Connection, ticker: str,
                              limit: int = 16, *, as_of: str | None = None
                              ) -> list[dict[str, Any]]:
    sql = "SELECT * FROM business_change_snapshots WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND COALESCE(document_date,period_end,created_at)<=? AND created_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY COALESCE(period_end,document_date,created_at) DESC,id DESC LIMIT ?"
    params.append(max(int(limit), 1))
    rows = conn.execute(sql, params).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        for field, default in (("metrics_json", {}), ("evidence_json", []),
                               ("data_quality_json", {})):
            try:
                item[field.removesuffix("_json")] = json.loads(item.get(field) or "null") or default
            except (TypeError, json.JSONDecodeError):
                item[field.removesuffix("_json")] = default
        output.append(item)
    return output


def reconcile_document_evidence(conn: sqlite3.Connection, ticker: str,
                                source_document: str,
                                active_evidence_ids: Iterable[str]) -> int:
    """Supersede parser-derived facts no longer produced for an immutable document."""
    ids = {str(value) for value in active_evidence_ids if value}
    rows = conn.execute(
        """SELECT evidence_id FROM opportunity_evidence_registry
           WHERE ticker=? AND source_document=? AND status='ACTIVE'
             AND extraction_method IN ('deterministic_text','field_state')""",
        (ticker.upper(), source_document),
    ).fetchall()
    stale = [str(row["evidence_id"]) for row in rows if str(row["evidence_id"]) not in ids]
    if stale:
        conn.executemany(
            "UPDATE opportunity_evidence_registry SET status='SUPERSEDED_PARSER_VERSION' "
            "WHERE evidence_id=?",
            ((evidence_id,) for evidence_id in stale),
        )
        conn.commit()
    return len(stale)


def supersede_document_evidence_versions(conn: sqlite3.Connection, ticker: str,
                                         source_document: str,
                                         keep_source_timestamp: str) -> int:
    """Retire parser facts tied to a duplicate fetch with a different date.

    This is intentionally limited to deterministic parser rows. Original
    documents and superseded facts remain available for forensic audit.
    """
    cur = conn.execute(
        """UPDATE opportunity_evidence_registry
           SET status='SUPERSEDED_DOCUMENT_VERSION'
           WHERE ticker=? AND source_document=? AND status='ACTIVE'
             AND source_timestamp<>?
             AND extraction_method IN ('deterministic_text','field_state')""",
        (ticker.upper(), source_document, keep_source_timestamp),
    )
    conn.commit()
    return int(cur.rowcount)


def reconcile_duplicate_opportunity_document_versions(conn: sqlite3.Connection,
                                                      ticker: str) -> int:
    """Reconcile legacy duplicate fetches before a business-state rebuild.

    An immutable URL can exist twice when an earlier web fetch used retrieval
    time as publication time. Select a document with an independently dated
    publication timestamp whenever possible, and retire only parser facts from
    the alternate version. The immutable source documents remain untouched.
    """
    rows = conn.execute(
        """SELECT source_url,publication_timestamp,retrieved_at
           FROM opportunity_documents
           WHERE ticker=? AND source_url IS NOT NULL AND source_url<>''""",
        (ticker.upper(),),
    ).fetchall()
    grouped: dict[str, list[sqlite3.Row]] = {}
    for row in rows:
        grouped.setdefault(str(row["source_url"]), []).append(row)
    changed = 0

    def parse(value: Any) -> datetime | None:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
            return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)
        except (TypeError, ValueError):
            return None

    for source, versions in grouped.items():
        if len(versions) < 2:
            continue
        def rank(row: sqlite3.Row) -> tuple[int, datetime]:
            published, retrieved = parse(row["publication_timestamp"]), parse(row["retrieved_at"])
            independently_dated = bool(published and retrieved and published < retrieved - timedelta(minutes=5))
            return int(independently_dated), published or datetime.min.replace(tzinfo=timezone.utc)
        canonical = max(versions, key=rank)
        keep = str(canonical["publication_timestamp"])
        cur = conn.execute(
            """UPDATE opportunity_evidence_registry
               SET status='SUPERSEDED_DOCUMENT_VERSION'
               WHERE ticker=? AND source_document=? AND status='ACTIVE'
                 AND source_timestamp<>?
                 AND extraction_method IN ('deterministic_text','field_state')""",
            (ticker.upper(), source, keep),
        )
        changed += int(cur.rowcount)
    if changed:
        conn.commit()
    return changed


def invalidate_zero_cik_companyfacts(conn: sqlite3.Connection, ticker: str | None = None) -> int:
    """Retire legacy pseudo-SEC facts that use the CIK0000000000 placeholder.

    The rows remain available for audit, but can no longer satisfy a capital-
    relevant evidence field.  Valid Company Facts will be rebuilt from an
    issuer's real CIK on the next enrichment pass.
    """
    sql = """UPDATE opportunity_evidence_registry
             SET status='INVALIDATED_IDENTITY'
             WHERE status='ACTIVE' AND source_document LIKE '%CIK0000000000%'"""
    params: list[Any] = []
    if ticker:
        sql += " AND ticker=?"
        params.append(ticker.upper())
    cur = conn.execute(sql, params)
    if cur.rowcount:
        conn.commit()
    return int(cur.rowcount)


def invalidate_unknown_document_evidence(conn: sqlite3.Connection, ticker: str | None = None) -> int:
    """Retire legacy facts whose source document was never resolved."""
    sql = """UPDATE opportunity_evidence_registry
             SET status='INVALIDATED_PROVENANCE'
             WHERE status='ACTIVE' AND source_document='unknown_document'"""
    params: list[Any] = []
    if ticker:
        sql += " AND ticker=?"
        params.append(ticker.upper())
    cur = conn.execute(sql, params)
    if cur.rowcount:
        conn.commit()
    return int(cur.rowcount)


def quarantine_uncertain_opportunity_document_evidence(conn: sqlite3.Connection,
                                                        ticker: str) -> int:
    """Remove un-dated web pages from current scoring while retaining audit rows.

    A previous fetch may have stored retrieval time as a page timestamp.  Such
    rows are useful diagnostics but must never outrank a dated earnings release.
    Derived business snapshots are disposable cache, so they are removed and
    rebuilt from independently dated documents.
    """
    documents = conn.execute(
        """SELECT source_url,publication_timestamp,metadata_json
           FROM opportunity_documents WHERE ticker=?""", (ticker.upper(),)
    ).fetchall()
    uncertain: list[tuple[str, str]] = []
    for row in documents:
        # Metadata schema is intentionally tolerant of older documents.
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
        except (TypeError, json.JSONDecodeError):
            metadata = {}
        if metadata.get("historical_provenance_uncertain"):
            uncertain.append((str(row["source_url"] or ""), str(row["publication_timestamp"] or "")))
    changed = 0
    for source, timestamp in uncertain:
        if not source:
            continue
        cur = conn.execute(
            """UPDATE opportunity_evidence_registry
               SET status='HISTORICAL_PROVENANCE_UNCERTAIN'
               WHERE ticker=? AND source_document=? AND source_timestamp=?
                 AND status='ACTIVE' AND extraction_method IN ('deterministic_text','field_state')""",
            (ticker.upper(), source, timestamp),
        )
        changed += int(cur.rowcount)
        stale_ids: list[int] = []
        for row in conn.execute(
            "SELECT id,evidence_json FROM business_change_snapshots WHERE ticker=?",
            (ticker.upper(),),
        ).fetchall():
            try:
                evidence = json.loads(row["evidence_json"] or "[]")
            except json.JSONDecodeError:
                evidence = []
            if any(
                isinstance(item, dict)
                and item.get("source_document") == source
                and str(item.get("source_timestamp") or "") == timestamp
                for item in evidence
            ):
                stale_ids.append(int(row["id"]))
        if stale_ids:
            conn.executemany("DELETE FROM business_change_snapshots WHERE id=?",
                             ((item,) for item in stale_ids))
            changed += len(stale_ids)
    if changed:
        conn.commit()
    return changed


def replace_document_business_snapshots(conn: sqlite3.Connection, ticker: str,
                                        source_document: str,
                                        keep_fingerprint: str) -> int:
    """Drop superseded derived snapshots while retaining immutable evidence rows."""
    stale_ids: list[int] = []
    for row in conn.execute(
        "SELECT id,fingerprint,evidence_json FROM business_change_snapshots WHERE ticker=?",
        (ticker.upper(),),
    ).fetchall():
        if str(row["fingerprint"]) == keep_fingerprint:
            continue
        try:
            evidence = json.loads(row["evidence_json"] or "[]")
        except json.JSONDecodeError:
            evidence = []
        if any(
            isinstance(item, dict)
            and str(item.get("source_document") or "") == source_document
            for item in evidence
        ):
            stale_ids.append(int(row["id"]))
    if stale_ids:
        conn.executemany(
            "DELETE FROM business_change_snapshots WHERE id=?",
            ((row_id,) for row_id in stale_ids),
        )
        conn.commit()
    return len(stale_ids)


def upsert_business_change_state(conn: sqlite3.Connection,
                                 state: dict[str, Any]) -> None:
    triggers = state.get("triggers") or []
    primary = triggers[0].get("class") if triggers else None
    stored_state = {key: value for key, value in state.items()
                    if not str(key).startswith("_")}
    conn.execute(
        """INSERT INTO business_change_state
           (ticker,discovery_priority,discovery_stage,decision,primary_trigger,
            state_json,updated_at) VALUES (?,?,?,?,?,?,?)
           ON CONFLICT(ticker) DO UPDATE SET
             discovery_priority=excluded.discovery_priority,
             discovery_stage=excluded.discovery_stage,
             decision=excluded.decision,primary_trigger=excluded.primary_trigger,
             state_json=excluded.state_json,updated_at=excluded.updated_at""",
        (str(state["ticker"]).upper(), state.get("discovery_priority", 0),
         state.get("discovery_stage"), state.get("decision", "IGNORE"), primary,
         json.dumps(stored_state, ensure_ascii=False, default=str), _now_utc()),
    )
    conn.commit()


def latest_business_change_state(conn: sqlite3.Connection,
                                 ticker: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT state_json FROM business_change_state WHERE ticker=?", (ticker.upper(),)
    ).fetchone()
    if not row:
        return None
    try:
        return json.loads(row["state_json"] or "{}")
    except json.JSONDecodeError:
        return None


def recent_business_change_candidate_tickers(conn: sqlite3.Connection, *,
                                             since: str, limit: int = 100) -> list[str]:
    return [str(row["ticker"]).upper() for row in conn.execute(
        """SELECT ticker FROM business_change_state
           WHERE updated_at>=? AND decision IN ('RESEARCH_NOW','WATCH','RISK_REVIEW')
           ORDER BY discovery_priority DESC,updated_at DESC LIMIT ?""",
        (since, max(int(limit), 1)),
    ).fetchall()]


def company_facts_history(conn: sqlite3.Connection, ticker: str,
                          limit: int = 16, *, as_of: str | None = None
                          ) -> list[dict[str, Any]]:
    sql = "SELECT * FROM company_facts_snapshots WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND COALESCE(filed_at,period_end,created_at)<=? AND created_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY COALESCE(period_end,filed_at,created_at) DESC,id DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def save_intraday_setup_state(conn: sqlite3.Connection, ticker: str,
                              bundle: dict[str, Any], fingerprint: str) -> tuple[int, bool]:
    opening = bundle.get("opening_ranges") or {}
    or5, or15, or30 = (opening.get("OR5") or {}, opening.get("OR15") or {},
                       opening.get("OR30") or {})
    relative = bundle.get("relative_strength") or {}
    cur = conn.execute(
        """INSERT OR IGNORE INTO intraday_setup_state
           (ticker,setup_type,timestamp,rvol_tod,vwap,avwap,or5_high,or5_low,
            or15_high,or15_low,or30_high,or30_low,rs_market,rs_sector,
            atr_extension,setup_score,status,details_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            ticker.upper(), bundle.get("setup_type", "NONE"),
            bundle.get("last_timestamp") or _now(),
            (bundle.get("rvol_tod") or {}).get("value"),
            (bundle.get("vwap") or {}).get("value"),
            (bundle.get("avwap") or {}).get("value"),
            or5.get("high"), or5.get("low"), or15.get("high"), or15.get("low"),
            or30.get("high"), or30.get("low"), relative.get("market_pct"),
            relative.get("sector_pct"), bundle.get("atr_extension"),
            bundle.get("score"), bundle.get("status", "WATCH"),
            json.dumps(bundle, ensure_ascii=False, default=str), fingerprint,
        ),
    )
    row = conn.execute(
        "SELECT id FROM intraday_setup_state WHERE fingerprint=?", (fingerprint,)
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


# --- Opportunity Discovery production hardening ---------------------------
def upsert_global_discovery_security(conn: sqlite3.Connection,
                                     item: dict[str, Any]) -> None:
    existing_security = conn.execute(
        "SELECT issuer_id FROM global_discovery_universe WHERE ticker=? AND exchange=?",
        (str(item["ticker"]).upper(), item.get("exchange")),
    ).fetchone()
    history_material = {
        key: item.get(key) for key in (
            "canonical_id", "ticker", "company_name", "exchange", "country",
            "security_type", "issuer_id", "cik", "market_cap", "avg_dollar_volume",
            "source", "last_verified", "eligibility_status", "eligibility_reason",
            "metadata",
        )
    }
    history_fingerprint = hashlib.sha256(json.dumps(
        history_material, sort_keys=True, ensure_ascii=True, default=str
    ).encode("utf-8")).hexdigest()
    conn.execute(
        """INSERT OR IGNORE INTO global_discovery_universe_history
           (canonical_id,ticker,company_name,exchange,country,security_type,issuer_id,cik,
            market_cap,avg_dollar_volume,source,verified_at,eligibility_status,
            eligibility_reason,metadata_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["canonical_id"], str(item["ticker"]).upper(), item["company_name"],
            item.get("exchange"), item.get("country"), item.get("security_type", "equity"),
            item.get("issuer_id"), item.get("cik"), item.get("market_cap"),
            item.get("avg_dollar_volume"), item["source"],
            item.get("last_verified") or _now(), item["eligibility_status"],
            item.get("eligibility_reason"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            history_fingerprint,
        ),
    )
    old_issuer = str(existing_security["issuer_id"] or "") if existing_security else ""
    new_issuer = str(item.get("issuer_id") or "")
    if old_issuer and new_issuer and old_issuer != new_issuer:
        conn.execute(
            """INSERT INTO opportunity_issuer_sources
               (issuer_id,company_name,official_ir_domain,official_ir_url,
                official_newsroom_url,earnings_source_url,source_confidence,
                last_verified,status,metadata_json)
               SELECT ?,company_name,official_ir_domain,official_ir_url,
                      official_newsroom_url,earnings_source_url,source_confidence,
                      last_verified,status,metadata_json
               FROM opportunity_issuer_sources WHERE issuer_id=?
               ON CONFLICT(issuer_id) DO NOTHING""",
            (new_issuer, old_issuer),
        )
        conn.execute(
            "UPDATE opportunity_documents SET issuer_id=? WHERE issuer_id=? AND ticker=?",
            (new_issuer, old_issuer, str(item["ticker"]).upper()),
        )
        conn.execute(
            "UPDATE opportunity_evidence_registry SET issuer_id=? WHERE issuer_id=? AND ticker=?",
            (new_issuer, old_issuer, str(item["ticker"]).upper()),
        )
    conn.execute(
        """INSERT INTO global_discovery_universe
           (canonical_id,ticker,company_name,exchange,country,security_type,
            issuer_id,cik,market_cap,avg_dollar_volume,source,last_verified,
            eligibility_status,eligibility_reason,metadata_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker,exchange) DO UPDATE SET
             canonical_id=excluded.canonical_id,company_name=excluded.company_name,
             country=excluded.country,
             security_type=excluded.security_type,issuer_id=excluded.issuer_id,
             cik=excluded.cik,market_cap=COALESCE(excluded.market_cap,market_cap),
             avg_dollar_volume=COALESCE(excluded.avg_dollar_volume,avg_dollar_volume),
             source=excluded.source,last_verified=excluded.last_verified,
             eligibility_status=excluded.eligibility_status,
             eligibility_reason=excluded.eligibility_reason,
             metadata_json=excluded.metadata_json""",
        (
            item["canonical_id"], str(item["ticker"]).upper(), item["company_name"],
            item.get("exchange"), item.get("country"),
            item.get("security_type", "equity"), item.get("issuer_id"), item.get("cik"),
            item.get("market_cap"), item.get("avg_dollar_volume"), item["source"],
            item.get("last_verified") or _now(), item["eligibility_status"],
            item.get("eligibility_reason"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
        ),
    )


def replace_global_discovery_universe(conn: sqlite3.Connection,
                                      items: list[dict[str, Any]]) -> int:
    for item in items:
        upsert_global_discovery_security(conn, item)
    conn.commit()
    return len(items)


def global_discovery_securities(conn: sqlite3.Connection, *, eligible_only: bool = True,
                                limit: int = 10000) -> list[dict[str, Any]]:
    sql = "SELECT * FROM global_discovery_universe"
    params: list[Any] = []
    if eligible_only:
        sql += " WHERE eligibility_status IN ('ELIGIBLE','PENDING_MARKET_DATA')"
    sql += " ORDER BY ticker,exchange LIMIT ?"
    params.append(max(int(limit), 1))
    output = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


def global_discovery_security(conn: sqlite3.Connection, ticker: str, *,
                              as_of: str | None = None) -> dict[str, Any] | None:
    table = "global_discovery_universe_history" if as_of else "global_discovery_universe"
    sql = f"SELECT * FROM {table} WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND verified_at<=?"
        params.append(as_of)
    # Snapshots are timestamped to the second; id is the deterministic
    # tie-breaker when several revisions share that timestamp.
    timestamp_column = "verified_at" if as_of else "last_verified"
    # The current table predates an explicit id column, whereas the historical
    # table has one.  SQLite's rowid provides the same monotonic tie-breaker
    # for current-state reads.
    revision_column = "id" if as_of else "rowid"
    sql += (" ORDER BY CASE eligibility_status WHEN 'ELIGIBLE' THEN 0 ELSE 1 END,"
            f" {timestamp_column} DESC, {revision_column} DESC LIMIT 1")
    row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


def global_discovery_securities_as_of(
        conn: sqlite3.Connection, as_of: str, *, eligible_only: bool = True,
        limit: int = 10000) -> list[dict[str, Any]]:
    """Latest recorded security rows at ``as_of`` without current-state fallback."""
    eligibility = (
        "AND eligibility_status IN ('ELIGIBLE','PENDING_MARKET_DATA')"
        if eligible_only else ""
    )
    rows = conn.execute(
        f"""WITH ranked AS (
              SELECT *,ROW_NUMBER() OVER (
                PARTITION BY canonical_id ORDER BY verified_at DESC,id DESC
              ) AS rn
              FROM global_discovery_universe_history WHERE verified_at<=?
            )
            SELECT * FROM ranked WHERE rn=1 {eligibility}
            ORDER BY ticker,exchange LIMIT ?""",
        (as_of, max(int(limit), 1)),
    ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


# --- canonical issuer / tradable security identity -----------------------
def upsert_issuer(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO issuer_master
           (issuer_id,legal_name,common_name,country,domicile,cik,lei,
            isin_family_json,official_domain,official_ir_domain,
            identity_confidence,status,source_url,source_tier,metadata_json,
            created_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(issuer_id) DO UPDATE SET
             legal_name=excluded.legal_name,
             common_name=COALESCE(excluded.common_name,common_name),
             country=COALESCE(excluded.country,country),
             domicile=COALESCE(excluded.domicile,domicile),
             cik=COALESCE(excluded.cik,cik),lei=COALESCE(excluded.lei,lei),
             isin_family_json=CASE WHEN excluded.isin_family_json!='[]'
               THEN excluded.isin_family_json ELSE isin_family_json END,
             official_domain=COALESCE(excluded.official_domain,official_domain),
             official_ir_domain=COALESCE(excluded.official_ir_domain,official_ir_domain),
             identity_confidence=CASE
               WHEN excluded.identity_confidence='HIGH' THEN 'HIGH'
               WHEN identity_confidence='HIGH' THEN identity_confidence
               ELSE excluded.identity_confidence END,
             status=CASE WHEN excluded.status='VERIFIED' THEN 'VERIFIED' ELSE status END,
             source_url=COALESCE(excluded.source_url,source_url),
             source_tier=CASE WHEN excluded.source_tier='TIER_1' THEN 'TIER_1'
                              ELSE source_tier END,
             metadata_json=excluded.metadata_json,updated_at=excluded.updated_at""",
        (
            item["issuer_id"], item["legal_name"], item.get("common_name"),
            item.get("country"), item.get("domicile"), item.get("cik"),
            item.get("lei"), json.dumps(item.get("isin_family") or []),
            item.get("official_domain"), item.get("official_ir_domain"),
            item.get("identity_confidence", "LOW"), item.get("status", "UNRESOLVED"),
            item.get("source_url"), item.get("source_tier", "TIER_3"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            item.get("created_at") or now, now,
        ),
    )


def issuer(conn: sqlite3.Connection, issuer_id: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM issuer_master WHERE issuer_id=?", (issuer_id,)
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["isin_family"] = json.loads(item.get("isin_family_json") or "[]")
    item["metadata"] = json.loads(item.get("metadata_json") or "{}")
    return item


def upsert_security(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO security_master
           (security_id,ticker,exchange,country,currency,security_type,listing_type,
            issuer_id,isin,cusip,depositary,ordinary_shares_per_adr,ratio_notation,
            ratio_confidence,underlying_ticker,underlying_isin,primary_listing,
            user_accessible,data_quality_score,identity_confidence,status,source_url,
            source_tier,metadata_json,created_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(ticker,exchange) DO UPDATE SET
             security_id=excluded.security_id,country=COALESCE(excluded.country,country),
             currency=COALESCE(excluded.currency,currency),
             security_type=excluded.security_type,listing_type=excluded.listing_type,
             issuer_id=excluded.issuer_id,isin=COALESCE(excluded.isin,isin),
             cusip=COALESCE(excluded.cusip,cusip),
             depositary=COALESCE(excluded.depositary,depositary),
             ordinary_shares_per_adr=COALESCE(excluded.ordinary_shares_per_adr,
                                               ordinary_shares_per_adr),
             ratio_notation=COALESCE(excluded.ratio_notation,ratio_notation),
             ratio_confidence=COALESCE(excluded.ratio_confidence,ratio_confidence),
             underlying_ticker=COALESCE(excluded.underlying_ticker,underlying_ticker),
             underlying_isin=COALESCE(excluded.underlying_isin,underlying_isin),
             primary_listing=MAX(primary_listing,excluded.primary_listing),
             user_accessible=MAX(user_accessible,excluded.user_accessible),
             data_quality_score=MAX(data_quality_score,excluded.data_quality_score),
             identity_confidence=CASE WHEN excluded.identity_confidence='HIGH' THEN 'HIGH'
                                      ELSE identity_confidence END,
             status=CASE WHEN excluded.status='VERIFIED' THEN 'VERIFIED' ELSE status END,
             source_url=COALESCE(excluded.source_url,source_url),
             source_tier=CASE WHEN excluded.source_tier='TIER_1' THEN 'TIER_1'
                              ELSE source_tier END,
             metadata_json=excluded.metadata_json,updated_at=excluded.updated_at""",
        (
            item["security_id"], str(item["ticker"]).upper(), item["exchange"],
            item.get("country"), item.get("currency"),
            item.get("security_type", "equity"), item.get("listing_type", "ORDINARY"),
            item["issuer_id"], item.get("isin"), item.get("cusip"),
            item.get("depositary"), item.get("ordinary_shares_per_adr"),
            item.get("ratio_notation"), item.get("ratio_confidence"),
            item.get("underlying_ticker"), item.get("underlying_isin"),
            int(bool(item.get("primary_listing"))), int(bool(item.get("user_accessible"))),
            float(item.get("data_quality_score") or 0),
            item.get("identity_confidence", "LOW"), item.get("status", "UNRESOLVED"),
            item.get("source_url"), item.get("source_tier", "TIER_3"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            item.get("created_at") or now, now,
        ),
    )


def security(conn: sqlite3.Connection, ticker: str, exchange: str | None = None
             ) -> dict[str, Any] | None:
    sql = "SELECT * FROM security_master WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if exchange:
        sql += " AND exchange=?"
        params.append(exchange)
    sql += " ORDER BY status='VERIFIED' DESC,user_accessible DESC,primary_listing DESC LIMIT 1"
    row = conn.execute(sql, params).fetchone()
    if not row:
        return None
    item = dict(row)
    item["metadata"] = json.loads(item.get("metadata_json") or "{}")
    return item


def securities_for_issuer(conn: sqlite3.Connection, issuer_id: str) -> list[dict[str, Any]]:
    output = []
    for row in conn.execute(
        """SELECT * FROM security_master WHERE issuer_id=?
           ORDER BY user_accessible DESC,data_quality_score DESC,primary_listing DESC,ticker""",
        (issuer_id,),
    ).fetchall():
        item = dict(row)
        item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        output.append(item)
    return output


def upsert_issuer_classification(conn: sqlite3.Connection, item: dict[str, Any], *,
                                 reason: str = "classification refresh") -> bool:
    now = item.get("updated_at") or _now_utc()
    current = conn.execute(
        "SELECT * FROM issuer_classifications WHERE issuer_id=?", (item["issuer_id"],)
    ).fetchone()
    material = {
        key: item.get(key) for key in (
            "issuer_id", "sector", "industry", "primary_theme", "secondary_themes",
            "economic_clusters", "confidence", "status", "evidence_ids",
            "classification_version", "method", "source_summary", "conflicts",
        )
    }
    fingerprint = hashlib.sha256(json.dumps(
        material, sort_keys=True, ensure_ascii=True, default=str
    ).encode("utf-8")).hexdigest()
    changed = not current or hashlib.sha256(json.dumps({
        "issuer_id": current["issuer_id"], "sector": current["sector"],
        "industry": current["industry"], "primary_theme": current["primary_theme"],
        "secondary_themes": json.loads(current["secondary_themes_json"] or "[]"),
        "economic_clusters": json.loads(current["economic_clusters_json"] or "[]"),
        "confidence": current["confidence"], "status": current["status"],
        "evidence_ids": json.loads(current["evidence_ids_json"] or "[]"),
        "classification_version": current["classification_version"],
        "method": current["method"],
        "source_summary": json.loads(current["source_summary_json"] or "{}"),
        "conflicts": json.loads(current["conflicts_json"] or "[]"),
    }, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")).hexdigest() != fingerprint
    conn.execute(
        """INSERT INTO issuer_classifications
           (issuer_id,sector,industry,primary_theme,secondary_themes_json,
            economic_clusters_json,confidence,status,evidence_ids_json,
            classification_version,method,source_summary_json,conflicts_json,
            created_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(issuer_id) DO UPDATE SET
             sector=excluded.sector,industry=excluded.industry,
             primary_theme=excluded.primary_theme,
             secondary_themes_json=excluded.secondary_themes_json,
             economic_clusters_json=excluded.economic_clusters_json,
             confidence=excluded.confidence,status=excluded.status,
             evidence_ids_json=excluded.evidence_ids_json,
             classification_version=excluded.classification_version,
             method=excluded.method,source_summary_json=excluded.source_summary_json,
             conflicts_json=excluded.conflicts_json,updated_at=excluded.updated_at""",
        (
            item["issuer_id"], item.get("sector"), item.get("industry"),
            item.get("primary_theme"), json.dumps(item.get("secondary_themes") or []),
            json.dumps(item.get("economic_clusters") or []), item["confidence"],
            item["status"], json.dumps(item.get("evidence_ids") or []),
            item["classification_version"], item["method"],
            json.dumps(item.get("source_summary") or {}, ensure_ascii=False, default=str),
            json.dumps(item.get("conflicts") or [], ensure_ascii=False, default=str),
            item.get("created_at") or now, now,
        ),
    )
    conn.execute(
        """INSERT OR IGNORE INTO issuer_classification_history
           (issuer_id,classification_version,classification_json,effective_at,
            recomputed,reason,fingerprint) VALUES (?,?,?,?,?,?,?)""",
        (item["issuer_id"], item["classification_version"],
         json.dumps(material, ensure_ascii=False, default=str), now,
         int(bool(current)), reason, fingerprint),
    )
    if changed:
        tickers = [row["ticker"] for row in conn.execute(
            "SELECT ticker FROM security_master WHERE issuer_id=?", (item["issuer_id"],)
        ).fetchall()]
        if tickers:
            placeholders = ",".join("?" for _ in tickers)
            conn.execute(
                f"DELETE FROM opportunity_web_research_cache WHERE ticker IN ({placeholders})",
                tickers,
            )
            conn.execute(
                f"UPDATE research_briefs SET valid_until=? WHERE ticker IN ({placeholders})",
                [now, *tickers],
            )
            conn.execute(
                f"""UPDATE armed_watch
                    SET status='READY_FOR_RECALCULATION',last_checked=?,
                        trigger_reason='issuer classification changed; capital plan requires revalidation'
                    WHERE ticker IN ({placeholders}) AND mode IN ('core','opportunity')
                      AND status IN ('WATCHING','ACTIVE')""",
                [now, *tickers],
            )
            conn.execute(
                f"""UPDATE trade_signals SET status='expired',status_updated_at=?
                    WHERE ticker IN ({placeholders}) AND mode IN ('core','opportunity')
                      AND status='pending'""",
                [now, *tickers],
            )
    conn.commit()
    return changed


def issuer_classification(conn: sqlite3.Connection, issuer_id: str
                          ) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM issuer_classifications WHERE issuer_id=?", (issuer_id,)
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    for source, target, default in (
        ("secondary_themes_json", "secondary_themes", []),
        ("economic_clusters_json", "economic_clusters", []),
        ("evidence_ids_json", "evidence_ids", []),
        ("source_summary_json", "source_summary", {}),
        ("conflicts_json", "conflicts", []),
    ):
        item[target] = json.loads(item.get(source) or json.dumps(default))
    item["cluster"] = (item["economic_clusters"] or [None])[0]
    return item


def opportunity_expectation_events(conn: sqlite3.Connection, ticker: str, *,
                                   as_of: str | None = None,
                                   limit: int = 200) -> list[dict[str, Any]]:
    sql = "SELECT * FROM opportunity_expectation_events WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND COALESCE(event_date,created_at)<=? AND created_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY COALESCE(event_date,created_at) DESC,id DESC LIMIT ?"
    params.append(max(int(limit), 1))
    output = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


def save_changed_ticker(conn: sqlite3.Connection, item: dict[str, Any]
                        ) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO opportunity_changed_tickers
           (created_at,ticker,trigger_type,trigger_timestamp,source,priority_hint,
            status,metadata_json,dedupe_key) VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            _now_utc(), str(item["ticker"]).upper(), item["trigger_type"],
            item.get("trigger_timestamp") or _now(), item["source"],
            float(item.get("priority_hint") or 0), item.get("status", "NEW"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            item["dedupe_key"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM opportunity_changed_tickers WHERE dedupe_key=?",
        (item["dedupe_key"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def active_changed_tickers(conn: sqlite3.Connection, *, since: str,
                           as_of: str | None = None, limit: int = 200
                           ) -> list[dict[str, Any]]:
    sql = (
        "SELECT * FROM opportunity_changed_tickers "
        "WHERE trigger_timestamp>=? AND status IN ('NEW','ENRICHED','RESEARCHED')"
    )
    params: list[Any] = [since]
    if as_of:
        sql += " AND trigger_timestamp<=? AND created_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY priority_hint DESC,trigger_timestamp DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def mark_changed_ticker_status(conn: sqlite3.Connection, ticker: str,
                               status: str) -> int:
    if status not in {"NEW", "ENRICHED", "RESEARCHED", "DROPPED", "EXPIRED"}:
        raise ValueError(f"invalid changed-ticker status: {status}")
    cur = conn.execute(
        """UPDATE opportunity_changed_tickers SET status=?
           WHERE ticker=? AND status IN ('NEW','ENRICHED','RESEARCHED')""",
        (status, ticker.upper()),
    )
    conn.commit()
    return int(cur.rowcount)


def save_opportunity_evidence(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> tuple[str, bool]:
    cur = conn.execute(
        """INSERT INTO opportunity_evidence_registry
           (evidence_id,created_at,ticker,issuer_id,metric,scope,entity,value_json,
            unit,period,field_state,source_type,source_document,source_section,
            source_span,source_timestamp,retrieved_at,freshness_status,confidence,
            extraction_method,source_tier,evidence_kind,provenance_status,metadata_json,
            status,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(evidence_id) DO UPDATE SET
             issuer_id=excluded.issuer_id,
             field_state=excluded.field_state,
             source_section=excluded.source_section,
             source_span=excluded.source_span,
             retrieved_at=excluded.retrieved_at,
             freshness_status=excluded.freshness_status,
             confidence=excluded.confidence,
             extraction_method=excluded.extraction_method,
             source_tier=excluded.source_tier,
             evidence_kind=excluded.evidence_kind,
             provenance_status=excluded.provenance_status,
             metadata_json=excluded.metadata_json,
             status=excluded.status""",
        (
            item["evidence_id"], item.get("created_at") or _now_utc(),
            str(item["ticker"]).upper(), item.get("issuer_id"), item["metric"],
            item["scope"], item.get("entity"),
            json.dumps(item.get("value"), ensure_ascii=False, default=str),
            item.get("unit"), item.get("period"), item["field_state"],
            item["source_type"], item["source_document"], item.get("source_section"),
            item.get("source_span"), item["source_timestamp"],
            item.get("retrieved_at") or _now(), item["freshness_status"],
            item["confidence"], item["extraction_method"],
            item.get("source_tier") or (
                "TIER_1" if item.get("source_type") in {
                    "sec_filing", "company_release", "company_ir", "regulatory_filing"
                } else "TIER_2" if item.get("source_type") == "trusted_media" else "TIER_3"
            ),
            item.get("evidence_kind", "FACT"),
            item.get("provenance_status", "HISTORICAL_PROVENANCE_UNCERTAIN"
                     if item.get("historical_provenance_uncertain") else "VERIFIED"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            item.get("status", "ACTIVE"),
            item["fingerprint"],
        ),
    )
    conn.commit()
    return item["evidence_id"], cur.rowcount > 0


def opportunity_evidence(conn: sqlite3.Connection, ticker: str, *,
                         as_of: str | None = None, limit: int = 250
                         ) -> list[dict[str, Any]]:
    sql = "SELECT * FROM opportunity_evidence_registry WHERE ticker=? AND status='ACTIVE'"
    params: list[Any] = [ticker.upper()]
    if as_of:
        # ``created_at`` is the database-write timestamp, not evidence
        # availability.  A replay may legitimately persist a fact after its
        # as-of point while preserving the source/retrieval provenance from
        # that point.  Use retrieval time when it exists; old rows that do
        # not have it retain the conservative storage-time fallback.
        sql += " AND source_timestamp<=? AND COALESCE(NULLIF(retrieved_at, ''), created_at)<=?"
        params.extend([as_of, as_of])
    # A burst of news/field-state rows must not crowd a still-current filing or
    # IR fact out of the bounded research bundle.  Availability and primary
    # provenance are ordered before recency; missing states remain available
    # after the evidence needed to assess the business.
    sql += """ ORDER BY
                 CASE WHEN field_state='AVAILABLE' THEN 0 ELSE 1 END,
                 CASE WHEN source_type IN ('sec_filing','company_release',
                                           'company_ir','regulatory_filing')
                      THEN 0 ELSE 1 END,
                 source_timestamp DESC,created_at DESC LIMIT ?"""
    params.append(max(int(limit), 1))
    output = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        try:
            item["value"] = json.loads(item.get("value_json") or "null")
        except json.JSONDecodeError:
            item["value"] = None
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


def upsert_opportunity_issuer_source(conn: sqlite3.Connection,
                                     item: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO opportunity_issuer_sources
           (issuer_id,company_name,official_ir_domain,official_ir_url,
            official_newsroom_url,earnings_source_url,source_confidence,
            last_verified,status,metadata_json)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(issuer_id) DO UPDATE SET
             company_name=excluded.company_name,
             official_ir_domain=COALESCE(excluded.official_ir_domain,official_ir_domain),
             official_ir_url=COALESCE(excluded.official_ir_url,official_ir_url),
             official_newsroom_url=COALESCE(excluded.official_newsroom_url,official_newsroom_url),
             earnings_source_url=COALESCE(excluded.earnings_source_url,earnings_source_url),
             source_confidence=excluded.source_confidence,
             last_verified=COALESCE(excluded.last_verified,last_verified),
             status=excluded.status,metadata_json=excluded.metadata_json""",
        (
            item["issuer_id"], item.get("company_name") or item["issuer_id"],
            item.get("official_ir_domain"), item.get("official_ir_url"),
            item.get("official_newsroom_url"), item.get("earnings_source_url"),
            item.get("source_confidence", "MEDIUM"), item.get("last_verified"),
            item.get("status", "UNVERIFIED"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()


def opportunity_issuer_source(conn: sqlite3.Connection, issuer_id: str
                              ) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM opportunity_issuer_sources WHERE issuer_id=?", (issuer_id,)
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["metadata"] = json.loads(item.get("metadata_json") or "{}")
    except json.JSONDecodeError:
        item["metadata"] = {}
    return item


def save_opportunity_document(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> tuple[str, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO opportunity_documents
           (document_id,issuer_id,ticker,accession,document_type,
            publication_timestamp,period,official_source,source_url,retrieved_at,
            content_hash,content_text,provider_status,extraction_status,metadata_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["document_id"], item.get("issuer_id"),
            str(item["ticker"]).upper(), item.get("accession"),
            item["document_type"], item["publication_timestamp"], item.get("period"),
            item["official_source"], item["source_url"], item["retrieved_at"],
            item["content_hash"], item.get("content_text"),
            item.get("provider_status", "AVAILABLE"),
            item.get("extraction_status", "PENDING"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()
    return item["document_id"], cur.rowcount > 0


def update_opportunity_document_extraction(conn: sqlite3.Connection,
                                           document_id: str, status: str) -> None:
    conn.execute(
        "UPDATE opportunity_documents SET extraction_status=? WHERE document_id=?",
        (status, document_id),
    )
    conn.commit()


def opportunity_documents(conn: sqlite3.Connection, ticker: str, *,
                          as_of: str | None = None, limit: int = 30
                          ) -> list[dict[str, Any]]:
    sql = "SELECT * FROM opportunity_documents WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND publication_timestamp<=? AND retrieved_at<=?"
        params.extend([as_of, as_of])
    sql += " ORDER BY publication_timestamp DESC,retrieved_at DESC LIMIT ?"
    params.append(max(int(limit), 1))
    output = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


def opportunity_recent_documents(conn: sqlite3.Connection, ticker: str, *,
                                 as_of: str | None = None, limit: int = 30
                                 ) -> list[dict[str, Any]]:
    """Return a bounded retrieval-ordered document set.

    Publication dates can be absent or incorrectly copied from a filing's
    reporting-period date. Retrieval ordering keeps those cached primary
    documents discoverable for explicit provenance reconciliation without
    treating retrieval time as publication time.
    """
    sql = "SELECT * FROM opportunity_documents WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND retrieved_at<=?"
        params.append(as_of)
    sql += " ORDER BY retrieved_at DESC, document_id LIMIT ?"
    params.append(max(int(limit), 1))
    output = []
    for row in conn.execute(sql, params).fetchall():
        item = dict(row)
        try:
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
        except json.JSONDecodeError:
            item["metadata"] = {}
        output.append(item)
    return output


def opportunity_web_cache_get(conn: sqlite3.Connection, cache_key: str, *,
                              as_of: str) -> dict[str, Any] | None:
    row = conn.execute(
        """SELECT * FROM opportunity_web_research_cache
           WHERE cache_key=? AND created_at<=? AND expires_at>=?
             AND (publication_timestamp IS NULL OR publication_timestamp<=?)""",
        (cache_key, as_of, as_of, as_of),
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["payload"] = json.loads(item.get("payload_json") or "{}")
    except json.JSONDecodeError:
        item["payload"] = {}
    return item


def save_opportunity_web_cache(conn: sqlite3.Connection,
                               item: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO opportunity_web_research_cache
           (cache_key,ticker,question,source_url,content_hash,
            publication_timestamp,created_at,expires_at,payload_json)
           VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(cache_key) DO UPDATE SET
             source_url=excluded.source_url,
             content_hash=excluded.content_hash,
             publication_timestamp=excluded.publication_timestamp,
             created_at=excluded.created_at,
             expires_at=excluded.expires_at,
             payload_json=excluded.payload_json""",
        (
            item["cache_key"], str(item["ticker"]).upper(), item["question"],
            item.get("source_url"), item.get("content_hash"),
            item.get("publication_timestamp"), item.get("created_at") or _now_utc(),
            item["expires_at"],
            json.dumps(item.get("payload") or {}, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()


def save_web_research_request(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> None:
    """Persist one bounded shared-web research request idempotently."""
    conn.execute(
        """INSERT INTO web_research_requests(
             request_id,created_at,requester,mode,ticker,issuer_id,question,reason,
             priority,as_of,budget_json,status,result_json,evidence_ids_json,
             search_calls,fetch_calls,cache_hits,elapsed_ms,estimated_cost,
             completeness_before,completeness_after,decision_before,decision_after,
             fingerprint)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(request_id) DO UPDATE SET
             status=excluded.status,result_json=excluded.result_json,
             evidence_ids_json=excluded.evidence_ids_json,
             search_calls=excluded.search_calls,fetch_calls=excluded.fetch_calls,
             cache_hits=excluded.cache_hits,elapsed_ms=excluded.elapsed_ms,
             estimated_cost=excluded.estimated_cost,
             completeness_after=excluded.completeness_after,
             decision_after=excluded.decision_after""",
        (
            item["request_id"], item["created_at"], item["requester"], item["mode"],
            item["ticker"], item.get("issuer_id"), item["question"], item["reason"],
            item.get("priority", "MEDIUM"), item["as_of"],
            json.dumps(item.get("budget") or {}, ensure_ascii=True, default=str),
            item.get("status", "PENDING"),
            json.dumps(item.get("result") or {}, ensure_ascii=True, default=str),
            json.dumps(item.get("evidence_ids") or [], ensure_ascii=True),
            int(item.get("search_calls") or 0), int(item.get("fetch_calls") or 0),
            int(item.get("cache_hits") or 0), int(item.get("elapsed_ms") or 0),
            float(item.get("estimated_cost") or 0.0),
            item.get("completeness_before"), item.get("completeness_after"),
            item.get("decision_before"), item.get("decision_after"), item["fingerprint"],
        ),
    )
    conn.commit()


def save_web_research_source(conn: sqlite3.Connection,
                             item: dict[str, Any]) -> None:
    conn.execute(
        """INSERT OR IGNORE INTO web_research_sources(
             request_id,url,final_url,domain,title,source_tier,published_at,
             retrieved_at,fetch_status,content_hash,provider,accepted_evidence,
             rejection_reason,syndication_group_id,metadata_json)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["request_id"], item["url"], item.get("final_url"), item.get("domain"),
            item.get("title"), item.get("source_tier", "TIER_3"),
            item.get("published_at"), item["retrieved_at"],
            item.get("fetch_status", "UNAVAILABLE"), item.get("content_hash"),
            item.get("provider", "unknown"), int(item.get("accepted_evidence") or 0),
            item.get("rejection_reason"), item.get("syndication_group_id"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=True, default=str),
        ),
    )
    conn.commit()


def save_web_provider_health(conn: sqlite3.Connection,
                             item: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO web_provider_health(
             created_at,provider,capability,status,requests,successes,timeouts,
             http_403,http_429,failures,latency_ms,details_json)
           VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["created_at"], item["provider"], item["capability"], item["status"],
            int(item.get("requests") or 0), int(item.get("successes") or 0),
            int(item.get("timeouts") or 0), int(item.get("http_403") or 0),
            int(item.get("http_429") or 0), int(item.get("failures") or 0),
            item.get("latency_ms"),
            json.dumps(item.get("details") or {}, ensure_ascii=True, default=str),
        ),
    )
    conn.commit()


def latest_web_provider_health(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT h.* FROM web_provider_health h
           JOIN (SELECT provider,capability,MAX(id) AS max_id
                 FROM web_provider_health GROUP BY provider,capability) latest
             ON latest.max_id=h.id
           ORDER BY h.provider,h.capability"""
    ).fetchall()
    return [dict(row) for row in rows]


def web_research_trace(conn: sqlite3.Connection, ticker: str,
                       *, limit: int = 30) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT * FROM web_research_requests WHERE ticker=?
           ORDER BY created_at DESC LIMIT ?""",
        (ticker.upper(), max(int(limit), 1)),
    ).fetchall()
    output = []
    for row in rows:
        item = dict(row)
        for key in ("budget_json", "result_json", "evidence_ids_json"):
            try:
                item[key.removesuffix("_json")] = json.loads(item.get(key) or "{}")
            except json.JSONDecodeError:
                item[key.removesuffix("_json")] = None
        item["sources"] = [dict(source) for source in conn.execute(
            "SELECT * FROM web_research_sources WHERE request_id=? ORDER BY id",
            (item["request_id"],),
        ).fetchall()]
        output.append(item)
    return output


def save_opportunity_estimate_snapshot(conn: sqlite3.Connection,
                                       item: dict[str, Any]) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO opportunity_estimate_snapshots
           (created_at,ticker,snapshot_date,fy1_eps_mean,fy1_eps_high,fy1_eps_low,
            fy2_eps_mean,fy2_eps_high,fy2_eps_low,fy1_revenue,fy2_revenue,
            analyst_count,target_consensus,target_high,target_low,source,payload_json,
            fingerprint) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item.get("created_at") or _now_utc(), str(item["ticker"]).upper(), item["snapshot_date"],
            item.get("fy1_eps_mean"), item.get("fy1_eps_high"), item.get("fy1_eps_low"),
            item.get("fy2_eps_mean"), item.get("fy2_eps_high"), item.get("fy2_eps_low"),
            item.get("fy1_revenue"), item.get("fy2_revenue"), item.get("analyst_count"),
            item.get("target_consensus"), item.get("target_high"), item.get("target_low"),
            item["source"], json.dumps(item.get("payload") or {}, ensure_ascii=False,
                                       default=str), item["fingerprint"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM opportunity_estimate_snapshots WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def opportunity_estimate_history(conn: sqlite3.Connection, ticker: str, *,
                                 as_of: str | None = None, limit: int = 120
                                 ) -> list[dict[str, Any]]:
    sql = "SELECT * FROM opportunity_estimate_snapshots WHERE ticker=?"
    params: list[Any] = [ticker.upper()]
    if as_of:
        sql += " AND snapshot_date<=? AND created_at<=?"
        params.extend([as_of[:10], as_of])
    sql += " ORDER BY snapshot_date DESC,id DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return [dict(row) for row in conn.execute(sql, params).fetchall()]


def save_discovery_miss(conn: sqlite3.Connection, item: dict[str, Any]) -> int:
    cur = conn.execute(
        """INSERT INTO discovery_miss_log
           (created_at,ticker,as_of,reason_class,details_json,resolved,resolution_note)
           VALUES (?,?,?,?,?,?,?)""",
        (
            _now_utc(), str(item["ticker"]).upper(), item["as_of"], item["reason_class"],
            json.dumps(item.get("details") or {}, ensure_ascii=False, default=str),
            int(bool(item.get("resolved"))), item.get("resolution_note"),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_opportunity_trace(conn: sqlite3.Connection, item: dict[str, Any]
                           ) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO opportunity_pipeline_traces
           (created_at,ticker,as_of,stage,decision,payload_json,fingerprint)
           VALUES (?,?,?,?,?,?,?)""",
        (
            _now_utc(), str(item["ticker"]).upper(), item["as_of"], item["stage"],
            item.get("decision"),
            json.dumps(item.get("payload") or {}, ensure_ascii=False, default=str),
            item["fingerprint"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM opportunity_pipeline_traces WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"]), cur.rowcount > 0


def save_emerging_discovery_run(conn: sqlite3.Connection,
                                item: dict[str, Any]) -> int:
    conn.execute(
        """INSERT INTO emerging_discovery_runs(
             created_at,completed_at,stage,as_of,status,dry_run,input_count,
             candidate_count,promoted_count,agent_calls,cost_usd,telegram_sends,
             automatic_trades,model_versions_json,prompt_versions_json,stats_json,
             fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(fingerprint) DO UPDATE SET
             completed_at=excluded.completed_at,status=excluded.status,
             candidate_count=excluded.candidate_count,
             promoted_count=excluded.promoted_count,agent_calls=excluded.agent_calls,
             cost_usd=excluded.cost_usd,telegram_sends=excluded.telegram_sends,
             stats_json=excluded.stats_json""",
        (
            item.get("created_at") or _now_utc(), item.get("completed_at"),
            item["stage"], item["as_of"], item["status"],
            int(bool(item.get("dry_run"))), int(item.get("input_count") or 0),
            int(item.get("candidate_count") or 0),
            int(item.get("promoted_count") or 0), int(item.get("agent_calls") or 0),
            float(item.get("cost_usd") or 0), int(item.get("telegram_sends") or 0),
            0, json.dumps(item.get("model_versions") or {}, ensure_ascii=False),
            json.dumps(item.get("prompt_versions") or {}, ensure_ascii=False),
            json.dumps(item.get("stats") or {}, ensure_ascii=False, default=str),
            item["fingerprint"],
        ),
    )
    row = conn.execute(
        "SELECT id FROM emerging_discovery_runs WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    conn.commit()
    return int(row["id"])


def upsert_emerging_candidate(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO emerging_candidates(
             candidate_id,ticker,issuer_id,security_id,event_id,current_state,
             decision,idea_type,primary_theme_id,business_discovery_score,
             survivability_score,expectations_gap_score,expectations_gap_score_v2,freshness_score,
             evidence_quality_score,portfolio_fit_score,thesis_fingerprint,
             evidence_ids_json,counterevidence_ids_json,candidate_pack_json,
             discovery_review_json,theme_review_json,analyst_review_json,
             thesis_status,cooldown_until,last_notified_fingerprint,last_notified_at,
             created_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(candidate_id) DO UPDATE SET
             issuer_id=excluded.issuer_id,security_id=excluded.security_id,
             event_id=excluded.event_id,current_state=excluded.current_state,
             decision=excluded.decision,idea_type=excluded.idea_type,
             primary_theme_id=excluded.primary_theme_id,
             business_discovery_score=excluded.business_discovery_score,
             survivability_score=excluded.survivability_score,
             expectations_gap_score=excluded.expectations_gap_score,
             expectations_gap_score_v2=excluded.expectations_gap_score_v2,
             freshness_score=excluded.freshness_score,
             evidence_quality_score=excluded.evidence_quality_score,
             portfolio_fit_score=excluded.portfolio_fit_score,
             thesis_fingerprint=excluded.thesis_fingerprint,
             evidence_ids_json=excluded.evidence_ids_json,
             counterevidence_ids_json=excluded.counterevidence_ids_json,
             candidate_pack_json=excluded.candidate_pack_json,
             discovery_review_json=excluded.discovery_review_json,
             theme_review_json=excluded.theme_review_json,
             analyst_review_json=excluded.analyst_review_json,
             thesis_status=excluded.thesis_status,cooldown_until=excluded.cooldown_until,
             last_notified_fingerprint=COALESCE(excluded.last_notified_fingerprint,
                                                last_notified_fingerprint),
             last_notified_at=COALESCE(excluded.last_notified_at,last_notified_at),
             updated_at=excluded.updated_at""",
        (
            item["candidate_id"], str(item["ticker"]).upper(), item.get("issuer_id"),
            item.get("security_id"), item.get("event_id"), item["current_state"],
            item["decision"], item.get("idea_type"), item.get("primary_theme_id"),
            float(item.get("business_discovery_score") or 0),
            float(item.get("survivability_score") or 0),
            float(item.get("expectations_gap_score") or 0),
            (float(item["expectations_gap_score"])
             if item.get("expectations_gap_score") is not None else None),
            float(item.get("freshness_score") or 0),
            float(item.get("evidence_quality_score") or 0),
            float(item.get("portfolio_fit_score") or 0), item["thesis_fingerprint"],
            json.dumps(item.get("evidence_ids") or []),
            json.dumps(item.get("counterevidence_ids") or []),
            json.dumps(item.get("candidate_pack") or {}, ensure_ascii=False, default=str),
            json.dumps(item.get("discovery_review") or {}, ensure_ascii=False, default=str),
            json.dumps(item.get("theme_review") or {}, ensure_ascii=False, default=str),
            json.dumps(item.get("analyst_review") or {}, ensure_ascii=False, default=str),
            item.get("thesis_status", "NEW"), item.get("cooldown_until"),
            item.get("last_notified_fingerprint"), item.get("last_notified_at"),
            item.get("created_at") or now, now,
        ),
    )
    conn.commit()


def save_emerging_decision_revision(conn: sqlite3.Connection, *, candidate_id: str,
                                    ticker: str, observed_at: str,
                                    revision_version: str, reason: str,
                                    previous: dict[str, Any] | None,
                                    current: dict[str, Any]) -> None:
    payload = {"candidate_id": candidate_id, "ticker": ticker,
               "observed_at": observed_at, "revision_version": revision_version,
               "previous": previous, "current": current}
    fingerprint = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=True, default=str,
    ).encode("utf-8")).hexdigest()
    conn.execute(
        """INSERT OR IGNORE INTO emerging_decision_revisions(
             candidate_id,ticker,observed_at,revision_version,reason,
             previous_json,current_json,fingerprint) VALUES (?,?,?,?,?,?,?,?)""",
        (candidate_id, ticker.upper(), observed_at, revision_version, reason,
         json.dumps(previous, ensure_ascii=False, default=str) if previous else None,
         json.dumps(current, ensure_ascii=False, default=str), fingerprint),
    )
    conn.commit()


def emerging_candidate(conn: sqlite3.Connection, ticker: str) -> dict[str, Any] | None:
    row = conn.execute(
        "SELECT * FROM emerging_candidates WHERE ticker=? ORDER BY updated_at DESC LIMIT 1",
        (ticker.upper(),),
    ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["legacy_expectations_gap_score"] = item.get("expectations_gap_score")
    if "expectations_gap_score_v2" in item:
        item["expectations_gap_score"] = item.get("expectations_gap_score_v2")
    for source, target, default in (
        ("evidence_ids_json", "evidence_ids", []),
        ("counterevidence_ids_json", "counterevidence_ids", []),
        ("candidate_pack_json", "candidate_pack", {}),
        ("discovery_review_json", "discovery_review", {}),
        ("theme_review_json", "theme_review", {}),
        ("analyst_review_json", "analyst_review", {}),
    ):
        try:
            item[target] = json.loads(item.get(source) or json.dumps(default))
        except (TypeError, json.JSONDecodeError):
            item[target] = default
    return item


def emerging_candidates(conn: sqlite3.Connection, *, state: str | None = None,
                        limit: int = 100) -> list[dict[str, Any]]:
    sql = "SELECT ticker FROM emerging_candidates"
    params: list[Any] = []
    if state:
        sql += " WHERE current_state=?"
        params.append(state)
    sql += " ORDER BY updated_at DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return [item for row in conn.execute(sql, params).fetchall()
            if (item := emerging_candidate(conn, str(row["ticker"]))) is not None]


def retire_legacy_emerging_theme_fallbacks(conn: sqlite3.Connection, *,
                                           retired_at: str | None = None) -> list[str]:
    """Retire v1.0 taxonomy placeholders without deleting audit history.

    Older Emerging Discovery runs persisted an issuer classification as if it
    were a causal theme.  These rows have a deliberately unique placeholder
    thesis.  They must not remain active research themes after v1.1 starts.
    """
    rows = conn.execute(
        """SELECT theme_id FROM emerging_themes
             WHERE status='ACTIVE'
               AND thesis='Canonical issuer classification; causal theme requires deeper validation.'"""
    ).fetchall()
    theme_ids = [str(row["theme_id"]) for row in rows]
    if not theme_ids:
        return []
    placeholders = ",".join("?" for _ in theme_ids)
    conn.execute(
        f"UPDATE emerging_themes SET status='RETIRED_UNVALIDATED', updated_at=? "
        f"WHERE theme_id IN ({placeholders})",
        [retired_at or _now_utc(), *theme_ids],
    )
    conn.commit()
    return theme_ids


def save_emerging_state_transition(conn: sqlite3.Connection,
                                   item: dict[str, Any]) -> bool:
    cur = conn.execute(
        """INSERT OR IGNORE INTO emerging_state_history(
             candidate_id,ticker,previous_state,new_state,reason,as_of,
             evidence_ids_json,metadata_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            item["candidate_id"], str(item["ticker"]).upper(),
            item.get("previous_state"), item["new_state"], item["reason"],
            item["as_of"], json.dumps(item.get("evidence_ids") or []),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
            item["fingerprint"],
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def upsert_emerging_theme(conn: sqlite3.Connection, item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO emerging_themes(
             theme_id,name,thesis,causal_chain_json,structural_driver,bottleneck,
             key_metrics_json,bear_case,invalidation_json,maturity,crowding,
             confidence,evidence_ids_json,counterevidence_ids_json,status,
             first_seen_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(theme_id) DO UPDATE SET
             name=excluded.name,thesis=excluded.thesis,
             causal_chain_json=excluded.causal_chain_json,
             structural_driver=excluded.structural_driver,bottleneck=excluded.bottleneck,
             key_metrics_json=excluded.key_metrics_json,bear_case=excluded.bear_case,
             invalidation_json=excluded.invalidation_json,maturity=excluded.maturity,
             crowding=excluded.crowding,confidence=excluded.confidence,
             evidence_ids_json=excluded.evidence_ids_json,
             counterevidence_ids_json=excluded.counterevidence_ids_json,
             status=excluded.status,updated_at=excluded.updated_at""",
        (
            item["theme_id"], item["name"], item["thesis"],
            json.dumps(item.get("causal_chain") or []), item.get("structural_driver"),
            item.get("bottleneck"), json.dumps(item.get("key_metrics") or []),
            item.get("bear_case"), json.dumps(item.get("invalidation_conditions") or []),
            item["maturity"], float(item.get("crowding") or 0),
            float(item.get("confidence") or 0), json.dumps(item.get("evidence_ids") or []),
            json.dumps(item.get("counterevidence_ids") or []),
            item.get("status", "ACTIVE"), item.get("first_seen_at") or now, now,
        ),
    )
    conn.commit()


def upsert_emerging_theme_link(conn: sqlite3.Connection,
                               item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO emerging_theme_company_links(
             theme_id,issuer_id,ticker,relevance,confidence,evidence_ids_json,
             first_seen_at,updated_at) VALUES (?,?,?,?,?,?,?,?)
           ON CONFLICT(theme_id,issuer_id) DO UPDATE SET
             ticker=excluded.ticker,relevance=excluded.relevance,
             confidence=excluded.confidence,evidence_ids_json=excluded.evidence_ids_json,
             updated_at=excluded.updated_at""",
        (
            item["theme_id"], item["issuer_id"], str(item["ticker"]).upper(),
            float(item.get("relevance") or 0), float(item.get("confidence") or 0),
            json.dumps(item.get("evidence_ids") or []),
            item.get("first_seen_at") or now, now,
        ),
    )
    conn.commit()


def upsert_emerging_milestone(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> None:
    now = item.get("updated_at") or _now_utc()
    conn.execute(
        """INSERT INTO emerging_milestones(
             candidate_id,milestone_id,description,status,probability,expected_by,
             dependencies_json,evidence_ids_json,first_seen_at,updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(candidate_id,milestone_id) DO UPDATE SET
             description=excluded.description,status=excluded.status,
             probability=excluded.probability,expected_by=excluded.expected_by,
             dependencies_json=excluded.dependencies_json,
             evidence_ids_json=excluded.evidence_ids_json,updated_at=excluded.updated_at""",
        (
            item["candidate_id"], item["milestone_id"], item["description"],
            item["status"], float(item.get("probability") or 0),
            item.get("expected_by"), json.dumps(item.get("dependencies") or []),
            json.dumps(item.get("evidence_ids") or []),
            item.get("first_seen_at") or now, now,
        ),
    )
    conn.commit()


def save_emerging_milestone_history(conn: sqlite3.Connection,
                                    item: dict[str, Any]) -> bool:
    """Append only when a milestone's observable state actually changes."""
    material = {
        "candidate_id": item["candidate_id"],
        "milestone_id": item["milestone_id"],
        "status": item["status"],
        "probability": round(float(item.get("probability") or 0), 4),
        "expected_by": item.get("expected_by"),
        "evidence_ids": sorted(str(value) for value in
                               (item.get("evidence_ids") or [])),
    }
    fingerprint = hashlib.sha256(json.dumps(
        material, sort_keys=True, ensure_ascii=True, default=str,
    ).encode("utf-8")).hexdigest()
    cur = conn.execute(
        """INSERT OR IGNORE INTO emerging_milestone_history(
             candidate_id,milestone_id,observed_at,status,probability,
             expected_by,evidence_ids_json,fingerprint)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            item["candidate_id"], item["milestone_id"],
            item.get("observed_at") or item.get("updated_at") or _now_utc(),
            item["status"], float(item.get("probability") or 0),
            item.get("expected_by"), json.dumps(item.get("evidence_ids") or []),
            fingerprint,
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def emerging_lifecycle_context(conn: sqlite3.Connection, ticker: str) -> dict[str, Any]:
    candidate = emerging_candidate(conn, ticker)
    if not candidate:
        return {}
    milestones = [dict(row) for row in conn.execute(
        """SELECT * FROM emerging_milestones WHERE candidate_id=?
           ORDER BY status='PENDING' DESC,updated_at DESC""",
        (candidate["candidate_id"],),
    ).fetchall()]
    for row in milestones:
        row["dependencies"] = json.loads(row.get("dependencies_json") or "[]")
        row["evidence_ids"] = json.loads(row.get("evidence_ids_json") or "[]")
    return {
        "candidate_id": candidate["candidate_id"],
        "state": candidate["current_state"], "decision": candidate["decision"],
        "thesis_status": candidate["thesis_status"],
        "thesis": candidate["analyst_review"].get("thesis"),
        "falsification_conditions": candidate["analyst_review"].get(
            "falsification_conditions") or [],
        "milestones": milestones,
    }


def schedule_emerging_attribution(
        conn: sqlite3.Connection, *, candidate_id: str, ticker: str, as_of: str,
        thesis_fingerprint: str, baseline: dict[str, Any]) -> int:
    """Schedule one immutable checkpoint set per distinct thesis episode."""
    base = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
    inserted = 0
    for horizon in (30, 90, 180, 365):
        due = (base + timedelta(days=horizon)).isoformat(timespec="seconds")
        fingerprint = hashlib.sha256(
            f"{candidate_id}|{thesis_fingerprint}|{horizon}".encode("utf-8")
        ).hexdigest()
        cur = conn.execute(
            """INSERT OR IGNORE INTO emerging_attribution(
                 candidate_id,ticker,horizon_days,due_at,discovery_as_of,
                 baseline_price,baseline_market_as_of,original_decision,
                 original_state,original_thesis_status,thesis_fingerprint,
                 baseline_json,status,fingerprint)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                candidate_id, ticker.upper(), horizon, due, as_of,
                baseline.get("price"), baseline.get("market_as_of"),
                baseline.get("decision"), baseline.get("state"),
                baseline.get("thesis_status"), thesis_fingerprint,
                json.dumps(baseline, ensure_ascii=False, default=str),
                "PENDING", fingerprint,
            ),
        )
        inserted += int(cur.rowcount > 0)
    conn.commit()
    return inserted


def register_runtime_build(conn: sqlite3.Connection, item: dict[str, Any]) -> int:
    conn.execute(
        "UPDATE scheduler_runtime_builds SET status='STOPPED' WHERE process_role=? AND status='RUNNING'",
        (item["process_role"],),
    )
    cur = conn.execute(
        """INSERT INTO scheduler_runtime_builds
           (process_role,pid,build_id,started_at,heartbeat_at,config_hash,
            strategy_hash,versions_json,status) VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            item["process_role"], int(item["pid"]), item["build_id"], item["started_at"],
            item["started_at"], item["config_hash"], item["strategy_hash"],
            json.dumps(item.get("versions") or {}, ensure_ascii=False, default=str),
            item.get("status", "RUNNING"),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def heartbeat_runtime_build(conn: sqlite3.Connection, process_role: str,
                            *, at: str | None = None) -> None:
    conn.execute(
        """UPDATE scheduler_runtime_builds SET heartbeat_at=?
           WHERE id=(SELECT id FROM scheduler_runtime_builds
                     WHERE process_role=? AND status='RUNNING'
                     ORDER BY id DESC LIMIT 1)""",
        (at or _now_utc(), process_role),
    )
    conn.commit()


def upsert_scheduler_job_health(conn: sqlite3.Connection, job_name: str,
                                item: dict[str, Any]) -> None:
    conn.execute(
        """INSERT INTO scheduler_job_health
           (job_name,last_started_at,last_success_at,last_failure_at,last_error,
            tickers_scanned,candidates_found,documents_processed,agent_calls,
            telegram_sends,duration_ms,metadata_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(job_name) DO UPDATE SET
             last_started_at=COALESCE(excluded.last_started_at,last_started_at),
             last_success_at=COALESCE(excluded.last_success_at,last_success_at),
             last_failure_at=COALESCE(excluded.last_failure_at,last_failure_at),
             last_error=excluded.last_error,tickers_scanned=excluded.tickers_scanned,
             candidates_found=excluded.candidates_found,
             documents_processed=excluded.documents_processed,
             agent_calls=excluded.agent_calls,telegram_sends=excluded.telegram_sends,
             duration_ms=excluded.duration_ms,metadata_json=excluded.metadata_json""",
        (
            job_name, item.get("last_started_at"), item.get("last_success_at"),
            item.get("last_failure_at"), item.get("last_error"),
            int(item.get("tickers_scanned") or 0), int(item.get("candidates_found") or 0),
            int(item.get("documents_processed") or 0), int(item.get("agent_calls") or 0),
            int(item.get("telegram_sends") or 0), item.get("duration_ms"),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()


def save_opportunity_provider_health(conn: sqlite3.Connection,
                                     item: dict[str, Any]) -> int:
    cur = conn.execute(
        """INSERT INTO opportunity_provider_health
           (created_at,provider,capability,status,requests,successes,timeouts,
            forbidden,rate_limited,empty_results,fallbacks,latency_ms,
            unique_tickers,metadata_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item.get("created_at") or _now_utc(), item["provider"], item["capability"],
            item["status"], int(item.get("requests") or 0),
            int(item.get("successes") or 0), int(item.get("timeouts") or 0),
            int(item.get("forbidden") or 0), int(item.get("rate_limited") or 0),
            int(item.get("empty_results") or 0), int(item.get("fallbacks") or 0),
            item.get("latency_ms"), int(item.get("unique_tickers") or 0),
            json.dumps(item.get("metadata") or {}, ensure_ascii=False, default=str),
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def save_quality_lifecycle_event(conn: sqlite3.Connection,
                                 item: dict[str, Any]) -> bool:
    """Append one deduplicated observation without mutating its source row."""
    cur = conn.execute(
        """INSERT OR IGNORE INTO quality_lifecycle_events(
             created_at,observed_at,mode,entity_type,entity_id,ticker,
             lifecycle_state,state_version,source_table,source_fingerprint,payload_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item.get("created_at") or _now_utc(), item["observed_at"],
            str(item["mode"]).upper(), item["entity_type"], str(item["entity_id"]),
            str(item.get("ticker") or "").upper() or None, item["lifecycle_state"],
            item.get("state_version", "quality_lifecycle_v1"), item["source_table"],
            item["source_fingerprint"],
            json.dumps(item.get("payload") or {}, ensure_ascii=False, default=str,
                       sort_keys=True),
        ),
    )
    conn.commit()
    return cur.rowcount > 0


def save_quality_evaluation_case(conn: sqlite3.Connection,
                                 item: dict[str, Any]) -> tuple[str, bool]:
    """Persist one immutable source-version case; duplicates remain one case."""
    case_id = str(item["case_id"])
    created = item.get("created_at") or _now_utc()
    cur = conn.execute(
        """INSERT OR IGNORE INTO quality_evaluation_cases(
             case_id,created_at,updated_at,mode,case_type,entity_type,entity_id,
             ticker,status,severity,terminal,measurement_quality,classification,
             source_as_of,due_at,source_fingerprint,metrics_json,evidence_json,
             agent_trace_json)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            case_id, created, item.get("updated_at") or created,
            str(item["mode"]).upper(), item["case_type"], item["entity_type"],
            str(item["entity_id"]), str(item.get("ticker") or "").upper() or None,
            item.get("status", "PENDING"), item.get("severity", "LOW"),
            int(bool(item.get("terminal"))),
            item.get("measurement_quality", "UNAVAILABLE"), item["classification"],
            item.get("source_as_of"), item.get("due_at"), item["source_fingerprint"],
            json.dumps(item.get("metrics") or {}, ensure_ascii=False, default=str,
                       sort_keys=True),
            json.dumps(item.get("evidence") or {}, ensure_ascii=False, default=str,
                       sort_keys=True),
            json.dumps(item.get("agent_trace") or {}, ensure_ascii=False, default=str,
                       sort_keys=True),
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT case_id FROM quality_evaluation_cases WHERE source_fingerprint=?",
        (item["source_fingerprint"],),
    ).fetchone()
    return str(row["case_id"] if row else case_id), cur.rowcount > 0


def quality_cases(conn: sqlite3.Connection, *, mode: str | None = None,
                  status: str | None = None, since: str | None = None,
                  limit: int = 200) -> list[sqlite3.Row]:
    sql = "SELECT * FROM quality_evaluation_cases WHERE 1=1"
    params: list[Any] = []
    if mode:
        sql += " AND mode=?"
        params.append(mode.upper())
    if status:
        sql += " AND status=?"
        params.append(status.upper())
    if since:
        sql += " AND created_at>=?"
        params.append(since)
    sql += " ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 " \
           "WHEN 'MEDIUM' THEN 3 ELSE 4 END, created_at ASC LIMIT ?"
    params.append(max(int(limit), 1))
    return conn.execute(sql, params).fetchall()


def quality_pending_case_count(conn: sqlite3.Connection, mode: str | None = None) -> int:
    sql = "SELECT COUNT(*) AS n FROM quality_evaluation_cases WHERE status IN ('PENDING','RETRY')"
    params: list[Any] = []
    if mode:
        sql += " AND mode=?"
        params.append(mode.upper())
    return int(conn.execute(sql, params).fetchone()["n"] or 0)


def mark_quality_cases_reported(conn: sqlite3.Connection, case_ids: Iterable[str],
                                report_id: str, *, processed_at: str | None = None,
                                commit: bool = True) -> int:
    ids = [str(value) for value in case_ids]
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    cur = conn.execute(
        f"""UPDATE quality_evaluation_cases
               SET status='ANALYZED',report_id=?,processed_at=?,updated_at=?
             WHERE case_id IN ({placeholders}) AND status='PENDING'""",
        [report_id, processed_at or _now_utc(), _now_utc(), *ids],
    )
    if commit:
        conn.commit()
    return int(cur.rowcount)


def save_quality_mode_report(conn: sqlite3.Connection,
                             item: dict[str, Any], *, commit: bool = True) -> tuple[str, bool]:
    report_id = str(item["report_id"])
    cur = conn.execute(
        """INSERT OR IGNORE INTO quality_mode_reports(
             report_id,created_at,period_start,period_end,mode,status,case_count,
             terminal_count,severity,summary,findings_json,positives_json,
             data_gaps_json,metrics_json,source_agent_run_id,fingerprint,
             telegram_sent,last_sent_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            report_id, item.get("created_at") or _now_utc(), item["period_start"],
            item["period_end"], str(item["mode"]).upper(), item["status"],
            int(item.get("case_count") or 0), int(item.get("terminal_count") or 0),
            item.get("severity", "LOW"), item.get("summary") or "",
            json.dumps(item.get("findings") or [], ensure_ascii=False, default=str),
            json.dumps(item.get("positives") or [], ensure_ascii=False, default=str),
            json.dumps(item.get("data_gaps") or [], ensure_ascii=False, default=str),
            json.dumps(item.get("metrics") or {}, ensure_ascii=False, default=str,
                       sort_keys=True),
            item.get("source_agent_run_id"), item["fingerprint"],
            int(bool(item.get("telegram_sent"))), item.get("last_sent_at"),
        ),
    )
    if commit:
        conn.commit()
    row = conn.execute(
        "SELECT report_id FROM quality_mode_reports WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    return str(row["report_id"] if row else report_id), cur.rowcount > 0


def quality_reports(conn: sqlite3.Connection, *, mode: str | None = None,
                    since: str | None = None, limit: int = 100) -> list[sqlite3.Row]:
    sql = "SELECT * FROM quality_mode_reports WHERE 1=1"
    params: list[Any] = []
    if mode:
        sql += " AND mode=?"
        params.append(mode.upper())
    if since:
        sql += " AND created_at>=?"
        params.append(since)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return conn.execute(sql, params).fetchall()


def mark_quality_report_sent(conn: sqlite3.Connection, report_id: str,
                             *, sent_at: str | None = None) -> None:
    conn.execute(
        "UPDATE quality_mode_reports SET telegram_sent=1,last_sent_at=? WHERE report_id=?",
        (sent_at or _now_utc(), report_id),
    )
    conn.commit()


def save_improvement_proposal(conn: sqlite3.Connection,
                              item: dict[str, Any]) -> tuple[str, bool]:
    proposal_id = str(item["proposal_id"])
    now = item.get("updated_at") or _now_utc()
    cur = conn.execute(
        """INSERT OR IGNORE INTO improvement_proposals(
             proposal_id,created_at,updated_at,mode,proposal_type,severity,status,
             confidence,sample_size,recurrence_count,first_seen,last_seen,title,
             observed_behavior,expected_behavior,root_cause,proposed_change,
             explicit_non_goals_json,evidence_ids_json,source_case_ids_json,
             source_report_ids_json,suspected_modules_json,safety_impact,
             expected_metric_change,required_tests_json,replay_cases_json,
             rollback_plan,validation_window,developer_prompt,do_not_auto_apply,
             fingerprint,telegram_sent,last_sent_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            proposal_id, item.get("created_at") or now, now,
            str(item["mode"]).upper(), item["proposal_type"], item["severity"],
            item.get("status", "NEW"), float(item.get("confidence") or 0),
            int(item.get("sample_size") or 0), int(item.get("recurrence_count") or 0),
            item.get("first_seen"), item.get("last_seen"), item["title"],
            item["observed_behavior"], item["expected_behavior"], item["root_cause"],
            item["proposed_change"],
            json.dumps(item.get("explicit_non_goals") or [], ensure_ascii=False),
            json.dumps(item.get("evidence_ids") or [], ensure_ascii=False),
            json.dumps(item.get("source_case_ids") or [], ensure_ascii=False),
            json.dumps(item.get("source_report_ids") or [], ensure_ascii=False),
            json.dumps(item.get("suspected_modules") or [], ensure_ascii=False),
            item.get("safety_impact"), item.get("expected_metric_change"),
            json.dumps(item.get("required_tests") or [], ensure_ascii=False),
            json.dumps(item.get("replay_cases") or [], ensure_ascii=False),
            item.get("rollback_plan"), item.get("validation_window"),
            item["developer_prompt"], 1, item["fingerprint"],
            int(bool(item.get("telegram_sent"))), item.get("last_sent_at"),
        ),
    )
    if cur.rowcount == 0:
        conn.execute(
            """UPDATE improvement_proposals
                  SET updated_at=?,last_seen=COALESCE(?,last_seen),
                      recurrence_count=MAX(recurrence_count,?),
                      confidence=MAX(confidence,?)
                WHERE fingerprint=?""",
            (now, item.get("last_seen"), int(item.get("recurrence_count") or 0),
             float(item.get("confidence") or 0), item["fingerprint"]),
        )
    conn.commit()
    row = conn.execute(
        "SELECT proposal_id FROM improvement_proposals WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    return str(row["proposal_id"] if row else proposal_id), cur.rowcount > 0


def improvement_proposals(conn: sqlite3.Connection, *, status: str | None = None,
                          limit: int = 100) -> list[sqlite3.Row]:
    sql = "SELECT * FROM improvement_proposals"
    params: list[Any] = []
    if status:
        sql += " WHERE status=?"
        params.append(status.upper())
    sql += " ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 " \
           "WHEN 'MEDIUM' THEN 3 ELSE 4 END, updated_at DESC LIMIT ?"
    params.append(max(int(limit), 1))
    return conn.execute(sql, params).fetchall()


def improvement_proposal(conn: sqlite3.Connection,
                         proposal_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM improvement_proposals WHERE proposal_id=?", (proposal_id,)
    ).fetchone()


def set_improvement_proposal_status(conn: sqlite3.Connection, proposal_id: str,
                                    status: str) -> bool:
    allowed = {
        "NEW", "ACKNOWLEDGED", "APPROVED_FOR_DEVELOPMENT", "IMPLEMENTED",
        "VALIDATING", "CLOSED", "REJECTED", "DUPLICATE",
        "INSUFFICIENT_EVIDENCE", "ROLLED_BACK",
    }
    normalized = status.upper()
    if normalized not in allowed:
        raise ValueError(f"invalid improvement proposal status: {status}")
    cur = conn.execute(
        "UPDATE improvement_proposals SET status=?,updated_at=? WHERE proposal_id=?",
        (normalized, _now_utc(), proposal_id),
    )
    conn.commit()
    return cur.rowcount > 0


def mark_improvement_proposal_sent(conn: sqlite3.Connection, proposal_id: str,
                                   *, sent_at: str | None = None) -> None:
    conn.execute(
        """UPDATE improvement_proposals
              SET telegram_sent=1,last_sent_at=?,updated_at=?
            WHERE proposal_id=?""",
        (sent_at or _now_utc(), _now_utc(), proposal_id),
    )
    conn.commit()


def save_proposal_validation_run(conn: sqlite3.Connection,
                                 item: dict[str, Any]) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO proposal_validation_runs(
             proposal_id,created_at,build_id,period_start,period_end,status,verdict,
             before_metrics_json,after_metrics_json,regressions_json,notes,
             automatic_trades,fingerprint)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            item["proposal_id"], item.get("created_at") or _now_utc(),
            item.get("build_id"), item.get("period_start"), item.get("period_end"),
            item["status"], item["verdict"],
            json.dumps(item.get("before_metrics") or {}, ensure_ascii=False),
            json.dumps(item.get("after_metrics") or {}, ensure_ascii=False),
            json.dumps(item.get("regressions") or [], ensure_ascii=False),
            item.get("notes"), 0, item["fingerprint"],
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM proposal_validation_runs WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    return int(row["id"] if row else 0), cur.rowcount > 0


def save_quality_integrity_alert(conn: sqlite3.Connection,
                                 item: dict[str, Any]) -> tuple[int, bool]:
    cur = conn.execute(
        """INSERT OR IGNORE INTO quality_integrity_alerts(
             created_at,mode,severity,title,message,source_case_id,status,
             fingerprint,telegram_sent,sent_at)
           VALUES (?,?,?,?,?,?, 'OPEN', ?,0,NULL)""",
        (
            item.get("created_at") or _now_utc(), str(item["mode"]).upper(),
            item["severity"], item["title"], item["message"],
            item.get("source_case_id"), item["fingerprint"],
        ),
    )
    conn.commit()
    row = conn.execute(
        "SELECT id FROM quality_integrity_alerts WHERE fingerprint=?",
        (item["fingerprint"],),
    ).fetchone()
    return int(row["id"] if row else 0), cur.rowcount > 0


def unsent_quality_integrity_alerts(conn: sqlite3.Connection,
                                    limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        """SELECT * FROM quality_integrity_alerts
             WHERE telegram_sent=0 AND status='OPEN'
             ORDER BY CASE severity WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2 ELSE 3 END,
                      created_at ASC LIMIT ?""",
        (max(int(limit), 1),),
    ).fetchall()


def mark_quality_integrity_alert_sent(conn: sqlite3.Connection, alert_id: int,
                                      *, sent_at: str | None = None) -> None:
    conn.execute(
        "UPDATE quality_integrity_alerts SET telegram_sent=1,sent_at=? WHERE id=?",
        (sent_at or _now_utc(), int(alert_id)),
    )
    conn.commit()
