from datetime import datetime, timedelta, timezone

from services import db, expectation_change, llm_router, opportunity_universe, routine


def test_market_event_inbox_uses_local_receipt_and_utc_discovery_cutoff():
    now = datetime.now(timezone.utc).replace(microsecond=0)
    with db.connect(":memory:") as conn:
        db.init_db(conn)
        db.upsert_global_discovery_security(conn, {
            "canonical_id": "NASDAQ:TEST", "ticker": "TEST", "company_name": "Test Inc",
            "exchange": "NASDAQ", "country": "US", "security_type": "equity",
            "issuer_id": "test", "source": "fixture", "last_verified": now.isoformat(),
            "eligibility_status": "ELIGIBLE", "metadata": {},
        })
        event = {
            "occurred_at": (now - timedelta(minutes=1)).isoformat(), "ticker": "TEST",
            "event_kind": "news", "event_type": "earnings", "source": "fixture",
            "severity": "medium", "gate_status": "eligible", "modes_json": "[]",
            "fingerprint": "new-event",
        }
        db.save_market_event(conn, event)
        db.save_market_event(conn, dict(event, fingerprint="historical",
                                        gate_status="historical_context"))
        db.save_market_event(conn, dict(event, fingerprint="future",
                                        occurred_at=(now + timedelta(hours=1)).isoformat()))
        result = opportunity_universe.ingest_changed_pool(
            conn, as_of=now + timedelta(seconds=10),
        )
        assert result["inserted"] == 1
        assert result["tickers"] == ["TEST"]
        assert opportunity_universe.ingest_changed_pool(
            conn, as_of=now + timedelta(seconds=10),
        )["inserted"] == 0


def test_estimates_recovery_uses_recent_numeric_forecasts_only():
    now = datetime.now(timezone.utc).replace(microsecond=0)
    with db.connect(":memory:") as conn:
        db.init_db(conn)
        snapshot = {"created_at": (now - timedelta(seconds=1)).isoformat(),
                    "ticker": "ABC", "source": "fixture"}
        for i, ago, eps in [(1, 12, 5.0), (2, 0, None)]:
            db.save_opportunity_estimate_snapshot(conn, dict(
                snapshot, snapshot_date=(now.date() - timedelta(days=ago)).isoformat(),
                fy1_eps_mean=eps, fingerprint=str(i),
            ))
        assert routine._opportunity_estimates_due(conn, "ABC", as_of=now)
        db.save_opportunity_estimate_snapshot(conn, dict(
            snapshot, snapshot_date=now.isoformat(), fy1_eps_mean=6.0,
            fingerprint="fresh",
        ))
        assert not routine._opportunity_estimates_due(conn, "ABC", as_of=now)
        assert routine._opportunity_estimates_due(conn, "XYZ", as_of=now)


def test_estimate_history_reuses_same_day_without_leaking_future_rows():
    now = datetime(2026, 11, 24, 16, tzinfo=timezone.utc)
    with db.connect(":memory:") as conn:
        db.init_db(conn)
        for key, snapshot_at, created_at in (
            ("prior", now - timedelta(days=7), now - timedelta(days=6)),
            ("today", now - timedelta(minutes=5), now - timedelta(minutes=2)),
            ("future_created", now - timedelta(minutes=1), now + timedelta(minutes=2)),
            ("future_snapshot", now + timedelta(minutes=1), now - timedelta(minutes=1)),
        ):
            db.save_opportunity_estimate_snapshot(conn, {
                "ticker": "ABC", "snapshot_date": snapshot_at.isoformat(),
                "created_at": created_at.isoformat(), "fy1_eps_mean": 1.2,
                "source": "fixture", "fingerprint": key,
            })
        rows = expectation_change._estimate_history_as_of(conn, "ABC", now)
        assert [r["fingerprint"] for r in rows] == ["today", "prior"]


def test_opportunity_reviewer_reserves_completion_tokens_without_disabling_reasoning():
    assert llm_router.reasoning_for_tier(
        llm_router.LLMTier.REVIEW, task_type="opportunity_catalyst_valuation",
    ) == {"enabled": True, "effort": "low", "exclude": True}
    assert llm_router.reasoning_for_tier(
        llm_router.LLMTier.REVIEW, task_type="trade_signal_review",
    )["effort"] == "low"
    assert llm_router.reasoning_for_tier(
        llm_router.LLMTier.REVIEW, task_type="financial_research_synthesis",
    )["effort"] == "medium"
