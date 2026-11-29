from app import main
from app.config import Config
from services import db, mexc_spec_routine, prices


def test_chat_research_config_disables_runtime_llm_without_mutating_live_config():
    cfg = Config(load_env=False)
    cfg.openrouter_api_key = "live-key"
    cfg.llm_provider = "openrouter"
    cfg.strategy.setdefault("agent_system", {})["enabled"] = True
    cfg.strategy["agent_system"]["active_agents"] = {"research_agent": True}

    chat_cfg = main._chat_research_cfg(cfg)

    assert chat_cfg is not cfg
    assert chat_cfg.strategy is not cfg.strategy
    assert chat_cfg.openrouter_api_key == ""
    assert chat_cfg.llm_provider == ""
    assert chat_cfg.agent_system_cfg["enabled"] is False
    assert chat_cfg.agent_system_cfg["active_agents"] == {"research_agent": False}
    assert cfg.openrouter_api_key == "live-key"
    assert cfg.llm_provider == "openrouter"
    assert cfg.agent_system_cfg["enabled"] is True
    assert cfg.agent_system_cfg["active_agents"] == {"research_agent": True}


def test_manual_chat_research_commands_are_registered(monkeypatch):
    called: list[str] = []
    monkeypatch.setattr(main, "cmd_manual_momentum_research", lambda cfg: called.append("momentum"))
    monkeypatch.setattr(main, "cmd_manual_swing_research", lambda cfg: called.append("swing"))

    assert main.main(["manual-momentum-research"]) == 0
    assert main.main(["manual-swing-research"]) == 0
    assert called == ["momentum", "swing"]


def test_manual_momentum_research_prints_research_pending_shortlist(monkeypatch, capsys):
    """Manual chat prep must expose high-recall observations after WARM became internal-only."""
    class _Conn:
        def close(self):
            return None

    class _Provider:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main, "_memory_research_connection", lambda cfg: _Conn())
    monkeypatch.setattr(db, "init_db", lambda conn: None)
    monkeypatch.setattr(prices, "PriceProvider", _Provider)
    monkeypatch.setattr(mexc_spec_routine, "run_opening", lambda *args, **kwargs: {
        "tickers_scanned": 317,
        "candidates_built": 1,
        "news_items": 2,
        "news_gate": {"classification_status": "DISABLED"},
        "warm_watched": [],
        "research_pending": [{
            "ticker": "MEXC:TESTSTOCK_USDT", "direction": "long",
            "setup": "MEXC Off-session Breakout", "score": 61.0,
            "entry": 10.2, "stop": 9.8,
        }],
    })

    main.cmd_manual_momentum_research(Config(load_env=False))

    output = capsys.readouterr().out
    assert "chat review shortlist=1" in output
    assert "MEXC:TESTSTOCK_USDT: LONG MEXC Off-session Breakout" in output
    assert "entry=10.2 stop=9.8" in output


def test_production_spec_scan_alias_preserves_explicit_autonomous_mode(monkeypatch):
    received: dict[str, object] = {}
    monkeypatch.setattr(
        main,
        "cmd_manual_spec_scan",
        lambda cfg, *, arm_watches, send: received.update(
            {"arm_watches": arm_watches, "send": send}
        ),
    )

    assert main.main(["production-spec-scan", "--arm-watches", "--no-send"]) == 0
    assert received == {"arm_watches": True, "send": False}
