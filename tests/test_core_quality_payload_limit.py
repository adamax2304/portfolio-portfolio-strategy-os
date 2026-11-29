from app.config import Config
from services import quality_reporting


def test_oversized_core_case_does_not_starve_smaller_cases(monkeypatch):
    cfg = Config(load_env=False)
    cfg.quality_oversight_cfg["max_payload_chars"] = 1000
    monkeypatch.setattr(quality_reporting, "_case_payload", lambda row: dict(row))
    rows = [
        {"case_id": "large", "severity": "HIGH", "evidence": "x" * 2000},
        {"case_id": "small", "severity": "HIGH", "evidence": "grounded"},
    ]
    selected = quality_reporting._bounded_cases(cfg, rows, "CORE", "NORMAL")
    assert [row["case_id"] for row in selected] == ["small"]
    assert rows[0]["evidence"] == "x" * 2000
