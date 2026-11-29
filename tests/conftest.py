"""Global test isolation from live credentials in the local .env file."""
import pytest


@pytest.fixture(autouse=True)
def _isolate_live_llm_credentials(monkeypatch):
    # A whitespace value is present, so python-dotenv will not replace it, and
    # Config strips it to an empty key. Individual API tests set their own fake.
    monkeypatch.setenv("OPENROUTER_API_KEY", " ")
    monkeypatch.setenv("ANTHROPIC_API_KEY", " ")
    monkeypatch.setenv("FINNHUB_API_KEY", " ")
