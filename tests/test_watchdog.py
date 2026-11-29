"""services/watchdog.py — process detection + heal-on-missing logic. All OS
interaction (psutil.process_iter, subprocess.Popen) is monkeypatched; no
test ever touches a real process or the real project logs/ directory."""
import subprocess

import pytest

from app.config import PROJECT_ROOT
from services import watchdog


@pytest.fixture(autouse=True)
def _healthy_scheduler_heartbeat(monkeypatch):
    """Keep process-supervision tests independent from the real runtime DB."""
    monkeypatch.setattr(watchdog, "scheduler_heartbeat_state",
                        lambda **_: {"healthy": True, "reason": "ok"})
    monkeypatch.setattr(watchdog, "active_scheduler_runtime_pid", lambda: None)


class _FakeProc:
    def __init__(self, pid, cmdline, *, ppid=0, cwd=None, exe=None):
        self.info = {
            "pid": pid, "ppid": ppid, "cmdline": cmdline,
            "cwd": cwd, "exe": exe,
        }


def _venv_cmdline(service: str) -> list[str]:
    return [str(PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"), "-m", "app.main", service]


# --- _matches_service / is_running --------------------------------------------
def test_matches_service_true_for_this_projects_process():
    cmdline = _venv_cmdline("bot")
    assert watchdog._matches_service(cmdline, "bot") is True


def test_matches_service_false_for_wrong_service_name():
    cmdline = _venv_cmdline("bot")
    assert watchdog._matches_service(cmdline, "schedule") is False


def test_matches_service_false_for_different_project():
    cmdline = ["C:\\some\\other\\project\\.venv\\Scripts\\python.exe", "-m", "app.main", "bot"]
    assert watchdog._matches_service(cmdline, "bot") is False


def test_matches_service_false_for_none_cmdline():
    """psutil can return cmdline=None/[] for a process it can't fully
    introspect (e.g. a protected system process) — must not crash."""
    assert watchdog._matches_service(None, "bot") is False
    assert watchdog._matches_service([], "bot") is False


def test_matches_service_accepts_project_working_directory_without_path_in_command():
    """Manual `python -m app.main schedule` must not look missing."""
    cmdline = ["C:\\Python312\\pythonw.exe", "-u", "-m", "app.main", "schedule"]
    assert watchdog._matches_service(cmdline, "schedule", cwd=str(PROJECT_ROOT)) is True


def test_is_running_finds_matching_pid(monkeypatch):
    procs = [
        _FakeProc(111, ["C:\\Windows\\System32\\svchost.exe"]),
        _FakeProc(222, _venv_cmdline("schedule")),
        _FakeProc(333, _venv_cmdline("bot")),
    ]
    monkeypatch.setattr(watchdog.psutil, "process_iter", lambda attrs: iter(procs))
    assert watchdog.is_running("bot") == 333
    assert watchdog.is_running("schedule") == 222
    assert watchdog.is_running("telegram-listen") is None


def test_is_running_skips_processes_that_raise(monkeypatch):
    """A process can exit between process_iter() enumerating it and .info
    being read (psutil.NoSuchProcess) — must not crash the whole scan."""
    class _RaisingProc:
        @property
        def info(self):
            raise watchdog.psutil.NoSuchProcess(999)

    procs = [_RaisingProc(), _FakeProc(444, _venv_cmdline("bot"))]
    monkeypatch.setattr(watchdog.psutil, "process_iter", lambda attrs: iter(procs))
    assert watchdog.is_running("bot") == 444


def test_is_running_ignores_a_matching_multiprocessing_child(monkeypatch):
    parent = _FakeProc(222, _venv_cmdline("schedule"))
    child = _FakeProc(333, ["C:\\Python312\\pythonw.exe", "-u", "-m", "app.main", "schedule"],
                      ppid=222, cwd=str(PROJECT_ROOT))
    monkeypatch.setattr(watchdog.psutil, "process_iter", lambda attrs: iter([child, parent]))
    assert watchdog.is_running("schedule") == 222


# --- launch ---------------------------------------------------------------------
def test_launch_invokes_pythonw_with_correct_args_and_cwd(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    captured = {}

    class _FakePopen:
        def __init__(self, args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            self.pid = 5555

    monkeypatch.setattr(watchdog.subprocess, "Popen", _FakePopen)

    pid = watchdog.launch("telegram-listen")

    assert pid == 5555
    assert captured["args"] == [
        str(PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"),
        "-u", "-m", "app.main", "telegram-listen",
    ]
    assert captured["kwargs"]["cwd"] == str(PROJECT_ROOT)
    assert (tmp_path / "logs" / "telegram-listen.log").exists()   # log file created + opened


def test_launch_appends_to_existing_log(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "bot.log").write_text("previous run\n", encoding="utf-8")

    class _FakePopen:
        def __init__(self, args, **kwargs):
            self.pid = 1

    monkeypatch.setattr(watchdog.subprocess, "Popen", _FakePopen)
    watchdog.launch("bot")

    assert (tmp_path / "logs" / "bot.log").read_text(encoding="utf-8").startswith("previous run\n")


# --- run_check --------------------------------------------------------------------
def test_run_check_leaves_already_running_services_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(watchdog, "is_running", lambda service: 1)
    launched = []
    monkeypatch.setattr(watchdog, "launch", lambda service: launched.append(service) or 999)

    results = watchdog.run_check()

    assert launched == []
    assert all(r["status"] == "already_running" for r in results.values())
    assert set(results) == set(watchdog.SERVICES)


def test_run_check_restarts_only_missing_services(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    running = {"bot": 100, "schedule": None, "telegram-listen": 300}
    monkeypatch.setattr(watchdog, "is_running", lambda service: running[service])
    launched = []

    def _fake_launch(service):
        launched.append(service)
        return 12345
    monkeypatch.setattr(watchdog, "launch", _fake_launch)

    results = watchdog.run_check()

    assert launched == ["schedule"]
    assert results["bot"] == {"status": "already_running", "pid": 100}
    assert results["schedule"] == {"status": "restarted", "pid": 12345}
    assert results["telegram-listen"] == {"status": "already_running", "pid": 300}


def test_run_check_restarts_a_live_but_stale_scheduler(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    running = {"bot": 100, "schedule": 200, "telegram-listen": 300}
    monkeypatch.setattr(watchdog, "is_running", lambda service: running[service])
    monkeypatch.setattr(watchdog, "scheduler_heartbeat_state", lambda **_: {
        "healthy": False, "reason": "heartbeat_stale", "age_seconds": 3600,
    })
    terminated = []
    monkeypatch.setattr(watchdog, "terminate", lambda pid: terminated.append(pid))
    monkeypatch.setattr(watchdog, "launch", lambda service: 999)

    results = watchdog.run_check()

    assert terminated == [200]
    assert results["schedule"] == {
        "status": "restarted_stale", "pid": 999, "reason": "heartbeat_stale",
    }


def test_run_check_prefers_live_runtime_pid_over_launcher_wrapper(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(
        watchdog, "is_running",
        lambda service: {"bot": 100, "schedule": 200, "telegram-listen": 300}[service],
    )
    monkeypatch.setattr(watchdog, "active_scheduler_runtime_pid", lambda: 201)
    observed = []
    monkeypatch.setattr(
        watchdog, "scheduler_heartbeat_state",
        lambda **kwargs: observed.append(kwargs) or {"healthy": True, "reason": "ok"},
    )

    results = watchdog.run_check()

    assert results["schedule"] == {"status": "already_running", "pid": 201}
    assert observed == [{"expected_pid": 201}]


def test_run_check_one_service_erroring_does_not_stop_the_others(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")

    def _is_running(service):
        if service == "schedule":
            raise OSError("simulated failure enumerating processes")
        return None

    monkeypatch.setattr(watchdog, "is_running", _is_running)
    launched = []
    monkeypatch.setattr(watchdog, "launch", lambda service: launched.append(service) or 1)

    results = watchdog.run_check()

    assert results["schedule"]["status"] == "error"
    assert "simulated failure" in results["schedule"]["error"]
    assert results["bot"]["status"] == "restarted"           # other services still processed
    assert results["telegram-listen"]["status"] == "restarted"
    assert set(launched) == {"bot", "telegram-listen"}


def test_run_check_writes_log_file(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(watchdog, "is_running", lambda service: 1)
    watchdog.run_check()
    assert (tmp_path / "logs" / "watchdog.log").exists()


def test_run_check_always_logs_a_summary_even_when_all_healthy(monkeypatch, tmp_path):
    """A healthy run must still leave a visible trail — otherwise silence in
    the log is indistinguishable from the watchdog itself no longer firing,
    which is exactly the blind spot this feature exists to close."""
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(watchdog, "is_running", lambda service: 1)
    watchdog.run_check()
    log_text = (tmp_path / "logs" / "watchdog.log").read_text(encoding="utf-8")
    assert "check complete" in log_text
    assert "bot=already_running" in log_text


def test_run_check_redacts_telegram_tokens_from_existing_logs(monkeypatch, tmp_path):
    monkeypatch.setattr(watchdog, "LOG_DIR", tmp_path / "logs")
    watchdog.LOG_DIR.mkdir()
    bot_log = watchdog.LOG_DIR / "bot.log"
    bot_log.write_text(
        "POST https://api.telegram.org/bot123456:ABC_def-token/getMe\x00\x00\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(watchdog, "is_running", lambda service: 1)
    watchdog.run_check()
    text = bot_log.read_text(encoding="utf-8")
    assert "ABC_def-token" not in text
    assert "\x00" not in text
    assert "bot<redacted>/getMe" in text
