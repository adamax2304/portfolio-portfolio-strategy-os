"""Self-healing, non-elevated supervisor for this project's long-running
background services (bot, schedule, telegram-listen) — survives reboot,
needs no admin/UAC (mirrors the same pattern already used by this machine's
other trading-bot projects, e.g. PolyWatchdog_NR_auto).

run_check() does ONE detect-and-heal pass: for each service, check whether a
matching process is already alive (full command-line match — this project's
root path + `app.main <service>` — never a bare PID, which risks the classic
PID-reuse trap where a PID gets recycled by an unrelated process); launch a
fresh, fully detached instance for anything missing.

This module is NOT a long-running loop itself — it's meant to be invoked
periodically by an external scheduler (Task Scheduler's own LogonTrigger +
a repeating TimeTrigger; see scripts/register_watchdog_task.ps1). That
sidesteps the "who watches the watchdog" problem: there's no second process
to babysit, just one quick pass that exits when done, re-triggered
independently by Windows itself.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

import psutil

from app.config import Config, PROJECT_ROOT
from services import db, runtime_identity

log = logging.getLogger("watchdog")

LOG_DIR = PROJECT_ROOT / "logs"

SERVICES: list[str] = ["bot", "schedule", "telegram-listen"]
_TELEGRAM_TOKEN_RE = re.compile(r"bot\d{5,}:[A-Za-z0-9_-]+")
SCHEDULER_HEARTBEAT_MAX_AGE_SECONDS = 15 * 60


def _redact_existing_service_logs() -> None:
    """Remove Telegram bot tokens written by older INFO-level httpx logs."""
    if not LOG_DIR.exists():
        return
    for path in LOG_DIR.glob("*.log"):
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            redacted = _TELEGRAM_TOKEN_RE.sub("bot<redacted>", text).replace("\x00", "")
            if redacted != text:
                path.write_text(redacted, encoding="utf-8")
        except OSError:
            log.exception("failed to redact secrets from %s", path)


def _configure_logging() -> None:
    """Always (re)points the handler at the CURRENT LOG_DIR rather than
    configuring once and skipping — `log` is a module-level, process-wide
    logger, and a one-time guard would leave it stuck on a stale path across
    repeated calls in the same process (every test in this suite, or any
    future caller that invokes run_check() more than once)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    log.setLevel(logging.INFO)
    handler = logging.FileHandler(LOG_DIR / "watchdog.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(handler)


def _path_is_within_project(value: str | None) -> bool:
    """Whether a process path is this project or one of its children."""
    if not value:
        return False
    try:
        project = os.path.normcase(os.path.normpath(str(PROJECT_ROOT)))
        candidate = os.path.normcase(os.path.normpath(str(value)))
        return os.path.commonpath([project, candidate]) == project
    except (TypeError, ValueError):
        return False


def _matches_service(cmdline: list[str] | None, service: str, *,
                     cwd: str | None = None, exe: str | None = None) -> bool:
    """True if `cmdline` (psutil Process.cmdline()) is THIS project's
    `app.main <service>` — the same signal a human would check by hand
    (`Get-CimInstance Win32_Process | Where CommandLine -like
    '*portfolio-strategy-os*' -and CommandLine -match 'app\\.main
    <service>'`), matched on the full command line text, not a bare PID."""
    if not cmdline:
        return False
    joined = " ".join(cmdline)
    if f"app.main {service}" not in joined:
        return False
    # A normal `python -m app.main schedule` command line contains no project
    # path at all; its cwd identifies it. The old command-line-only test made
    # the watchdog spawn a duplicate scheduler after an otherwise valid manual
    # restart. Keep the full-path check, but accept the executable/cwd proof
    # too, never a bare `app.main <service>` from another project.
    return (
        str(PROJECT_ROOT) in joined
        or _path_is_within_project(cwd)
        or _path_is_within_project(exe)
        or _path_is_within_project(cmdline[0] if cmdline else None)
    )


def is_running(service: str) -> int | None:
    """PID of a live matching process for `service`, or None."""
    matches: list[dict[str, object]] = []
    for proc in psutil.process_iter(["pid", "ppid", "cmdline", "cwd", "exe"]):
        try:
            if _matches_service(
                proc.info["cmdline"], service,
                cwd=proc.info.get("cwd"), exe=proc.info.get("exe"),
            ):
                matches.append(dict(proc.info))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not matches:
        return None
    # A Windows multiprocessing worker inherits the parent's `-m app.main
    # schedule` command line in some Python builds. It is not a second
    # scheduler. Prefer a matching process whose parent is not another match.
    matching_pids = {int(item["pid"]) for item in matches}
    roots = [item for item in matches if int(item.get("ppid") or -1) not in matching_pids]
    return int((roots or matches)[0]["pid"])


def active_scheduler_runtime_pid() -> int | None:
    """Return the live scheduler PID named by the latest runtime record.

    A virtualenv ``pythonw.exe`` can be a launcher whose child is the actual
    interpreter. Both have an identical ``app.main schedule`` command line,
    but only the child writes the runtime heartbeat. Prefer that authoritative
    PID whenever it is still a matching process.
    """
    cfg = Config()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        runtime = runtime_identity.latest(conn, "scheduler")
    finally:
        conn.close()
    try:
        pid = int((runtime or {}).get("pid") or 0)
        if pid <= 0:
            return None
        proc = psutil.Process(pid)
        return pid if _matches_service(
            proc.cmdline(), "schedule", cwd=proc.cwd(), exe=proc.exe(),
        ) else None
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return None


def launch(service: str) -> int:
    """Start a fresh, fully detached `python -m app.main <service>` via
    this project's own .venv pythonw.exe (no console window) with stdout/
    stderr appended to logs/<service>.log — bare pythonw.exe with no
    redirection silently drops all output (or can even raise if the app
    tries to write to a None stdout), which would leave a future
    investigation with nothing to go on, same blind spot that made an
    earlier hung process hard to diagnose. Returns the new PID."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    pythonw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
    log_path = LOG_DIR / f"{service}.log"
    creationflags = 0
    if sys.platform == "win32":
        creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    with open(log_path, "a", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            [str(pythonw), "-u", "-m", "app.main", service],
            cwd=str(PROJECT_ROOT), stdout=log_fh, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, creationflags=creationflags, close_fds=True,
        )
    return proc.pid


def scheduler_heartbeat_state(*, expected_pid: int | None = None,
                              max_age_seconds: float = SCHEDULER_HEARTBEAT_MAX_AGE_SECONDS
                              ) -> dict[str, object]:
    """Return scheduler runtime health without treating a quiet market as dead."""
    cfg = Config()
    conn = db.connect(cfg.db_path)
    try:
        db.init_db(conn)
        runtime = runtime_identity.latest(conn, "scheduler")
    finally:
        conn.close()
    if not runtime:
        return {"healthy": False, "reason": "runtime_record_missing"}
    if str(runtime.get("status") or "").upper() != "RUNNING":
        return {"healthy": False, "reason": "runtime_not_running"}
    runtime_pid = runtime.get("pid")
    if expected_pid is not None and int(runtime_pid or -1) != int(expected_pid):
        return {
            "healthy": False,
            "reason": "runtime_pid_mismatch",
            "expected_pid": int(expected_pid),
            "runtime_pid": runtime_pid,
        }
    raw = str(runtime.get("heartbeat_at") or "")
    try:
        heartbeat = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if heartbeat.tzinfo is None:
            heartbeat = heartbeat.replace(tzinfo=timezone.utc)
        age_seconds = max((datetime.now(timezone.utc) - heartbeat).total_seconds(), 0.0)
    except (TypeError, ValueError):
        return {"healthy": False, "reason": "heartbeat_unparseable"}
    return {
        "healthy": age_seconds <= max(float(max_age_seconds), 1.0),
        "age_seconds": round(age_seconds, 1),
        "reason": "ok" if age_seconds <= max(float(max_age_seconds), 1.0) else "heartbeat_stale",
    }


def terminate(pid: int, *, timeout_seconds: float = 10.0) -> None:
    """Terminate a process already identity-checked by :func:`is_running`."""
    process = psutil.Process(pid)
    process.terminate()
    try:
        process.wait(timeout=max(float(timeout_seconds), 1.0))
    except psutil.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def run_check() -> dict[str, dict]:
    """One detect-and-heal pass across all SERVICES. Never raises — a
    failure checking/restarting one service is logged and doesn't stop the
    others. Returns {service: {"status": "already_running"|"restarted"|
    "error", "pid"/"error": ...}}."""
    _configure_logging()
    _redact_existing_service_logs()
    results: dict[str, dict] = {}
    for service in SERVICES:
        try:
            pid = is_running(service)
            if service == "schedule":
                # See active_scheduler_runtime_pid(): prefer the real
                # interpreter over a harmless virtualenv launcher wrapper.
                pid = active_scheduler_runtime_pid() or pid
            if pid is not None:
                if service == "schedule":
                    heartbeat = scheduler_heartbeat_state(expected_pid=pid)
                    if not bool(heartbeat.get("healthy")):
                        terminate(pid)
                        new_pid = launch(service)
                        reason = str(heartbeat.get("reason") or "heartbeat_stale")
                        log.warning("restarted stale scheduler (old pid=%s new pid=%s reason=%s)",
                                    pid, new_pid, reason)
                        results[service] = {
                            "status": "restarted_stale", "pid": new_pid, "reason": reason,
                        }
                        continue
                results[service] = {"status": "already_running", "pid": pid}
                continue
            new_pid = launch(service)
            log.warning("restarted %s (new pid=%s) — was not running", service, new_pid)
            results[service] = {"status": "restarted", "pid": new_pid}
        except Exception as exc:
            log.exception("failed to check/restart %s", service)
            results[service] = {"status": "error", "error": str(exc)}
    # Always log an INFO-level summary, even when everything is healthy —
    # otherwise silence is indistinguishable from "the watchdog itself
    # stopped firing", exactly the blind spot that let an earlier hung
    # process go unnoticed for two days. This is the one line to grep for
    # to confirm the Task Scheduler trigger is actually still alive.
    summary = ", ".join(f"{s}={r['status']}" for s, r in results.items())
    log.info("check complete: %s", summary)
    return results
