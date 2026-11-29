"""Verify the pristine educational payload; never print matched secret values."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = [re.compile(p) for p in (
    rb"\bsk-or-v1-[A-Za-z0-9_-]{32,}", rb"\bsk-[A-Za-z0-9_-]{30,}",
    rb"\bgh[pousr]_[A-Za-z0-9_]{30,}", rb"\bgithub_pat_[A-Za-z0-9_]{30,}",
    rb"\bAKIA[A-Z0-9]{16}\b", rb"\bAIza[A-Za-z0-9_-]{30,}",
    rb"(?<!\d)\d{7,12}:[A-Za-z0-9_-]{28,}",
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
)]


def inspect(root=ROOT, *, verify_manifest=True):
    root = Path(root).resolve()
    files = {}
    findings = []
    ignored_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache"}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(part in ignored_dirs for part in relative.parts):
            continue
        if path.is_symlink():
            findings.append({"file": relative.as_posix(), "reason": "symlink_not_distributed"})
        if not path.is_file():
            continue
        name = relative.as_posix()
        content = path.read_bytes()
        files[name] = content
        if (path.name.startswith(".env") and path.name != ".env.example") or path.suffix.lower() in {
                ".db", ".sqlite", ".sqlite3", ".session", ".pem", ".key", ".pfx", ".zip", ".xz", ".log"}:
            findings.append({"file": name, "reason": "private_runtime_or_archive"})
        if any(part in {"reports", "logs", "cache", "backups", "research"} for part in relative.parts[:-1]):
            findings.append({"file": name, "reason": "runtime_or_research_history"})
        if any(pattern.search(content) for pattern in PATTERNS):
            findings.append({"file": name, "reason": "credential_pattern"})
    env = files.get(".env.example", b"").decode("utf-8")
    for line in env.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.strip() and any(p in key for p in ("API_KEY", "API_SECRET", "SECRET_KEY", "BOT_TOKEN", "CHAT_ID", "USER_ID", "API_HASH", "API_ID", "TG_PHONE")):
            findings.append({"file": ".env.example", "reason": "nonempty_private_setting", "field": key})
    if verify_manifest:
        expected = {}
        for line in files.get("MANIFEST.sha256", b"").decode().splitlines():
            checksum, name = line.split("  ", 1)
            if name in expected or ".." in Path(name).parts:
                raise ValueError("Invalid manifest entry")
            expected[name] = checksum
        actual = {name: hashlib.sha256(data).hexdigest() for name, data in files.items() if name != "MANIFEST.sha256"}
        if not expected or actual != expected:
            findings.append({"file": "MANIFEST.sha256", "reason": "payload_differs_from_manifest"})
    return {"status": "PASS" if not findings else "FAIL", "files_checked": len(files), "findings": findings,
            "scan_scope": "PRISTINE_PAYLOAD_NOT_UNKNOWN_EXTERNAL_HISTORY", "secret_values_logged": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = inspect(args.root)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
