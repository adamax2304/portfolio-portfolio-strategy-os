"""Shared, conservative Telegram HTML formatting for outbound alerts."""
from __future__ import annotations

import html
import re
from urllib.parse import urlsplit


_URL = re.compile(r"https?://[^\s<>]+", re.IGNORECASE)
_TRAILING_URL_PUNCTUATION = ".,;:!?)]}"
_EMOJI = re.compile(r"^[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def _topic_emoji(text: str) -> str:
    upper = text.upper()
    for word, emoji in (
        ("CORE", "💼"), ("OPPORTUNITY", "💡"), ("EMERGING", "🔬"),
        ("RISK", "🚨"), ("WATCH", "👀"), ("SPEC", "⚡"),
        ("PORTFOLIO", "📊"), ("SYSTEM", "🛠️"), ("QUALITY", "🧪"),
    ):
        if word in upper:
            return emoji
    return "🔔"


def _linkify(text: str) -> str:
    output: list[str] = []
    cursor = 0
    for match in _URL.finditer(text):
        raw_url = match.group(0)
        url = raw_url.rstrip(_TRAILING_URL_PUNCTUATION)
        suffix = raw_url[len(url):]
        try:
            parsed = urlsplit(url)
            if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                    or parsed.username or parsed.password):
                continue
            host = parsed.hostname.lower()
            path = parsed.path.rstrip("/").split("/")[-1]
            label = f"{host} · {path}" if path else host
        except ValueError:
            continue
        output.append(html.escape(text[cursor:match.start()]))
        output.append(
            f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>'
            + html.escape(suffix)
        )
        cursor = match.end()
    output.append(html.escape(text[cursor:]))
    return "".join(output)


def _is_heading(line: str) -> bool:
    if len(line) > 64:
        return False
    words = re.sub(r"[^A-Za-z0-9 ]", "", line).strip()
    if not words or not any(char.isalpha() for char in words):
        return False
    return words == words.upper()


def format_for_telegram(text: str) -> str:
    """Escape plain text, style headings, add a topic marker and linkify URLs."""
    lines = [line.rstrip() for line in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        return ""

    first = lines[0].strip()
    if not _EMOJI.match(first):
        first = f"{_topic_emoji(first)} {first}"
    lines[0] = first

    formatted = []
    for index, line in enumerate(lines):
        if not line:
            formatted.append("")
            continue
        content = _linkify(line)
        if index == 0 or _is_heading(line.strip()):
            content = f"<b>{content}</b>"
        formatted.append(content)
    return "\n".join(formatted)
