"""Read an email from a file: .eml, .txt or a raw string."""

from __future__ import annotations

import email
from email import policy
from pathlib import Path

from .data import Email


class EmailFileError(Exception):
    """Raised when an email file cannot be read."""


def _html_to_text(html: str) -> str:
    from html.parser import HTMLParser

    class Collector(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.parts: list[str] = []

        def handle_data(self, data: str) -> None:
            self.parts.append(data)

    parser = Collector()
    parser.feed(html)
    return " ".join(" ".join(parser.parts).split())


def _body_from_message(message) -> str:
    if message.is_multipart():
        plain = ""
        html = ""
        for part in message.walk():
            if part.is_multipart():
                continue
            content_type = part.get_content_type()
            if part.get_filename():
                # Show the file name; it is a useful signal on its own.
                plain += f"\n[attachment: {part.get_filename()}]\n"
                continue
            try:
                content = part.get_content()
            except (KeyError, LookupError, ValueError):
                continue
            if not isinstance(content, str):
                continue
            if content_type == "text/plain" and not plain:
                plain = content
            elif content_type == "text/html" and not html:
                html = content
        if plain.strip():
            return plain
        return _html_to_text(html)
    try:
        content = message.get_content()
    except (KeyError, LookupError, ValueError):
        return ""
    return content if isinstance(content, str) else _html_to_text(content)


def parse_email_text(raw: str) -> Email:
    """Parse a full RFC 822 message. Falls back to plain text when needed."""
    message = email.message_from_string(raw, policy=policy.default)
    subject = str(message.get("Subject", "") or "").strip()
    body = _body_from_message(message)

    if not body.strip():
        # Not a real message header block: treat the whole input as the body.
        subject = ""
        body = raw
    return Email(subject=subject, body=body.strip(), label=-1, source="file")


def read_email_file(path: str | Path) -> Email:
    path = Path(path)
    if not path.exists():
        raise EmailFileError(f"file not found: {path}")
    if path.is_dir():
        raise EmailFileError(f"{path} is a folder; give one email file")
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        raise EmailFileError(f"cannot read {path.name}: {error}") from error
    if not raw.strip():
        raise EmailFileError(f"{path.name} is empty")
    return parse_email_text(raw)
