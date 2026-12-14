"""Small terminal helpers: colour, headings, tables."""

from __future__ import annotations

import os
import sys

_CODES = {
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
    "grey": "90",
}

_enabled = True


def use_colour(value: bool | None = None) -> bool:
    """Turn colour on or off. ``None`` means decide from the terminal."""
    global _enabled
    if value is not None:
        _enabled = value
    else:
        _enabled = _detect()
    return _enabled


def _detect() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    stream = sys.stdout
    return bool(getattr(stream, "isatty", lambda: False)())


use_colour()


def paint(text: str, *styles: str) -> str:
    if not _enabled or not styles:
        return text
    codes = ";".join(_CODES.get(style, "") for style in styles if style in _CODES)
    if not codes:
        return text
    return f"\x1b[{codes}m{text}\x1b[0m"


def bold(text: str) -> str:
    return paint(text, "bold")


def rule(width: int = 64, char: str = "-") -> str:
    return paint(char * width, "grey")


def heading(text: str, width: int = 64) -> str:
    return f"\n{bold(text)}\n{rule(width)}"


def table(rows: list[list[str]], headers: list[str], aligns: list[str] | None = None) -> str:
    """Render a simple text table. ``aligns`` holds ``l`` or ``r`` per column."""
    columns = len(headers)
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for index in range(columns):
            widths[index] = max(widths[index], len(str(row[index])))

    aligns = aligns or ["l"] * columns

    def line(cells: list[str]) -> str:
        parts = []
        for index, cell in enumerate(cells):
            text = str(cell)
            if aligns[index] == "r":
                parts.append(text.rjust(widths[index]))
            else:
                parts.append(text.ljust(widths[index]))
        return "  ".join(parts).rstrip()

    out = [line(headers), rule(len(line(headers)), "-")]
    out.extend(line([str(cell) for cell in row]) for row in rows)
    return "\n".join(out)


def severity_colour(word: str) -> str:
    lower = word.lower()
    if lower in {"phishing", "high"}:
        return paint(word, "bold", "red")
    if lower in {"suspicious", "medium"}:
        return paint(word, "yellow")
    return paint(word, "green")
