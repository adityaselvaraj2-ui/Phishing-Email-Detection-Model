"""Dataset loading, checking and splitting."""

from __future__ import annotations

import csv
import random
import sys
from dataclasses import dataclass
from pathlib import Path

csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

REQUIRED_COLUMNS = ("subject", "body", "label")
MIN_BODY_WORDS = 3


class DatasetError(Exception):
    """Raised when the dataset file cannot be used."""


@dataclass(frozen=True)
class Email:
    subject: str
    body: str
    label: int
    source: str = "input"

    @property
    def text(self) -> str:
        return f"{self.subject}\n{self.body}".strip()

    @property
    def label_name(self) -> str:
        return "Phishing" if self.label == 1 else "Legitimate"


def load_emails(path: str | Path) -> list[Email]:
    """Read a CSV with ``subject, body, label`` and return clean rows."""
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")
    if path.stat().st_size == 0:
        raise DatasetError(f"dataset is empty: {path}")

    emails: list[Email] = []
    bad_rows = 0
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise DatasetError(
                f"{path.name} needs the columns {', '.join(REQUIRED_COLUMNS)}; missing {', '.join(missing)}"
            )
        for row in reader:
            label = (row.get("label") or "").strip()
            if label not in {"0", "1"}:
                bad_rows += 1
                continue
            subject = (row.get("subject") or "").strip()
            body = (row.get("body") or "").strip()
            if len(body.split()) < MIN_BODY_WORDS:
                bad_rows += 1
                continue
            emails.append(Email(subject=subject, body=body, label=int(label), source=(row.get("source") or "unknown").strip()))

    if len(emails) < 20:
        raise DatasetError(f"only {len(emails)} usable emails in {path.name}; 20 or more are needed")
    if bad_rows:
        print(f"  skipped {bad_rows} rows with a missing or invalid label/text")
    return emails


def label_counts(emails: list[Email]) -> dict[int, int]:
    counts = {0: 0, 1: 0}
    for email in emails:
        counts[email.label] += 1
    return counts


def source_counts(emails: list[Email]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for email in emails:
        counts[email.source] = counts.get(email.source, 0) + 1
    return dict(sorted(counts.items()))


def split(emails: list[Email], test_size: float = 0.2, seed: int = 42) -> tuple[list[Email], list[Email]]:
    """Split into train and test. Each side keeps the same class balance."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    rng = random.Random(seed)
    by_label: dict[int, list[Email]] = {}
    for email in emails:
        by_label.setdefault(email.label, []).append(email)

    train: list[Email] = []
    test: list[Email] = []
    for label in sorted(by_label):
        group = by_label[label][:]
        rng.shuffle(group)
        cut = int(round(len(group) * test_size))
        cut = max(1, min(cut, len(group) - 1))
        test.extend(group[:cut])
        train.extend(group[cut:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def describe(emails: list[Email]) -> dict[str, object]:
    counts = label_counts(emails)
    return {
        "total": len(emails),
        "phishing": counts[1],
        "legitimate": counts[0],
        "sources": source_counts(emails),
        "empty_subjects": sum(1 for email in emails if not email.subject),
    }
